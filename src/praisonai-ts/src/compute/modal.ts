/**
 * Run commands in a Modal sandbox, through Modal's own package: `npm install modal`.
 *
 * ```ts
 * const agent = new Agent({ instructions: '...', sandbox: 'modal' });   // MODAL_TOKEN_ID, MODAL_TOKEN_SECRET or ~/.modal.toml
 * ```
 *
 * Python parity: `praisonai_sandbox.compute.modal_compute.ModalCompute`.
 */
import { setHidden } from '../utils/hidden';
import { optionalImport } from '../utils/optional-import';
import { RemoteCommand, RemoteCompute, RemoteExit } from './remote';
import { ComputeConfig, ComputeError, stoppedByTimeout, withTimeout } from './types';

export interface ModalComputeOptions {
  /** Default `praisonai-compute`, created when it does not exist. */
  appName?: string;
  /** Default: MODAL_TOKEN_ID, else the profile in ~/.modal.toml. */
  tokenId?: string;
  /** Default: MODAL_TOKEN_SECRET, else the profile in ~/.modal.toml. */
  tokenSecret?: string;
}

interface ModalSandbox {
  sandboxId: string;
  exec(command: string[], options: Record<string, unknown>): Promise<{
    stdout: { readText(): Promise<string> };
    stderr: { readText(): Promise<string> };
    wait(): Promise<number>;
  }>;
  terminate(): Promise<unknown>;
}

const DEFAULT_IMAGE = 'python:3.12-slim';

export class ModalCompute extends RemoteCompute<ModalSandbox> {
  readonly name = 'modal';
  private readonly appName: string;
  private readonly credentials!: { tokenId?: string; tokenSecret?: string };
  private client?: Promise<any>;

  constructor(options: ModalComputeOptions = {}) {
    super();
    this.appName = options.appName ?? 'praisonai-compute';
    setHidden(this, { credentials: { tokenId: options.tokenId, tokenSecret: options.tokenSecret }, client: undefined });
  }

  /** Whether Modal's package is installed and finds credentials. It reads ~/.modal.toml itself. */
  async isAvailable(): Promise<boolean> {
    try {
      await this.connect();
      return true;
    } catch {
      return false;
    }
  }

  private connect(): Promise<any> {
    if (!this.client) {
      const { tokenId, tokenSecret } = this.credentials;
      // @ts-ignore: an optional package, so its types may not be there.
      this.client = optionalImport('modal', () => import('modal'), { neededBy: 'ModalCompute' })
        .then(({ ModalClient }: any) => {
          const client = new ModalClient({ ...(tokenId ? { tokenId } : {}), ...(tokenSecret ? { tokenSecret } : {}) });
          // Newer versions do not say so here: their first call then waits without end.
          const known = client.profile;
          if (known && !(known.tokenId && known.tokenSecret) && !known.accessToken && !known.oauthRefreshToken && !known.oidcTokenFile) {
            throw new ComputeError('Modal needs credentials: set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET, or have ~/.modal.toml.', this.name);
          }
          return client;
        });
      this.client.catch(() => { this.client = undefined; });
    }
    return this.client;
  }

  protected async create(config: ComputeConfig, lifetimeSeconds: number): Promise<{ id: string; handle: ModalSandbox }> {
    const modal = await this.connect();
    const app = await modal.apps.fromName(this.appName, { createIfMissing: true });
    const sandbox: ModalSandbox = await modal.sandboxes.create(app, modal.images.fromRegistry(config.image ?? DEFAULT_IMAGE), {
      timeoutMs: lifetimeSeconds * 1000,
      ...(config.env ? { env: config.env } : {}),
      ...(config.cpu ? { cpu: config.cpu } : {}),
      ...(config.memoryMb ? { memoryMiB: config.memoryMb } : {}),
      ...(config.networking?.type === 'none' ? { blockNetwork: true } : {}),
      ...config.options,
    });
    return { id: sandbox.sandboxId, handle: sandbox };
  }

  protected async run(sandbox: ModalSandbox, command: string, options: RemoteCommand): Promise<RemoteExit> {
    const started = Date.now();
    const child = await sandbox.exec(['sh', '-c', withTimeout(command, options.timeoutSeconds)], {
      ...(options.cwd ? { workdir: options.cwd } : {}),
      env: options.env,
      timeoutMs: (options.timeoutSeconds + 10) * 1000,
    });
    const [stdout, stderr, exitCode] = await Promise.all([child.stdout.readText(), child.stderr.readText(), child.wait()]);
    return { stdout, stderr, exitCode, timedOut: stoppedByTimeout(exitCode, Date.now() - started, options.timeoutSeconds) };
  }

  protected async destroy(sandbox: ModalSandbox): Promise<void> {
    await sandbox.terminate();
  }
}
