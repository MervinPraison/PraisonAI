/**
 * Run commands in an E2B sandbox, through E2B's own package: `npm install e2b`.
 *
 * ```ts
 * const agent = new Agent({ instructions: '...', sandbox: 'e2b' });   // E2B_API_KEY
 * ```
 *
 * Python parity: `praisonai_sandbox.compute.e2b.E2BCompute`.
 */
import { setHidden } from '../utils/hidden';
import { optionalImport } from '../utils/optional-import';
import { RemoteCommand, RemoteCompute, RemoteExit } from './remote';
import { ComputeConfig, ComputeError } from './types';

export interface E2BComputeOptions {
  /** Default: E2B_API_KEY. */
  apiKey?: string;
}

interface E2BResult { stdout: string; stderr: string; exitCode: number }
interface E2BSandbox {
  sandboxId: string;
  commands: { run(command: string, options: Record<string, unknown>): Promise<E2BResult> };
  kill(): Promise<unknown>;
}

export class E2BCompute extends RemoteCompute<E2BSandbox> {
  readonly name = 'e2b';
  private readonly apiKey!: string;

  constructor(options: E2BComputeOptions = {}) {
    super();
    setHidden(this, { apiKey: options.apiKey ?? process.env.E2B_API_KEY ?? '' });
  }

  async isAvailable(): Promise<boolean> {
    return this.apiKey !== '';
  }

  /** `image` names an E2B template: E2B does not start Docker images directly. */
  protected async create(config: ComputeConfig, lifetimeSeconds: number): Promise<{ id: string; handle: E2BSandbox }> {
    if (!this.apiKey) throw new ComputeError('E2B needs an API key: set E2B_API_KEY or pass apiKey.', this.name);
    if (config.cpu || config.memoryMb) {
      throw new ComputeError('E2B sets CPU and memory in the template. Build a template with the size you need and pass its name as image.', this.name);
    }
    // @ts-ignore: an optional package, so its types may not be there.
    const { Sandbox } = (await optionalImport('e2b', () => import('e2b'), { neededBy: 'E2BCompute' })) as any;
    const options = {
      apiKey: this.apiKey,
      timeoutMs: lifetimeSeconds * 1000,
      envs: config.env,
      ...(config.networking?.type === 'none' ? { allowInternetAccess: false } : {}),
      ...config.options,
    };
    const sandbox: E2BSandbox = await (config.image ? Sandbox.create(config.image, options) : Sandbox.create(options));
    return { id: sandbox.sandboxId, handle: sandbox };
  }

  protected async run(sandbox: E2BSandbox, command: string, options: RemoteCommand): Promise<RemoteExit> {
    try {
      const { stdout, stderr, exitCode } = await sandbox.commands.run(command, {
        cwd: options.cwd, envs: options.env, timeoutMs: options.timeoutSeconds * 1000,
      });
      return { stdout, stderr, exitCode };
    } catch (error) {
      // E2B throws for a command that failed; that is an answer, not an error.
      const failed = error as Partial<E2BResult> & Error;
      if (typeof failed.exitCode === 'number') {
        return { stdout: failed.stdout ?? '', stderr: failed.stderr ?? '', exitCode: failed.exitCode };
      }
      if (failed.name === 'TimeoutError') return { stdout: '', stderr: '', exitCode: null, timedOut: true };
      throw error;
    }
  }

  protected async destroy(sandbox: E2BSandbox): Promise<void> {
    await sandbox.kill();
  }
}
