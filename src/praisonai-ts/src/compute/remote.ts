/** What every cloud sandbox shares: its instances, their status, and the shape of a result. */
import { setHidden } from '../utils/hidden';
import {
  ComputeConfig, ComputeError, ComputeInstance, ComputeProvider, ExecResult, prepareInstance, shellQuote,
} from './types';

/** A finished command, as an adapter reports it. */
export interface RemoteExit {
  stdout: string;
  stderr: string;
  exitCode: number | null;
  timedOut?: boolean;
}

export interface RemoteCommand {
  cwd?: string;
  env: Record<string, string>;
  timeoutSeconds: number;
}

/**
 * An adapter says how to create a sandbox, run a command in it and end it.
 * `Handle` is whatever it needs to find that sandbox again.
 */
export abstract class RemoteCompute<Handle> implements ComputeProvider {
  abstract readonly name: string;
  private readonly live!: Map<string, { handle: Handle; info: ComputeInstance; config: ComputeConfig }>;

  constructor() {
    // Handles and `env` can hold keys, so they stay out of logs.
    setHidden(this, { live: new Map() });
  }

  /** Whether the credentials are there. It does not call the service. */
  abstract isAvailable(): Promise<boolean>;
  protected abstract create(config: ComputeConfig, lifetimeSeconds: number): Promise<{ id: string; handle: Handle }>;
  protected abstract run(handle: Handle, command: string, options: RemoteCommand): Promise<RemoteExit>;
  protected abstract destroy(handle: Handle): Promise<void>;

  async provision(config: ComputeConfig = {}): Promise<ComputeInstance> {
    const { id, handle } = await this.create(config, Math.max(config.idleTimeoutS ?? 300, 60));
    const info: ComputeInstance = {
      id, provider: this.name, status: 'running', createdAt: Date.now(),
      metadata: { image: config.image, workdir: config.workdir },
    };
    this.live.set(id, { handle, info, config });
    if (config.workdir) await prepareInstance(this, id, { setup: [`mkdir -p ${shellQuote(config.workdir)}`] }, '/');
    await prepareInstance(this, id, config);
    return info;
  }

  async execute(instanceId: string, command: string, config: ComputeConfig = {}): Promise<ExecResult> {
    const entry = this.live.get(instanceId);
    if (!entry) throw new ComputeError(`No such ${this.name} sandbox: ${instanceId}`, this.name);
    const started = Date.now();
    const result = await this.run(entry.handle, command, {
      cwd: config.workdir ?? entry.config.workdir,
      env: { ...entry.config.env, ...config.env },
      timeoutSeconds: config.timeoutSeconds ?? entry.config.timeoutSeconds ?? 60,
    });
    const timedOut = result.timedOut === true;
    return { ...result, exitCode: timedOut ? null : result.exitCode, timedOut, durationMs: Date.now() - started };
  }

  /** End the sandbox. A failure throws: it may still be running, and still cost money. */
  async shutdown(instanceId: string): Promise<void> {
    const entry = this.live.get(instanceId);
    if (!entry) return;
    try {
      await this.destroy(entry.handle);
    } catch (error) {
      entry.info.status = 'error';
      throw new ComputeError(
        `Could not end ${this.name} sandbox ${instanceId}: ${(error as Error).message}. It may still be running.`, this.name
      );
    }
    entry.info.status = 'stopped';
    this.live.delete(instanceId);
  }

  async listInstances(): Promise<ComputeInstance[]> {
    return [...this.live.values()].map((entry) => entry.info);
  }

  async getStatus(instanceId: string): Promise<ComputeInstance | null> {
    return this.live.get(instanceId)?.info ?? null;
  }
}
