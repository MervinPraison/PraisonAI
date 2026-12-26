/**
 * Run commands inside a Docker container.
 *
 * Uses the `docker` CLI rather than a Docker SDK: praisonai-ts ships to a
 * webview and adding a native-ish dependency for one provider would put weight
 * on every consumer. Anyone with Docker has the CLI.
 *
 * Python parity: `praisonai_sandbox.compute.docker`.
 */
import {
  ComputeConfig,
  ComputeError,
  ComputeInstance,
  ComputeProvider,
  ExecResult,
  prepareInstance,
  stoppedByTimeout,
  withTimeout,
} from './types';
import { nodeBuiltin } from '../utils/node-builtin';

const DEFAULT_IMAGE = 'python:3.11-slim';

const envFlags = (config: ComputeConfig): string[] =>
  Object.entries(config.env ?? {}).flatMap(([key, value]) => ['-e', `${key}=${value}`]);

export class DockerCompute implements ComputeProvider {
  readonly name = 'docker';
  readonly needs = 'the docker command and a running Docker daemon';
  private containers = new Map<string, ComputeInstance>();
  private exitHook = false;

  /** Without a shell, so that every argument arrives as it is: the shell of Windows keeps single quotes. */
  private async runOnHost(args: string[], timeoutSeconds = 60): Promise<ExecResult> {
    const { runProcess } = await import('../tools/local/run-process');
    const started = Date.now();
    try {
      const { stdout, stderr, exitCode, stopped } = await runProcess('docker', args, {
        fullEnv: process.env, timeoutMs: timeoutSeconds * 1000, maxOutput: 10 * 1024 * 1024,
      });
      return { stdout, stderr, exitCode: stopped ? null : exitCode, timedOut: !!stopped, durationMs: Date.now() - started };
    } catch (error) {
      return { stdout: '', stderr: (error as Error).message, exitCode: null, timedOut: false, durationMs: Date.now() - started };
    }
  }

  async isAvailable(): Promise<boolean> {
    try {
      // `docker info` rather than `docker --version`: the CLI can be installed
      // while the daemon is down, and a provider that reports available and
      // then fails on provision is worse than one that says no.
      const result = await this.runOnHost(['info', '--format', '{{.ServerVersion}}'], 15);
      return result.exitCode === 0;
    } catch {
      return false;
    }
  }

  async provision(config: ComputeConfig = {}): Promise<ComputeInstance> {
    const image = config.image ?? DEFAULT_IMAGE;
    const workdir = config.workdir ?? '/workspace';
    const limits = [
      ...(config.cpu ? ['--cpus', `${Number(config.cpu)}`] : []),
      ...(config.memoryMb ? ['--memory', `${Number(config.memoryMb)}m`] : []),
      ...(config.networking?.type === 'none' ? ['--network', 'none'] : []),
      ...(config.options?.pidsLimit ? ['--pids-limit', `${Number(config.options.pidsLimit)}`] : []),
    ];
    const args = ['run', '-d', '--rm', '-w', workdir, ...limits, ...envFlags(config), image, 'sh', '-c', 'sleep infinity'];
    const result = await this.runOnHost(args, 300);

    if (result.exitCode !== 0 || !result.stdout.trim()) {
      throw new ComputeError(
        `Could not start a container from ${image}: ` +
          `${result.stderr.trim() || result.stdout.trim() || 'docker gave no output'}`,
        'docker'
      );
    }

    const containerId = result.stdout.trim().split('\n')[0];
    const instance: ComputeInstance = {
      id: containerId,
      provider: this.name,
      status: 'running',
      createdAt: Date.now(),
      metadata: { image, workdir },
    };
    this.containers.set(containerId, instance);
    await this.removeOnExit();
    await prepareInstance(this, containerId, config);
    return instance;
  }

  /** A container nobody shut down would sleep forever, and only this object knows its id. */
  private async removeOnExit(): Promise<void> {
    if (this.exitHook) return;
    this.exitHook = true;
    const { spawn } = await nodeBuiltin('child_process');
    process.once('exit', () => {
      if (this.containers.size === 0) return;
      spawn('docker', ['rm', '-f', ...this.containers.keys()], { detached: true, stdio: 'ignore' }).unref();
    });
  }

  async execute(instanceId: string, command: string, config: ComputeConfig = {}): Promise<ExecResult> {
    const instance = this.containers.get(instanceId);
    if (!instance) {
      throw new ComputeError(`No such container: ${instanceId}`, 'docker');
    }
    if (instance.status !== 'running') {
      throw new ComputeError(
        `Container ${instanceId} is ${instance.status}, not running.`,
        'docker'
      );
    }
    const workdir = config.workdir ?? (instance.metadata?.workdir as string) ?? '/workspace';
    const timeoutSeconds = config.timeoutSeconds ?? 60;
    // Enforce the timeout INSIDE the container, not just on the host-side
    // `docker exec` client: killing the client would leave the command running.
    // The host client gets a margin so the in-container timeout fires first.
    const args = ['exec', '-w', workdir, ...envFlags(config), instanceId, 'sh', '-c', withTimeout(command, timeoutSeconds)];
    const result = await this.runOnHost(args, timeoutSeconds + 10);
    if (!result.timedOut && stoppedByTimeout(result.exitCode, result.durationMs, timeoutSeconds)) {
      return { ...result, exitCode: null, timedOut: true };
    }
    return result;
  }

  async shutdown(instanceId: string): Promise<void> {
    const instance = this.containers.get(instanceId);
    if (!instance) return;
    // `docker rm -f` can fail -- the daemon may have gone away. Recording the
    // container as stopped when it may still be running would leak the resource
    // and hand the caller wrong lifecycle state, so a failed removal marks the
    // instance errored and throws rather than resolving as success.
    const result = await this.runOnHost(['rm', '-f', instanceId], 60);
    if (result.exitCode !== 0) {
      // A failed removal that reports success leaves the container -- and its
      // processes -- running while `getStatus` claims 'stopped'. Mark the error
      // and raise, so a caller relying on the sandbox being gone learns it is not.
      instance.status = 'error';
      throw new ComputeError(
        `Could not remove container ${instanceId}: ` +
          `${result.stderr.trim() || result.stdout.trim() || 'docker gave no output'}. ` +
          `The container may still be running.`,
        'docker'
      );
    }
    instance.status = 'stopped';
    this.containers.delete(instanceId);
  }

  async listInstances(): Promise<ComputeInstance[]> {
    return [...this.containers.values()];
  }

  async getStatus(instanceId: string): Promise<ComputeInstance | null> {
    return this.containers.get(instanceId) ?? null;
  }
}
