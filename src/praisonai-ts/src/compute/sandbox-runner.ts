/**
 * Run `agent.executeCode()` on a compute provider: `sandbox: 'docker'`, `'e2b'`, `'daytona'`, `'modal'`.
 *
 * Each call gets a new instance and ends it, as Python's `SandboxManager` does,
 * so nothing is left running. With `persistFiles` one instance is kept, and its
 * files with it, until `close()`.
 */
import { defaultSandboxConfig, type SandboxConfig, type SandboxResult, type SandboxRunner } from '../agent/features/sandbox';
import { ComputeError, shellQuote, type ComputeConfig, type ComputeInstance, type ComputeProvider } from './types';

/** Language, the command that runs a file of it, and the file's extension. */
const COMMANDS: Record<string, [string, string]> = {
  python: ['python3', '.py'], bash: ['bash', '.sh'], sh: ['sh', '.sh'], javascript: ['node', '.js'], node: ['node', '.js'],
};

/**
 * Longer code is sent in parts: a shell refuses a single argument over 128 KB,
 * and Windows a command line, here that of `docker`, over 32,767 characters.
 */
const partSize = () => (process.platform === 'win32' ? 24_000 : 90_000);

/** Fewer processes than this and a container cannot start its own shell (Python: MIN_CONTAINER_PIDS). */
const MIN_CONTAINER_PIDS = 128;

function instanceConfig(type: string, config: SandboxConfig): ComputeConfig {
  const standard = defaultSandboxConfig();
  const docker = type === 'docker';
  // Python's limits for a container: 512 MB, one CPU, no network. A cloud sandbox has its own.
  const limits = { ...(docker ? { memoryMb: 512, cpuPercent: 100, networkEnabled: false } : {}), ...config.resourceLimits };
  if (!docker && limits.maxProcesses) {
    throw new ComputeError(`resourceLimits.maxProcesses works only with sandboxType 'docker', not '${type}'.`, type);
  }
  return {
    // The defaults are a Docker image and a container path; a cloud provider has its own.
    image: docker || config.image !== standard.image ? config.image : undefined,
    workdir: docker || config.workingDir !== standard.workingDir ? config.workingDir : undefined,
    env: config.env,
    cpu: limits.cpuPercent ? limits.cpuPercent / 100 : undefined,
    memoryMb: limits.memoryMb || undefined,
    networking: limits.networkEnabled === false ? { type: 'none' } : undefined,
    // Long enough for the code and for starting it; the sandbox ends itself if this process dies.
    idleTimeoutS: Math.max(300, config.timeout + 60),
    options: docker ? { pidsLimit: Math.max(limits.maxProcesses ?? 0, MIN_CONTAINER_PIDS) } : undefined,
  };
}

export class ComputeSandboxRunner implements SandboxRunner {
  private kept?: Promise<ComputeInstance>;

  constructor(readonly sandboxType: string, private readonly provider: ComputeProvider) {}

  async execute(code: string, options: { language: string; config: SandboxConfig }): Promise<SandboxResult> {
    const { language, config } = options;
    const how = COMMANDS[language];
    if (!how) {
      return { success: false, stdout: '', stderr: `The ${this.sandboxType} sandbox cannot run "${language}" (known: ${Object.keys(COMMANDS).join(', ')}).`, exitCode: 1 };
    }
    if (!(await this.provider.isAvailable())) {
      throw new ComputeError(`The ${this.sandboxType} sandbox is not available. It needs ${this.provider.needs ?? 'to be set up'}.`, this.sandboxType);
    }
    const start = () => this.provider.provision(instanceConfig(this.sandboxType, config));
    if (config.persistFiles && !this.kept) {
      this.kept = start();
      this.kept.catch(() => { this.kept = undefined; });
    }
    const instance = await (this.kept ?? start());
    try {
      const [command, extension] = how;
      const file = `/tmp/praison-${Math.random().toString(36).slice(2)}`;
      const encoded = Buffer.from(code, 'utf8').toString('base64');
      const part = partSize();
      for (let at = 0; at < encoded.length; at += part) {
        const sent = await this.provider.execute(instance.id, `printf %s ${shellQuote(encoded.slice(at, at + part))} >> ${file}.b64`);
        if (sent.exitCode !== 0) throw new ComputeError(`Could not send the code to the sandbox: ${sent.stderr || sent.stdout}`, this.sandboxType);
      }
      const result = await this.provider.execute(
        instance.id, `base64 -d < ${file}.b64 > ${file}${extension} && ${command} ${file}${extension}`, { timeoutSeconds: config.timeout },
      );
      return {
        success: result.exitCode === 0,
        stdout: result.stdout,
        stderr: result.timedOut ? `${result.stderr}Execution timed out after ${config.timeout}s` : result.stderr,
        exitCode: result.exitCode ?? 1,
        ...(result.timedOut ? { metadata: { timedOut: true } } : {}),
      };
    } finally {
      if (!this.kept) await this.provider.shutdown(instance.id);
    }
  }

  /** End the instance that `persistFiles` keeps. */
  async close(): Promise<void> {
    const kept = this.kept;
    this.kept = undefined;
    if (kept) await this.provider.shutdown((await kept).id);
  }
}
