/**
 * Where an agent's tools run.
 *
 * praisonai-ts had no compute providers at all: every tool ran in the host
 * process, so `toolsRunOn` had nothing to select and was reported as unhonoured.
 * Python has six (E2B, Modal, Daytona, Docker, SSH, Novita) in a separate
 * package; this is the contract they share, ported so TypeScript can grow the
 * same set.
 *
 * Python parity: `praisonai_sandbox.compute`.
 */

/** What a provider needs to bring an instance up. */
export interface ComputeConfig {
  /** Image or template id, where the provider has such a concept. */
  image?: string;
  /** Working directory inside the instance. */
  workdir?: string;
  /** Environment variables for every command. */
  env?: Record<string, string>;
  /** Seconds before a command is killed. Providers MUST enforce this. */
  timeoutSeconds?: number;
  /** CPU cores. Docker, Daytona and Modal. */
  cpu?: number;
  /** Memory in megabytes. Docker, Daytona and Modal. */
  memoryMb?: number;
  /** `none` cuts the instance off from the network. */
  networking?: { type: 'unrestricted' | 'none' };
  /** Packages to install before the first command. */
  packages?: { pip?: string[]; apt?: string[]; npm?: string[] };
  /** Commands to run once, after the packages. */
  setup?: string[];
  /** Seconds after which a cloud sandbox ends on its own, so a crash cannot leave one running. Default 300. */
  idleTimeoutS?: number;
  /** Provider-specific extras, passed through untouched. */
  options?: Record<string, unknown>;
}

/** A running instance. */
export interface ComputeInstance {
  id: string;
  provider: string;
  status: 'starting' | 'running' | 'stopped' | 'error';
  createdAt: number;
  metadata?: Record<string, unknown>;
}

/** The outcome of one command. */
export interface ExecResult {
  stdout: string;
  stderr: string;
  /** Null when the process was killed rather than exiting. */
  exitCode: number | null;
  /** True when the command hit `timeoutSeconds`. Distinct from a non-zero
   *  exit: a timeout is "we do not know the answer", not "the answer is no". */
  timedOut: boolean;
  durationMs: number;
}

/**
 * A place to run commands.
 *
 * Every method is async because remote providers are; the local one satisfies
 * the same shape so callers never branch on which provider they hold.
 */
export interface ComputeProvider {
  readonly name: string;
  /** What `isAvailable()` looks for, in words, so an error can say what is missing. */
  readonly needs?: string;
  /** Whether this provider can actually be used here -- SDK present, daemon
   *  reachable, credentials set. Callers check this instead of discovering it
   *  through a failure mid-run. */
  isAvailable(): Promise<boolean>;
  provision(config?: ComputeConfig): Promise<ComputeInstance>;
  execute(instanceId: string, command: string, config?: ComputeConfig): Promise<ExecResult>;
  shutdown(instanceId: string): Promise<void>;
  listInstances(): Promise<ComputeInstance[]>;
  getStatus(instanceId: string): Promise<ComputeInstance | null>;
}

/** Quote a value for `sh`, so a space or a semicolon in it cannot become another word or command. */
export function shellQuote(value: string): string {
  return `'${String(value).replace(/'/g, `'\\''`)}'`;
}

/**
 * `command` under the instance's own `timeout`. Stopping only our side would
 * leave the command running over there. SIGKILL follows 5 s after the deadline.
 */
export function withTimeout(command: string, seconds: number): string {
  return `timeout -k 5 ${seconds} sh -c ${shellQuote(command)}`;
}

/** Whether `timeout` stopped the command: 124, 143 from the one of busybox, or 137 after SIGKILL. A command may also exit with these itself, but not that late. */
export function stoppedByTimeout(exitCode: number | null, durationMs: number, seconds: number): boolean {
  return (exitCode === 124 || exitCode === 137 || exitCode === 143) && durationMs >= seconds * 1000;
}

/** Install `packages` and run `setup` on a new instance. A failed step ends the instance and throws. */
export async function prepareInstance(provider: ComputeProvider, instanceId: string, config: ComputeConfig, workdir?: string): Promise<void> {
  const { pip, apt, npm } = config.packages ?? {};
  const list = (names: string[]) => names.map(shellQuote).join(' ');
  const steps = [
    ...(apt?.length ? [`apt-get update -qq && apt-get install -y -qq -- ${list(apt)}`] : []),
    ...(pip?.length ? [`python3 -m pip install -q -- ${list(pip)}`] : []),
    ...(npm?.length ? [`npm install -g -- ${list(npm)}`] : []),
    ...(config.setup ?? []),
  ];
  try {
    for (const step of steps) {
      const result = await provider.execute(instanceId, step, { timeoutSeconds: 300, ...(workdir ? { workdir } : {}) });
      if (result.exitCode !== 0) {
        const why = result.timedOut ? 'it took more than 300 s' : result.stderr.trim() || result.stdout.trim() || `exit ${result.exitCode}`;
        throw new ComputeError(`Could not prepare the ${provider.name} instance: \`${step}\` failed: ${why.slice(-500)}`, provider.name);
      }
    }
  } catch (error) {
    await provider.shutdown(instanceId).catch(() => undefined);
    throw error;
  }
}

/** Raised when a provider cannot do what was asked. */
export class ComputeError extends Error {
  readonly provider?: string;
  constructor(message: string, provider?: string) {
    super(message);
    this.name = 'ComputeError';
    this.provider = provider;
  }
}
