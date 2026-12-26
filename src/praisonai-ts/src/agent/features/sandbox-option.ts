/** What the `sandbox` option of an Agent means. What runs the code (`./sandbox`) is loaded by the first `executeCode()`. */
/** Python `SandboxConfig` (the subset the Agent needs). */
export interface SandboxConfig {
  sandboxType: string;
  image: string;
  workingDir: string;
  /** Child variables; the host env is not inherited beyond `buildChildEnv()`'s basics. */
  env: Record<string, string>;
  autoCleanup: boolean;
  persistFiles: boolean;
  /** Seconds a single execution may take. */
  timeout: number;
  /** Limits for a container or cloud sandbox. The subprocess sandbox cannot enforce any. */
  resourceLimits?: SandboxResourceLimits;
  metadata: Record<string, unknown>;
}

/** The part of Python's `ResourceLimits` a container or cloud sandbox can enforce. */
export interface SandboxResourceLimits {
  /** Megabytes. Docker default 512. */
  memoryMb?: number;
  /** 100 is one core. Docker default 100. */
  cpuPercent?: number;
  /** Docker only; never less than the 128 a container needs. */
  maxProcesses?: number;
  /** Docker default `false`, as in Python. */
  networkEnabled?: boolean;
}

/** Python's `SandboxConfig` defaults (`sandbox/config.py`). */
export function defaultSandboxConfig(sandboxType: string = 'subprocess'): SandboxConfig {
  return {
    sandboxType,
    image: 'python:3.12-slim',
    workingDir: '/workspace',
    env: {},
    autoCleanup: true,
    persistFiles: false,
    timeout: 30,
    metadata: {},
  };
}

const KNOWN_KEYS = new Set([
  'sandboxType', 'sandbox_type', 'image', 'workingDir', 'working_dir', 'env',
  'autoCleanup', 'auto_cleanup', 'persistFiles', 'persist_files', 'timeout', 'metadata',
  'resourceLimits', 'resource_limits',
]);

function resolveLimits(input: unknown, sandboxType: string): SandboxResourceLimits | undefined {
  if (input === undefined || input === null) return undefined;
  if (['subprocess', 'local'].includes(sandboxType.toLowerCase())) {
    throw new Error("resourceLimits needs a container or cloud sandbox: the subprocess sandbox cannot enforce them. Use sandboxType: 'docker'.");
  }
  const given = input as Record<string, unknown>;
  const limits = {
    memoryMb: (given.memoryMb ?? given.memory_mb) as number | undefined,
    cpuPercent: (given.cpuPercent ?? given.cpu_percent) as number | undefined,
    maxProcesses: (given.maxProcesses ?? given.max_processes) as number | undefined,
    networkEnabled: (given.networkEnabled ?? given.network_enabled) as boolean | undefined,
  };
  // An unset one must not take the place of a default, such as "no network".
  return Object.fromEntries(Object.entries(limits).filter(([, value]) => value !== undefined && value !== null));
}

/**
 * Resolve the constructor option. `true` selects the subprocess sandbox
 * (Python `SandboxConfig.subprocess()`), a string names the sandbox type, an
 * object supplies fields (snake_case accepted).
 */
export function resolveSandbox(
  input: boolean | string | Record<string, unknown> | undefined | null
): SandboxConfig | undefined {
  if (input === undefined || input === null || input === false) return undefined;
  if (input === true) return defaultSandboxConfig('subprocess');
  if (typeof input === 'string') return defaultSandboxConfig(input);
  if (typeof input !== 'object') throw new Error('sandbox must be a boolean, a sandbox type, or a config object');

  const unknown = Object.keys(input).filter((k) => !KNOWN_KEYS.has(k));
  if (unknown.length > 0) {
    throw new Error(
      `Unknown sandbox field(s): ${unknown.join(', ')}. Valid fields: sandboxType, image, workingDir, env, autoCleanup, persistFiles, timeout, resourceLimits, metadata`
    );
  }
  const base = defaultSandboxConfig(
    (input.sandboxType ?? input.sandbox_type ?? 'subprocess') as string
  );
  const resourceLimits = resolveLimits(input.resourceLimits ?? input.resource_limits, base.sandboxType);
  return {
    ...base,
    ...(resourceLimits ? { resourceLimits } : {}),
    image: (input.image as string) ?? base.image,
    workingDir: (input.workingDir ?? input.working_dir ?? base.workingDir) as string,
    env: (input.env as Record<string, string>) ?? base.env,
    autoCleanup: (input.autoCleanup ?? input.auto_cleanup ?? base.autoCleanup) as boolean,
    persistFiles: (input.persistFiles ?? input.persist_files ?? base.persistFiles) as boolean,
    timeout: (input.timeout as number) ?? base.timeout,
    metadata: (input.metadata as Record<string, unknown>) ?? base.metadata,
  };
}

/** Per-call options of `Agent.executeCode` (Python `execute_code`). */
export interface ExecuteCodeOptions {
  /** `python` (default), `bash`, `javascript`, ... */
  language?: string;
  /** Run the static pre-check (default true). */
  checkSecurity?: boolean;
  /**
   * Where to run THIS call: a sandbox type, a config object, or `true` for
   * the default subprocess sandbox. Overrides the agent's `sandbox`.
   */
  runIn?: boolean | string | Record<string, unknown>;
}
