/**
 * Sandboxed code execution (Python parity: `Agent(sandbox=...)`,
 * `agent/sandbox_mixin.py` `SandboxMixin`, `sandbox/config.py`,
 * `sandbox/security.py`).
 *
 * `sandbox: true` gives the agent a subprocess sandbox; a config object names
 * a different one. Two things then become true of `agent.executeCode()`:
 *
 * 1. The code is analysed BEFORE it runs, and the warnings travel with the
 *    result. Python's note applies here too -- the analysis is best-effort
 *    static pattern matching for the operator's awareness; the sandbox is
 *    what actually isolates.
 * 2. Without a sandbox configured (and no per-call `runIn`), the call fails
 *    with an error that names both ways to fix it, rather than quietly
 *    running the code in this process.
 *
 * The runner is an injectable interface. `subprocess` is here; `docker`, `e2b`,
 * `daytona` and `modal` run on the compute provider of that name, loaded when
 * first used. A host adds others with {@link registerSandboxRunner}, and naming
 * one that is not registered fails loudly instead of silently downgrading to
 * local execution.
 */

import { defaultSandboxConfig, resolveSandbox, type ExecuteCodeOptions, type SandboxConfig } from './sandbox-option';
import { nodeBuiltin } from '../../utils/node-builtin';
import { pythonProgram } from '../../utils/python-program';

export * from './sandbox-option';

/** Python `SecurityWarning`. */
export interface SecurityWarning {
  pattern: string;
  message: string;
  severity: 'low' | 'medium' | 'high' | 'critical';
  lineNumber?: number;
  context?: string;
}

/** Python `SandboxResult` (the fields the Agent surfaces). */
export interface SandboxResult {
  success: boolean;
  stdout: string;
  stderr: string;
  exitCode: number;
  metadata?: Record<string, unknown>;
}

/** Anything that can run code somewhere isolated. */
export interface SandboxRunner {
  readonly sandboxType: string;
  execute(code: string, options: { language: string; config: SandboxConfig }): Promise<SandboxResult>;
  /** End what the runner keeps between calls (`persistFiles`). */
  close?(): Promise<void>;
}

type PatternRule = [RegExp, string, SecurityWarning['severity']];

/** Python `DANGEROUS_PATTERNS`. */
const PYTHON_PATTERNS: PatternRule[] = [
  [/\bos\.system\s*\(/, 'Direct system command execution via os.system', 'high'],
  [/from\s+(os|subprocess)\s+import\s.*\b(system|call|run|Popen)\b/, 'Import of dangerous function', 'medium'],
  [/subprocess\.call.*shell\s*=\s*True/, 'Shell injection risk with subprocess', 'high'],
  [/subprocess\.run.*shell\s*=\s*True/, 'Shell injection risk with subprocess', 'high'],
  [/subprocess\.Popen.*shell\s*=\s*True/, 'Shell injection risk with subprocess', 'high'],
  [/__import__\(['"]os['"]\)/, 'Dynamic import of os module', 'medium'],
  [/eval\s*\(/, 'Dynamic code execution with eval()', 'critical'],
  [/exec\s*\(/, 'Dynamic code execution with exec()', 'critical'],
  [/compile\s*\(.*exec/, 'Code compilation for execution', 'high'],
  [/open\s*\(.*['"]\/etc/, 'Access to system configuration files', 'medium'],
  [/open\s*\(.*['"]\/root/, 'Access to root directory', 'high'],
  [/open\s*\(.*['"]\/home/, 'Access to user directories', 'medium'],
  [/shutil\.rmtree/, 'Recursive directory deletion', 'high'],
  [/os\.remove\s*\(/, 'File deletion', 'medium'],
  [/os\.unlink\s*\(/, 'File deletion', 'medium'],
  [/socket\.socket/, 'Direct socket creation', 'medium'],
  [/urllib\.request/, 'HTTP requests via urllib', 'low'],
  [/requests\./, 'HTTP requests via requests library', 'low'],
  [/os\.fork\s*\(/, 'Process forking', 'high'],
  [/multiprocessing\./, 'Multiprocessing usage', 'medium'],
  [/sys\.modules/, 'Module manipulation', 'high'],
  [/importlib\./, 'Dynamic import manipulation', 'medium'],
  [/__builtins__/, 'Access to builtin functions', 'high'],
  [/while\s+True:/, 'Infinite loop (potential DoS)', 'medium'],
];

/** Python `_check_bash_patterns`. */
const BASH_PATTERNS: PatternRule[] = [
  [/rm\s+-rf\s+\//i, 'Recursive deletion of root directory', 'critical'],
  [/rm\s+-rf\s+\*/i, 'Recursive deletion with wildcard', 'high'],
  [/>\s*\/dev\/sd[a-z]/i, 'Direct disk device access', 'critical'],
  [/dd\s+if=.*of=/i, 'Low-level disk operations', 'high'],
  [/mkfs\./i, 'Filesystem creation', 'critical'],
  [/fdisk/i, 'Disk partitioning', 'critical'],
  [/shutdown/i, 'System shutdown', 'high'],
  [/reboot/i, 'System reboot', 'high'],
  [/chmod\s+777/i, 'Overly permissive file permissions', 'medium'],
  [/curl.*\|\s*bash/i, 'Piped execution from network', 'high'],
  [/wget.*\|\s*bash/i, 'Piped execution from network', 'high'],
];

/** Python `_check_generic_patterns`. */
const GENERIC_PATTERNS: PatternRule[] = [
  [/eval\s*\(/i, 'Dynamic code execution', 'critical'],
  [/exec\s*\(/i, 'Dynamic code execution', 'high'],
  [/system\s*\(/i, 'System command execution', 'high'],
  [/shell\s*\(/i, 'Shell command execution', 'high'],
];

function scan(code: string, rules: readonly PatternRule[]): SecurityWarning[] {
  const warnings: SecurityWarning[] = [];
  const lines = code.split('\n');
  for (let i = 0; i < lines.length; i++) {
    for (const [pattern, message, severity] of rules) {
      if (pattern.test(lines[i])) {
        warnings.push({
          pattern: pattern.source,
          message,
          severity,
          lineNumber: i + 1,
          context: lines[i].trim(),
        });
      }
    }
  }
  return warnings;
}

/**
 * Static analysis of code about to be sandboxed (Python `check_code_safety`).
 * Warnings only: what isolates the code is the sandbox, and `subprocess` hardly does.
 */
export function checkCodeSafety(code: string, language: string = 'python'): SecurityWarning[] {
  if (language === 'python') return scan(code, PYTHON_PATTERNS);
  if (language === 'bash' || language === 'sh' || language === 'shell') return scan(code, BASH_PATTERNS);
  return scan(code, GENERIC_PATTERNS);
}

/** Python `format_warnings`. `sandboxType` is where the code runs: `subprocess` keeps it from nothing on this machine. */
export function formatWarnings(warnings: readonly SecurityWarning[], sandboxType?: string): string {
  if (warnings.length === 0) return 'No security issues detected.';
  const bySeverity: Record<string, SecurityWarning[]> = { critical: [], high: [], medium: [], low: [] };
  for (const warning of warnings) bySeverity[warning.severity].push(warning);

  const lines: string[] = [`Security analysis found ${warnings.length} potential issue(s):`, ''];
  for (const severity of ['critical', 'high', 'medium', 'low'] as const) {
    if (bySeverity[severity].length === 0) continue;
    lines.push(`${severity.toUpperCase()} RISK:`);
    for (const warning of bySeverity[severity]) {
      const where = warning.lineNumber ? ` (line ${warning.lineNumber})` : '';
      const context = warning.context ? `\n  Context: ${warning.context}` : '';
      lines.push(`  - ${warning.message}${where}${context}`);
    }
    lines.push('');
  }
  lines.push(isSubprocess(sandboxType)
    ? 'Note: These are warnings only. The code runs as a process on this machine and can reach your files and the network. A sandbox such as docker isolates it.'
    : 'Note: These are warnings only. The sandbox provides real isolation.');
  return lines.join('\n');
}

const isSubprocess = (type = '') => ['subprocess', 'local'].includes(type.toLowerCase());

const runners = new Map<string, (config: SandboxConfig) => SandboxRunner>();

/** Sandbox types that run on the compute provider of the same name. */
const COMPUTE_SANDBOXES = ['docker', 'daytona', 'e2b', 'modal'];

/** The runner for a compute provider. compute/ is loaded by the first call, so it stays off the agent's own graph. */
export function computeRunner(sandboxType: string): SandboxRunner {
  let real: Promise<SandboxRunner> | undefined;
  const load = () => (real ??= Promise.all([import('../../compute'), import('../../compute/sandbox-runner')]).then(
    ([compute, { ComputeSandboxRunner }]) => new ComputeSandboxRunner(sandboxType, compute.resolveComputeProvider(sandboxType)!)
  ));
  return {
    sandboxType,
    execute: async (code, options) => (await load()).execute(code, options),
    close: async () => { await (await real)?.close?.(); },
  };
}

/**
 * Register a sandbox implementation for a `sandboxType`, or replace a built-in
 * one. Naming a type that has none errors rather than downgrading to local
 * execution.
 */
export function registerSandboxRunner(
  sandboxType: string,
  factory: (config: SandboxConfig) => SandboxRunner
): void {
  runners.set(sandboxType.toLowerCase(), factory);
}

/** Forget a sandbox runner registration. `subprocess` cannot be removed. */
export function unregisterSandboxRunner(sandboxType: string): boolean {
  if (sandboxType.toLowerCase() === 'subprocess') return false;
  return runners.delete(sandboxType.toLowerCase());
}

/** Every registered sandbox type. */
export function sandboxRunnerNames(): string[] {
  return ['subprocess', ...COMPUTE_SANDBOXES, ...runners.keys()].filter((v, i, a) => a.indexOf(v) === i).sort();
}

/**
 * Interpreter table. `command` is a factory rather than a value so the Node
 * executable (`process.execPath`) is read only when a call actually spawns a
 * subprocess -- never at module load. A literal `process.execPath` here would
 * evaluate `process` while the Agent graph initialises, which throws a
 * ReferenceError in a browser/mobile WebView (issue #4437). `process` is
 * reached through globalThis for the same reason.
 */
const INTERPRETERS: Readonly<Record<string, { command: () => string; args: (file: string) => string[]; extension: string }>> =
  Object.freeze({
    python: { command: pythonProgram, args: (f) => [f], extension: '.py' },
    bash: { command: () => 'bash', args: (f) => [f], extension: '.sh' },
    sh: { command: () => 'sh', args: (f) => [f], extension: '.sh' },
    javascript: { command: () => nodeExecPath(), args: (f) => [f], extension: '.js' },
    node: { command: () => nodeExecPath(), args: (f) => [f], extension: '.js' },
  });

/** The Node executable, resolved lazily so it never runs on a browser graph. */
function nodeExecPath(): string {
  const proc = (globalThis as { process?: { execPath?: string } }).process;
  return proc?.execPath ?? 'node';
}

/**
 * The built-in `subprocess` runner: the code goes to a temp file and runs in a
 * child process with the config's cwd, environment and timeout. Isolation is
 * process-level only -- that is exactly what Python's subprocess sandbox is,
 * and why the config carries `docker` as an option.
 */
export function createSubprocessRunner(config: SandboxConfig): SandboxRunner {
  return {
    sandboxType: 'subprocess',
    async execute(code, options): Promise<SandboxResult> {
      const interpreter = INTERPRETERS[options.language];
      if (!interpreter) {
        return {
          success: false,
          stdout: '',
          stderr: `The subprocess sandbox cannot run "${options.language}" (known: ${Object.keys(INTERPRETERS).join(', ')}).`,
          exitCode: 1,
        };
      }
      const [fs, os, path, { runProcess }] = await Promise.all([
        nodeBuiltin('fs'), nodeBuiltin('os'), nodeBuiltin('path'), import('../../tools/local/run-process'),
      ]);

      // Where the code runs and where relative paths resolve. `persistFiles`
      // reuses a stable workspace so artifacts one call writes are there for
      // the next; otherwise each call gets a throwaway temp directory. `cwd`
      // is passed to the child so relative paths resolve against the workspace
      // rather than the host process directory.
      //
      // The default `workingDir` (`/workspace`) is a *container* path from
      // Python's SandboxConfig; the subprocess runner is host-local, so an
      // explicit non-default path is honoured verbatim while the container
      // default maps to a stable per-workspace temp dir instead of the host
      // filesystem root.
      const containerDefault = defaultSandboxConfig().workingDir;
      const explicitDir = config.workingDir && config.workingDir !== containerDefault;
      let dir: string;
      let ephemeral: boolean;
      if (explicitDir) {
        dir = path.resolve(config.workingDir);
        fs.mkdirSync(dir, { recursive: true });
        ephemeral = false;
      } else if (config.persistFiles) {
        dir = path.join(os.tmpdir(), 'praison-sandbox-workspace');
        fs.mkdirSync(dir, { recursive: true });
        ephemeral = false;
      } else {
        dir = fs.mkdtempSync(path.join(os.tmpdir(), 'praison-sandbox-'));
        ephemeral = true;
      }
      const file = path.join(dir, `code${interpreter.extension}`);
      try {
        fs.writeFileSync(file, code, 'utf8');
        const { timeout, env } = options.config;
        // Its own group, so that after `timeout` also what the code started ends.
        const result = await runProcess(interpreter.command(), interpreter.args(file), {
          cwd: dir, env, timeoutMs: timeout * 1000, maxOutput: 1024 * 1024,
        }).catch((error: Error) => ({ stdout: '', stderr: error.message, exitCode: 1, stopped: undefined }));
        return {
          success: result.exitCode === 0 && !result.stopped,
          stdout: result.stdout,
          stderr: result.stopped ? `${result.stderr}\nStopped after ${timeout} seconds`.trim() : result.stderr,
          exitCode: result.exitCode ?? 1,
        };
      } finally {
        // Only ever remove a temp directory this call created. `autoCleanup`
        // must never delete a persisted or user-named workspace -- that would
        // defeat `persistFiles` and could remove host files.
        if (config.autoCleanup && ephemeral) {
          try {
            fs.rmSync(dir, { recursive: true, force: true });
          } catch {
            // A leftover temp directory is not worth failing the execution for.
          }
        } else if (config.autoCleanup && !ephemeral && !config.persistFiles) {
          // A user-named workingDir without persistFiles: clean up only the
          // code file we wrote, leaving the workspace itself intact.
          try {
            fs.rmSync(file, { force: true });
          } catch {
            // Non-fatal.
          }
        }
      }
    },
  };
}

/** Build the runner for a config, or throw naming what is registered. */
export function createSandboxRunner(config: SandboxConfig): SandboxRunner {
  const type = config.sandboxType.toLowerCase();
  const factory = runners.get(type);
  if (factory) return factory(config);
  if (isSubprocess(type)) return createSubprocessRunner(config);
  if (COMPUTE_SANDBOXES.includes(type)) return computeRunner(type);
  throw new Error(
    `No sandbox runner is registered for "${config.sandboxType}" (available: ${sandboxRunnerNames().join(', ')}).\n` +
    `  A remote sandbox is a provider integration: register one with registerSandboxRunner('${config.sandboxType}', ...).`
  );
}

/**
 * Run `code` in a sandbox, exactly as Python's `Agent.execute_code` does:
 * resolve where it runs, analyse it first, execute, and attach the warnings
 * to the result rather than only logging them.
 *
 * Runners are cached per sandbox type in `runners`, so one that keeps its
 * instance (`persistFiles`) still has the previous call's files.
 */
export async function executeCodeInSandbox(params: {
  code: string;
  options?: ExecuteCodeOptions;
  /** The agent's own `sandbox` config, used when the call names no `runIn`. */
  defaultConfig?: SandboxConfig;
  runners: Map<string, SandboxRunner>;
  /** Used only to make the "no sandbox configured" error read naturally. */
  agentName: string;
  onWarning?: (message: string) => void;
}): Promise<SandboxResult> {
  const { code, runners, agentName, defaultConfig } = params;
  const options = params.options ?? {};
  const language = options.language ?? 'python';
  const config = options.runIn !== undefined ? resolveSandbox(options.runIn) : defaultConfig;
  if (!config) {
    throw new Error(
      `Agent ${agentName}: no sandbox configured. Either name a place on the call --\n` +
      "    agent.executeCode(code, { runIn: 'subprocess' })\n" +
      '  or set a default for every call with new Agent({ sandbox: true }).'
    );
  }

  let warnings: SecurityWarning[] = [];
  if (options.checkSecurity !== false) {
    warnings = checkCodeSafety(code, language);
    if (warnings.length > 0) params.onWarning?.(formatWarnings(warnings, config.sandboxType));
  }

  let runner = runners.get(config.sandboxType);
  if (!runner) {
    runner = createSandboxRunner(config);
    runners.set(config.sandboxType, runner);
  }
  const result = await runner.execute(code, { language, config });
  if (warnings.length > 0) {
    result.metadata = { ...(result.metadata ?? {}), securityWarnings: warnings };
  }
  return result;
}
