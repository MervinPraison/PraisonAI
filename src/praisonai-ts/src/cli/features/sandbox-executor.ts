/**
 * Sandbox Executor - command filtering before running a command on the host.
 *
 * Every mode checks the command text against allow/deny lists and then runs it
 * on the host as the current user. It is not isolation and not a security
 * boundary (see SECURITY.md, "Not a security boundary"): a filter over a
 * command string cannot be complete. For untrusted commands use an isolating
 * backend from praisonai-sandbox (Docker, Sandlock, E2B, ...).
 *
 * Mode names are kept for compatibility and describe what is filtered:
 * - `basic` (default): deny-listed commands, paths and shell patterns; the
 *   command runs through `sh`.
 * - `strict`: the same filter and no shell, so `*`, `~` and shell built-ins are
 *   not available.
 * - `network-isolated`: as basic, plus network-tool names refused and proxy
 *   variables pointed at a dead port. The process still has network access.
 * - `disabled`: nothing runs.
 *
 * Every mode passes only basic host variables (PATH, HOME, locale, ...) to the
 * command. Pass others with `env`, or name them in
 * `PRAISONAI_SHELL_ENV_ALLOWLIST`.
 */

import { posix } from 'path';
import { buildChildEnv } from '../../utils/child-env';

export type SandboxMode = 'disabled' | 'basic' | 'strict' | 'network-isolated';

export interface SandboxConfig {
  mode: SandboxMode;
  allowedCommands?: string[];
  blockedCommands?: string[];
  blockedPaths?: string[];
  timeout?: number;
  maxOutputSize?: number;
  cwd?: string;
  env?: Record<string, string>;
}

export interface ExecutionResult {
  success: boolean;
  stdout: string;
  stderr: string;
  exitCode: number;
  duration: number;
  truncated?: boolean;
}

/**
 * Default blocked commands (dangerous operations)
 */
export const DEFAULT_BLOCKED_COMMANDS = [
  'rm -rf /',
  'rm -rf /*',
  'rm -rf ~',
  'rm -rf ~/*',
  'mkfs',
  'dd if=/dev/zero',
  'dd if=/dev/random',
  ':(){ :|:& };:',
  'chmod -R 777 /',
  'chown -R',
  'sudo rm',
  'sudo dd',
  'sudo mkfs',
  'shutdown',
  'reboot',
  'halt',
  'poweroff',
  'init 0',
  'init 6'
];

/**
 * Default blocked paths
 */
export const DEFAULT_BLOCKED_PATHS = [
  '/etc/passwd',
  '/etc/shadow',
  '/etc/sudoers',
  '/root',
  '~/.ssh',
  '~/.gnupg',
  '~/.aws',
  '~/.config/gcloud',
  '/var/log',
  '/boot',
  '/sys',
  '/proc'
];

/** Shell metacharacters that enable command chaining, substitution or variables */
export const SHELL_METACHAR_PATTERN = /[;|&`><$\r\n]/;

/** Commands that typically require network access */
export const NETWORK_COMMANDS = [
  'curl', 'wget', 'nc', 'netcat', 'ssh', 'scp', 'sftp', 'ftp', 'telnet',
  'ping', 'nslookup', 'dig', 'host', 'traceroute', 'tracepath', 'nmap',
  'socat', 'openssl', 'node', 'python', 'python3', 'ruby', 'perl',
];

/** Environment variables commonly used for network/proxy configuration */
const NETWORK_ENV_VARS = [
  'http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY',
  'ALL_PROXY', 'all_proxy', 'NO_PROXY', 'no_proxy',
  'FTP_PROXY', 'ftp_proxy', 'SOCKS_PROXY', 'socks_proxy',
];

export function containsShellMetacharacters(command: string): boolean {
  return SHELL_METACHAR_PATTERN.test(command);
}

/** Split a command into words as `sh` does: quotes and backslashes are resolved, nothing is expanded. */
function parseCommandParts(command: string): { cmd: string; args: string[] } {
  // A backslash outside quotes is part of the path on Windows.
  const word = process.platform === 'win32' ? /(?:[^\s"']|"[^"]*"|'[^']*')+/g : /(?:\\.|[^\s"'\\]|"(?:\\.|[^"\\])*"|'[^']*')+/g;
  const part = process.platform === 'win32' ? /"([^"]*)"|'([^']*)'/g : /"((?:\\.|[^"\\])*)"|'([^']*)'|\\(.)/g;
  const words = (command.match(word) ?? []).map((text) =>
    text.replace(part, (_, double?: string, single?: string, escaped?: string) =>
      double !== undefined ? double.replace(/\\(["\\])/g, '$1') : single ?? escaped ?? ''));
  return { cmd: words[0] ?? '', args: words.slice(1) };
}

function expandHome(word: string): string {
  return word.replace(/^~(?=\/|$)/, process.env.HOME || '~');
}

/**
 * Where each word of the command would point as a path: quotes and backslashes
 * removed, `~` expanded, `//`, `.` and `..` resolved, in lower case. Words count
 * whole, as a path can contain spaces, and in pieces, as an argument can be a
 * command itself.
 */
function commandPaths(command: string, words: string[], cwd: string): string[] {
  const whole = words.flatMap((word) => [word, ...word.split('=')]);
  const pieces = command.replace(/["'\\]/g, '').split(/[\s=]+/);
  return [...whole, ...pieces]
    .map((word) => posix.resolve(cwd, expandHome(word.replace(/^-[^/~]*/, ''))).toLowerCase());
}

function isWithin(target: string, folder: string): boolean {
  return target === folder || target.startsWith(folder.endsWith('/') ? folder : `${folder}/`);
}

/**
 * Command validator: string checks on the command text. A guard rail against
 * mistakes, not a boundary.
 */
export class CommandValidator {
  private blockedCommands: string[];
  private blockedPaths: string[];
  private allowedCommands?: string[];
  private networkIsolated: boolean;
  private cwd: string;

  constructor(config: Partial<SandboxConfig> = {}) {
    this.blockedCommands = config.blockedCommands || DEFAULT_BLOCKED_COMMANDS;
    this.blockedPaths = config.blockedPaths || DEFAULT_BLOCKED_PATHS;
    this.allowedCommands = config.allowedCommands;
    this.networkIsolated = config.mode === 'network-isolated';
    this.cwd = config.cwd || process.cwd();
  }

  /**
   * Validate a command
   */
  validate(command: string): { valid: boolean; reason?: string } {
    const trimmed = command.trim();
    if (!trimmed) {
      return { valid: false, reason: 'Empty command' };
    }

    if (containsShellMetacharacters(trimmed)) {
      return { valid: false, reason: 'Shell metacharacters are not allowed' };
    }

    const { cmd, args } = parseCommandParts(trimmed);
    // As written, and as the command receives it: without quotes, backslashes and extra spaces.
    const texts = [trimmed, [cmd, ...args].join(' ')].map((text) => text.toLowerCase());

    // Check allowlist first if specified
    if (this.allowedCommands) {
      if (!this.allowedCommands.includes(cmd.toLowerCase())) {
        return { valid: false, reason: `Command '${cmd}' not in allowlist` };
      }
    }

    // network-isolated: reject network-oriented commands (proxy env alone is insufficient)
    if (this.networkIsolated && NETWORK_COMMANDS.includes(cmd.toLowerCase())) {
      return { valid: false, reason: `Network command '${cmd}' blocked in network-isolated mode` };
    }

    // Check blocked commands
    for (const blocked of this.blockedCommands) {
      if (texts.some((text) => text.includes(blocked.toLowerCase()))) {
        return { valid: false, reason: `Blocked command pattern: ${blocked}` };
      }
    }

    // Check blocked paths, both as written and as the system would resolve them.
    // A working directory below a blocked path was chosen by the caller, so
    // relative paths there stay usable.
    const paths = commandPaths(trimmed, [cmd, ...args], this.cwd);
    const cwd = this.cwd.toLowerCase();
    for (const blockedPath of this.blockedPaths) {
      const expandedPath = expandHome(blockedPath).toLowerCase();
      if (
        texts.some((text) => text.includes(expandedPath)) ||
        (!isWithin(cwd, expandedPath) && paths.some((target) => isWithin(target, expandedPath)))
      ) {
        return { valid: false, reason: `Blocked path: ${blockedPath}` };
      }
    }

    // Check for shell injection patterns
    const dangerousPatterns = [
      /;\s*rm\s/i,
      /\|\s*rm\s/i,
      /`.*`/,
      /\$\(.*\)/,
      />\s*\/dev\/sd/i,
      />\s*\/dev\/null.*2>&1.*&/i
    ];

    for (const pattern of dangerousPatterns) {
      if (pattern.test(command)) {
        return { valid: false, reason: 'Potentially dangerous pattern detected' };
      }
    }

    return { valid: true };
  }
}

/**
 * Sandbox Executor: filters a command, then runs it on the host (not isolated).
 */
export class SandboxExecutor {
  private config: SandboxConfig;
  private validator: CommandValidator;

  constructor(config: Partial<SandboxConfig> = {}) {
    this.config = {
      mode: 'basic',
      timeout: 30000,
      maxOutputSize: 1024 * 1024, // 1MB
      cwd: process.cwd(),
      ...config
    };
    this.validator = new CommandValidator(this.config);
  }

  /**
   * Filter the command, then run it on the host as the current user
   */
  async execute(command: string): Promise<ExecutionResult> {
    const startTime = Date.now();

    // Disabled mode - no execution
    if (this.config.mode === 'disabled') {
      return {
        success: false,
        stdout: '',
        stderr: 'Sandbox execution is disabled',
        exitCode: 1,
        duration: 0
      };
    }

    // Validate command
    const validation = this.validator.validate(command);
    if (!validation.valid) {
      return {
        success: false,
        stdout: '',
        stderr: `Command rejected: ${validation.reason}`,
        exitCode: 1,
        duration: 0
      };
    }

    try {
      const result = await this.spawn(command);
      return {
        ...result,
        duration: Date.now() - startTime
      };
    } catch (error: any) {
      return {
        success: false,
        stdout: '',
        stderr: error.message,
        exitCode: 1,
        duration: Date.now() - startTime
      };
    }
  }

  /**
   * Spawn the command without shell when allowlisted or in strict mode
   */
  private async spawn(command: string): Promise<Omit<ExecutionResult, 'duration'>> {
    const { spawn } = await import('child_process');
    const env = this.buildEnv();
    const useDirectSpawn = Boolean(this.config.allowedCommands) || this.config.mode === 'strict';
    const { cmd, args } = parseCommandParts(command);

    return new Promise((resolve) => {
      const proc = useDirectSpawn
        ? spawn(cmd, args, {
            cwd: this.config.cwd,
            env,
            timeout: this.config.timeout,
            shell: false,
            stdio: ['pipe', 'pipe', 'pipe'],
          })
        : spawn('sh', ['-c', command], {
            cwd: this.config.cwd,
            env,
            timeout: this.config.timeout,
            stdio: ['pipe', 'pipe', 'pipe'],
          });

      let stdout = '';
      let stderr = '';
      let truncated = false;
      const maxSize = this.config.maxOutputSize || 1024 * 1024;

      proc.stdout?.on('data', (data) => {
        if (stdout.length < maxSize) {
          stdout += data.toString();
          if (stdout.length > maxSize) {
            stdout = stdout.slice(0, maxSize);
            truncated = true;
          }
        }
      });

      proc.stderr?.on('data', (data) => {
        if (stderr.length < maxSize) {
          stderr += data.toString();
          if (stderr.length > maxSize) {
            stderr = stderr.slice(0, maxSize);
            truncated = true;
          }
        }
      });

      proc.on('close', (code) => {
        resolve({
          success: code === 0,
          stdout,
          stderr,
          exitCode: code || 0,
          truncated
        });
      });

      proc.on('error', (error) => {
        resolve({
          success: false,
          stdout,
          stderr: error.message,
          exitCode: 1
        });
      });
    });
  }

  /**
   * Build environment variables based on the filter mode
   */
  private buildEnv(): Record<string, string> {
    const env = buildChildEnv(this.config.env);
    if (this.config.mode !== 'network-isolated') return env;

    // Proxy env vars alone do not block network; the validator also rejects network commands.
    for (const key of NETWORK_ENV_VARS) {
      delete env[key];
    }
    return {
      ...env,
      http_proxy: 'http://localhost:0',
      https_proxy: 'http://localhost:0',
      HTTP_PROXY: 'http://localhost:0',
      HTTPS_PROXY: 'http://localhost:0',
      no_proxy: '',
      NO_PROXY: '',
    };
  }

  /**
   * Check if a command would be allowed
   */
  wouldAllow(command: string): { allowed: boolean; reason?: string } {
    if (this.config.mode === 'disabled') {
      return { allowed: false, reason: 'Sandbox execution is disabled' };
    }
    const validation = this.validator.validate(command);
    return { allowed: validation.valid, reason: validation.reason };
  }

  /**
   * Get current filter mode
   */
  getMode(): SandboxMode {
    return this.config.mode;
  }

  /**
   * Update filter mode
   */
  setMode(mode: SandboxMode): void {
    this.config.mode = mode;
    this.validator = new CommandValidator(this.config);
  }
}

/**
 * Create a command executor that filters, then runs on the host
 */
export function createSandboxExecutor(config?: Partial<SandboxConfig>): SandboxExecutor {
  return new SandboxExecutor(config);
}

/**
 * Quick execute with the default (`basic`) filter, on the host
 */
export async function sandboxExec(command: string, config?: Partial<SandboxConfig>): Promise<ExecutionResult> {
  const executor = createSandboxExecutor(config);
  return executor.execute(command);
}
