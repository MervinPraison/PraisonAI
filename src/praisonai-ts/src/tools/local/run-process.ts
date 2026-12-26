/** Run one program for a tool, with a time limit and bounded output. */
import type { ChildProcess } from 'child_process';
import { buildChildEnv } from '../../utils/child-env';
import { nodeBuiltin } from '../../utils/node-builtin';
import { timerDelay } from '../../utils/timers';

export interface RunProcessOptions {
  cwd?: string;
  /** Added to the few variables a program needs to start. Keys and tokens of this process are never passed on. */
  env?: Record<string, string>;
  /** The whole environment instead. For a program that the user configured, not one that a model chose. */
  fullEnv?: NodeJS.ProcessEnv;
  /** Let the shell of the system start `command`. */
  shell?: boolean;
  timeoutMs: number;
  signal?: AbortSignal;
  /** Characters of stdout and of stderr to keep. */
  maxOutput?: number;
  input?: string;
}

export interface ProcessResult {
  stdout: string;
  stderr: string;
  exitCode: number | null;
  /** Why it was stopped, when it did not end by itself. */
  stopped?: 'timeout' | 'cancelled';
  /** Whether a part of the output is left out. */
  truncated?: boolean;
}

/** Keeps the start and the end of a long output, and says what is left out. */
export class Output {
  private head = '';
  private tail = '';
  private total = 0;
  constructor(private readonly max: number) {}

  add(text: string): void {
    this.total += text.length;
    const free = Math.max(0, Math.ceil(this.max / 2) - this.head.length);
    this.head += text.slice(0, free);
    this.tail += text.slice(free);
    const keep = Math.floor(this.max / 2);
    if (this.tail.length > keep * 2 + 1024) this.tail = this.tail.slice(-keep);
  }

  get truncated(): boolean {
    return this.tail.length > Math.floor(this.max / 2) || this.total !== this.head.length + this.tail.length;
  }

  toString(): string {
    const keep = Math.floor(this.max / 2);
    if (!this.truncated) return this.head + this.tail;
    const end = this.tail.slice(-keep);
    return `${this.head}\n... [${this.total - this.head.length - end.length} characters left out] ...\n${end}`;
  }
}

/** Loaded with the first program: the Agent can reach this file, and it has to load in a web view. */
let spawn: typeof import('child_process').spawn;

function killTree(child: ChildProcess): void {
  if (!child.pid) return;
  try {
    if (process.platform === 'win32') spawn('taskkill', ['/pid', String(child.pid), '/t', '/f'], { stdio: 'ignore', env: buildChildEnv() }).on('error', () => child.kill());
    else process.kill(-child.pid, 'SIGKILL'); // The whole group: what the program started ends too.
  } catch {
    child.kill('SIGKILL');
  }
}

/**
 * A program in its own group does not get the Ctrl+C of the terminal, so it is
 * ended here when this process ends.
 */
const running = new Set<ChildProcess>();
const SIGNALS = ['SIGINT', 'SIGTERM', 'SIGHUP'] as const;

function endAll(): void {
  for (const child of running) killTree(child);
  running.clear();
  process.off('exit', endAll);
  for (const signal of SIGNALS) process.off(signal, onSignal);
}

function onSignal(signal: NodeJS.Signals): void {
  endAll();
  // Nobody else handles it: end as without this listener.
  if (process.listenerCount(signal) === 0) process.kill(process.pid, signal);
}

function track(child: ChildProcess): void {
  if (running.size === 0) {
    process.on('exit', endAll);
    for (const signal of SIGNALS) process.on(signal, onSignal);
  }
  running.add(child);
}

function untrack(child: ChildProcess): void {
  if (running.delete(child) && running.size === 0) endAll();
}

/** Rejects only when the program cannot be started. */
export async function runProcess(command: string, args: readonly string[], options: RunProcessOptions): Promise<ProcessResult> {
  const { cwd, env, fullEnv, shell, timeoutMs, signal, maxOutput = 10_000, input } = options;
  spawn ??= (await nodeBuiltin('child_process')).spawn;
  signal?.throwIfAborted();
  return new Promise((resolve, reject) => {
    const child = spawn(command, args, {
      cwd,
      env: fullEnv ?? buildChildEnv(env),
      shell,
      stdio: ['pipe', 'pipe', 'pipe'],
      detached: process.platform !== 'win32',
      windowsHide: true,
    });
    track(child);
    const stdout = new Output(maxOutput);
    const stderr = new Output(maxOutput);
    let stopped: ProcessResult['stopped'];
    let drain: ReturnType<typeof setTimeout> | undefined;
    child.stdout.setEncoding('utf8').on('data', (text: string) => stdout.add(text));
    child.stderr.setEncoding('utf8').on('data', (text: string) => stderr.add(text));
    child.stdin.on('error', () => {}); // It may end without reading its input.
    child.stdin.end(input ?? '');

    const stop = (why: 'timeout' | 'cancelled') => {
      stopped ??= why;
      killTree(child);
    };
    const onAbort = () => stop('cancelled');
    const timer = setTimeout(() => stop('timeout'), timerDelay(timeoutMs));
    signal?.addEventListener('abort', onAbort, { once: true });
    const clear = () => {
      untrack(child);
      clearTimeout(timer);
      if (drain) clearTimeout(drain);
      signal?.removeEventListener('abort', onAbort);
    };

    child.on('error', (error) => {
      clear();
      reject(error);
    });
    // `close` waits for the pipes, which a background program may hold open for ever.
    child.on('exit', () => {
      drain = setTimeout(() => {
        child.stdout.destroy();
        child.stderr.destroy();
      }, 1000);
    });
    child.on('close', (exitCode) => {
      clear();
      resolve({ stdout: String(stdout), stderr: String(stderr), exitCode, ...(stopped && { stopped }), ...((stdout.truncated || stderr.truncated) && { truncated: true }) });
    });
  });
}
