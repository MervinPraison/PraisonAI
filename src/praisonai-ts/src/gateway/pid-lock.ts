/**
 * The file that says which process is the gateway of an address.
 *
 * Python parity: `GatewayPIDLock` in praisonai_bot/gateway/port_utils.py. Both
 * languages use the same file, so each can stop a gateway of the other.
 *
 * Its lines are the process id, the host, the port, when it was written and when
 * the process began (seconds since 1970), then a line where Python keeps a
 * certificate, and one that Python does not read: `<boot>:<ticks>`, the start of
 * the process as Linux counts it, which stays the same when the clock is set.
 */
import { linkSync, mkdirSync, readFileSync, rmSync, statSync, unlinkSync, writeFileSync } from 'fs';
import { homedir } from 'os';
import { join } from 'path';

export interface GatewayLockInfo {
  pid: number;
  host: string;
  port: number;
  /** When the file was written, in seconds since 1970. */
  timestamp: number;
  /** When the process began, in seconds since 1970, if the file says so. */
  createTime?: number;
  /** The same as `<boot>:<ticks>`, which Linux does not change when the clock is set. */
  mark?: string;
  /** Whether the process runs, and is still the one that wrote the file as far as the system tells. */
  isRunning: boolean;
}

export interface GatewayPIDLockOptions {
  /** Default: ~/.praisonai */
  lockDir?: string;
  /** Default: 127.0.0.1 */
  host?: string;
  /** Default: 8765 */
  port?: number;
}

/** Seconds that two ways to tell when a process began may differ. */
const TOLERANCE = 2;
/** After this many seconds a file that is still not complete was left by a process that ended while it wrote. */
const HALF_WRITTEN = 2;

export class GatewayPIDLock {
  readonly lockFile: string;
  private readonly host: string;
  private readonly port: number;
  /** The text of the file while it is ours. */
  private held?: string;

  constructor({ lockDir = join(homedir(), '.praisonai'), host = '127.0.0.1', port = 8765 }: GatewayPIDLockOptions = {}) {
    this.host = host;
    this.port = port;
    this.lockFile = join(lockDir, `gateway-${host.replace(/[.:/\\]/g, '_')}-${port}.pid`);
  }

  /** False when another live process holds it. Throws when the file cannot be written. */
  async acquireLock(): Promise<boolean> {
    for (const until = Date.now() + 10_000; Date.now() < until;) {
      const text = this.read();
      if (text === undefined) {
        if (await this.claim()) return true;
      } else {
        const info = await describe(text);
        if (info?.isRunning) {
          if (info.pid !== process.pid) return false;
          this.held = text;
          return true;
        }
        if (this.removeStale(text)) continue;
      }
      await new Promise((resolve) => setTimeout(resolve, 20)); // Another process is at it.
    }
    throw new Error(`${this.lockFile} could not be claimed: other processes keep changing it.`);
  }

  /** Remove the file if it is still the one that this object claimed. */
  releaseLock(): void {
    try {
      if (this.held !== undefined && this.read() === this.held) unlinkSync(this.lockFile);
    } catch { /* The next gateway sees that this process ended. */ }
    this.held = undefined;
  }

  /** Remove the file of a gateway that ended. False when a running one holds it, or it cannot be removed. */
  async clearStale(): Promise<boolean> {
    try {
      const text = this.read();
      return text === undefined || (!(await describe(text))?.isRunning && this.removeStale(text));
    } catch {
      return false;
    }
  }

  /** Undefined when there is no file, or it names no process. */
  async getLockInfo(): Promise<GatewayLockInfo | undefined> {
    const text = this.read();
    return text === undefined ? undefined : describe(text);
  }

  /** Undefined when there is no file. */
  private read(): string | undefined {
    try {
      return readFileSync(this.lockFile, 'utf8');
    } catch (error) {
      if (codeOf(error) === 'ENOENT' || codeOf(error) === 'ENOTDIR') return undefined;
      throw error;
    }
  }

  /** False when another process was faster. */
  private async claim(): Promise<boolean> {
    const { started, mark = '' } = await startOf(process.pid);
    // Python compares the time to a thousandth of a second, which only Linux tells exactly. An empty line stands for unknown.
    const text = `${[process.pid, this.host, this.port, Math.floor(Date.now() / 1000), mark && started, '', mark].join('\n')}\n`;
    const draft = `${this.lockFile}.${process.pid}-${Math.random().toString(36).slice(2)}.tmp`;
    mkdirSync(join(this.lockFile, '..'), { recursive: true });
    try {
      writeFileSync(draft, text);
      try {
        // The name appears with the whole text behind it, and only if it is free.
        linkSync(draft, this.lockFile);
      } catch (error) {
        if (codeOf(error) === 'EEXIST') return false;
        this.create(text); // No hard links here.
      }
      this.held = text;
      return true;
    } catch (error) {
      if (codeOf(error) === 'EEXIST') return false;
      throw error;
    } finally {
      try { rmSync(draft, { force: true }); } catch { /* It was not written either. */ }
    }
  }

  private create(text: string): void {
    try {
      writeFileSync(this.lockFile, text, { flag: 'wx' });
    } catch (error) {
      if (codeOf(error) === 'ENOSPC' || codeOf(error) === 'EDQUOT' || codeOf(error) === 'EIO') rmSync(this.lockFile, { force: true });
      throw error;
    }
  }

  /**
   * Remove the file if it still has this text. One process at a time, or a slow
   * one would remove what the next gateway wrote in the meantime. False when
   * another process is at it, or may still be writing the file.
   */
  private removeStale(text: string): boolean {
    if (!parse(text) && ageOf(this.lockFile) < HALF_WRITTEN) return false;
    const guard = `${this.lockFile}.stale`;
    try {
      writeFileSync(guard, '', { flag: 'wx' });
    } catch (error) {
      if (codeOf(error) !== 'EEXIST') throw error;
      if (ageOf(guard) > HALF_WRITTEN) rmSync(guard, { force: true }); // Its process ended before the next line.
      return false;
    }
    try {
      // `rmSync`: Python does not know the guard, and may remove the file at the same moment.
      if (this.read() === text) rmSync(this.lockFile, { force: true });
      return true;
    } finally {
      rmSync(guard, { force: true });
    }
  }
}

/** The state of a process and what follows it in `/proc/<pid>/stat`, after the name, which may hold anything. */
const linuxStat = (pid: number): string[] => readFileSync(`/proc/${pid}/stat`, 'utf8').split(') ').pop()!.split(' ');

/** Whether a process with this id runs, whichever it is. */
export function isProcessRunning(pid: number): boolean {
  try {
    process.kill(pid, 0); // Signal 0 only asks whether the process is there.
  } catch (error) {
    if (codeOf(error) !== 'EPERM') return false; // EPERM: it is there, and belongs to somebody else.
  }
  try {
    // Z and X: it ended, and its parent has not asked how yet.
    return process.platform !== 'linux' || !'ZX'.includes(linuxStat(pid)[0]);
  } catch {
    return true;
  }
}

/** When a running process began, in seconds since 1970 and as the mark of the file. Empty when the system does not say. */
async function startOf(pid: number): Promise<{ started?: number; mark?: string }> {
  try {
    if (process.platform === 'linux') {
      const ticks = linuxStat(pid)[19]; // Since the boot, always 100 a second.
      const boot = Number(/^btime (\d+)/m.exec(readFileSync('/proc/stat', 'utf8'))![1]);
      return { started: Number(ticks) / 100 + boot, mark: `${readFileSync('/proc/sys/kernel/random/boot_id', 'utf8').trim()}:${ticks}` };
    }
    return { started: Date.now() / 1000 - (pid === process.pid ? process.uptime() : await secondsRunning(pid)) };
  } catch {
    return {};
  }
}

/** Whether the process that wrote the file still runs, as far as the system tells. */
export const isStillRunning = async (info: Omit<GatewayLockInfo, 'isRunning'>): Promise<boolean> => (await isSameProcess(info)) ?? true;

/**
 * Whether the process with the id of the file is the one that wrote it: the system gives the id of a process
 * that ended to another program. Undefined when it runs and the system does not say since when.
 */
export async function isSameProcess({ pid, timestamp, createTime, mark }: Omit<GatewayLockInfo, 'isRunning'>): Promise<boolean | undefined> {
  if (!isProcessRunning(pid)) return false;
  const now = await startOf(pid);
  if (mark && now.mark) return mark === now.mark;
  if (now.started === undefined) return undefined;
  // Without its start in the file: the gateway began before it wrote the file, and what got its id began after that.
  return createTime === undefined ? now.started <= timestamp + TOLERANCE : Math.abs(now.started - createTime) <= TOLERANCE;
}

/** For macOS and Windows. Throws when the system does not say. */
async function secondsRunning(pid: number): Promise<number> {
  const { runProcess } = await import('../tools/local/run-process');
  if (process.platform === 'win32') {
    const { stdout } = await runProcess(`${process.env.SystemRoot ?? 'C:\\Windows'}\\System32\\WindowsPowerShell\\v1.0\\powershell.exe`, [
      '-NoProfile', '-NonInteractive', '-Command', `[int]((Get-Date) - (Get-Process -Id ${pid} -ErrorAction Stop).StartTime).TotalSeconds`,
    ], { timeoutMs: 10_000 });
    return Number(/^\s*(\d+)\s*$/.exec(stdout)![1]);
  }
  const { stdout } = await runProcess('ps', ['-o', 'etime=', '-p', String(pid)], { timeoutMs: 5000 });
  return elapsedSeconds(stdout);
}

/** `[[days-]hours:]minutes:seconds`, as `ps` writes how long a process runs. */
export function elapsedSeconds(etime: string): number {
  const [, days = 0, hours = 0, minutes, seconds] = /^\s*(?:(?:(\d+)-)?(\d+):)?(\d+):(\d+)\s*$/.exec(etime)!;
  return ((Number(days) * 24 + Number(hours)) * 60 + Number(minutes)) * 60 + Number(seconds);
}

function parse(text: string): Omit<GatewayLockInfo, 'isRunning'> | undefined {
  const [pid, host, port, timestamp, created, , mark] = text.split('\n').map((line) => line.trim());
  // 0 and the numbers below stand for groups of processes: they must never get a signal.
  if (!/^[1-9]\d{0,9}$/.test(pid) || Number(pid) > 0x7fffffff || !host || !/^\d+$/.test(port ?? '') || !/^\d+$/.test(timestamp ?? '')) return undefined;
  const createTime = created ? Number(created) : NaN;
  return { pid: Number(pid), host, port: Number(port), timestamp: Number(timestamp), ...(Number.isFinite(createTime) && { createTime }), ...(mark && { mark }) };
}

async function describe(text: string): Promise<GatewayLockInfo | undefined> {
  const info = parse(text);
  return info && { ...info, isRunning: await isStillRunning(info) };
}

/** Seconds since the file changed. 0 when another process has just removed it; endless when the clock of its disk is far ahead. */
function ageOf(file: string): number {
  try {
    const age = Date.now() / 1000 - statSync(file).mtimeMs / 1000;
    return age < -HALF_WRITTEN ? Infinity : age;
  } catch (error) {
    return codeOf(error) === 'ENOENT' ? 0 : Infinity;
  }
}

const codeOf = (error: unknown): string | undefined => (error as NodeJS.ErrnoException).code;
