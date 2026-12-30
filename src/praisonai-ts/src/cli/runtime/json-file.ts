/**
 * JSON files that several commands may read and change at the same time.
 */
import * as fs from 'fs';
import * as path from 'path';
import { randomUUID } from '../../utils/uuid';

/** The value saved in `file`, or `fallback` when nothing was saved yet. A damaged file is an error. */
export function readJson<T>(file: string, fallback: T): T {
  let text: string;
  try {
    text = fs.readFileSync(file, 'utf8');
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return fallback;
    throw error;
  }
  try {
    return JSON.parse(text) as T;
  } catch {
    throw new Error(`${file} is not valid JSON. Repair the file, or move it away to start again.`);
  }
}

/** Replace `file` in one step, so a reader sees the old value or the new one. Readable by its owner only. */
export function writeJson(file: string, value: unknown): void {
  fs.mkdirSync(path.dirname(file), { recursive: true, mode: 0o700 });
  const temporary = `${file}.${process.pid}.${randomUUID().slice(0, 8)}.tmp`;
  try {
    fs.writeFileSync(temporary, JSON.stringify(value, null, 2), { mode: 0o600 });
    fs.renameSync(temporary, file);
  } catch (error) {
    fs.rmSync(temporary, { force: true });
    throw error;
  }
}

/** A lock left behind by a command that was killed is ignored after this time. */
const STALE_LOCK_MS = 10_000;
const isStale = (lock: string): boolean => Date.now() - (fs.statSync(lock, { throwIfNoEntry: false })?.mtimeMs ?? Date.now()) > STALE_LOCK_MS;

/** Hold `file`, and get the function that lets it go; nothing when another program has it. The folder has to exist. */
function hold(file: string): (() => void) | undefined {
  const lock = `${file}.lock`;
  const since = Date.now();
  try {
    fs.closeSync(fs.openSync(lock, 'wx'));
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
    // Others may have seen the old lock too, and one of them may hold a new one by now:
    // so one at a time removes it, after another look.
    const letGo = isStale(lock) ? hold(lock) : undefined;
    try {
      if (letGo && isStale(lock)) fs.rmSync(lock, { force: true });
    } finally {
      letGo?.();
    }
    return undefined;
  }
  // After that time another program may have taken over. If none has, the next one removes the lock.
  return () => { if (Date.now() - since <= STALE_LOCK_MS) fs.rmSync(lock, { force: true }); };
}
const aMoment = () => new Promise((resolve) => setTimeout(resolve, 10 + Math.random() * 20));

/** Run `work` while no other program that uses this function, for the same file, does. */
export async function withLock<R>(file: string, work: () => Promise<R>): Promise<R> {
  let letGo;
  while (!(letGo = hold(file))) await aMoment();
  try {
    return await work();
  } finally {
    letGo();
  }
}

/**
 * Read, change and save `file` while no other command does. `change` edits the
 * value in place or returns a new one; when it throws, nothing is saved.
 */
export async function updateJson<T, R = void>(file: string, fallback: T, change: (value: T) => R): Promise<R> {
  fs.mkdirSync(path.dirname(file), { recursive: true, mode: 0o700 });
  let letGo;
  while (!(letGo = hold(file))) await aMoment();
  try {
    const value = readJson(file, fallback);
    const result = change(value);
    writeJson(file, value);
    return result;
  } finally {
    letGo();
  }
}

/**
 * Add `lines` to a text file with one entry on each line, while no other command does, and keep the
 * last `limit` entries. `afresh` drops those that were there. Returns what the file has now.
 */
export async function addLines(file: string, lines: readonly string[], limit: number, afresh = false): Promise<string[]> {
  return withLock(file, async () => {
    const all = [...(afresh ? [] : await readLines(file)), ...lines];
    all.splice(0, all.length - limit);
    await fs.promises.writeFile(file, all.join('\n'), { mode: 0o600 });
    return all;
  });
}

/** The entries of such a file; none when it does not exist. */
export async function readLines(file: string): Promise<string[]> {
  try {
    return (await fs.promises.readFile(file, 'utf-8')).trim().split('\n').filter(Boolean);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return [];
    throw error;
  }
}

/** Rename a damaged file, so that saving does not destroy what a person could still read in it. Returns the new name. */
export function keepDamaged(file: string): string {
  const name = `${file}.corrupt-${Date.now()}`;
  let kept = name;
  for (let n = 1; fs.existsSync(kept); n++) kept = `${name}-${n}`;
  fs.renameSync(file, kept);
  return kept;
}
