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

/** Hold `file`, or give false when another program does. The folder has to exist. */
function hold(file: string): boolean {
  const held = `${file}.lock`;
  try {
    fs.closeSync(fs.openSync(held, 'wx'));
    return true;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
    const age = Date.now() - (fs.statSync(held, { throwIfNoEntry: false })?.mtimeMs ?? Date.now());
    if (age > STALE_LOCK_MS) fs.rmSync(held, { force: true });
    return false;
  }
}
const letGo = (file: string) => fs.rmSync(`${file}.lock`, { force: true });
const aMoment = () => new Promise((resolve) => setTimeout(resolve, 10 + Math.random() * 20));

/** Run `work` while no other program that uses this function, for the same file, does. */
export async function withLock<R>(file: string, work: () => Promise<R>): Promise<R> {
  while (!hold(file)) await aMoment();
  try {
    return await work();
  } finally {
    letGo(file);
  }
}

/**
 * Read, change and save `file` while no other command does. `change` edits the
 * value in place or returns a new one; when it throws, nothing is saved.
 */
export async function updateJson<T, R = void>(file: string, fallback: T, change: (value: T) => R): Promise<R> {
  fs.mkdirSync(path.dirname(file), { recursive: true, mode: 0o700 });
  while (!hold(file)) await aMoment();
  try {
    const value = readJson(file, fallback);
    const result = change(value);
    writeJson(file, value);
    return result;
  } finally {
    letGo(file);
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
