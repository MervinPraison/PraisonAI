/**
 * A step cache in a file, so that a flow goes on in a new process (Python: `FileStepCache`).
 * For Node only: `praisonai/core` does not load it.
 */

import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { readJson, updateJson, withLock } from '../cli/runtime/json-file';
import { plain, type StepCacheEntry, type StepCacheProtocol } from './step-cache';

type Entries = Record<string, StepCacheEntry>;

/** Windows may refuse to read, replace or remove a file while another process does so: then try again, up to ten times. */
async function patiently<T>(work: () => T | Promise<T>): Promise<T> {
  for (let attempt = 1; ; attempt++) {
    try {
      return await work();
    } catch (error) {
      const busy = process.platform === 'win32' && ['EPERM', 'EACCES', 'EBUSY'].includes((error as NodeJS.ErrnoException).code ?? '');
      if (!busy || attempt === 10) throw error;
      await new Promise((resolve) => setTimeout(resolve, 10 * attempt));
    }
  }
}

/**
 * Keeps the finished steps of a flow in a JSON file. After a crash, or with a new start
 * of the program, the flow goes on with the step that had not finished:
 *
 * ```ts
 * import { AgentFlow, FileStepCache } from 'praisonai';
 *
 * const flow = new AgentFlow({ name: 'report', steps, cache: new FileStepCache('run.json') });
 * await flow.run('tea');   // stops at step 4
 * await flow.run('tea');   // in the next process: steps 1 to 3 come from run.json
 * ```
 *
 * What makes two steps the same is told at the `cache` option of `AgentFlow`. A step that
 * was at work when the process ended runs again as a whole, with what it had sent or
 * booked already.
 *
 * The file holds the answers, the variables and the conversations of the agents as plain
 * text that only its owner may read. Several processes may use one file. Each step reads
 * and writes all of it, and nothing is ever removed: delete the file or call `clear()`
 * when the work is done. Files written by Python's `FileStepCache` do not help here, nor
 * the other way round: the text of a function is part of the key.
 */
export class FileStepCache implements StepCacheProtocol {
  /** The full path of the file. */
  readonly path: string;
  /** What was read last, and which state of the file that was. */
  private read?: { state: string; entries: Entries };

  /** @param file - `~` is the home folder. A file that is not there is an empty cache. Throws when it holds something else. */
  constructor(file: string) {
    this.path = path.resolve(file.replace(/^~(?=$|[\\/])/, () => os.homedir()));
    this.checked(readJson(this.path, {}));
  }

  async get(key: string): Promise<StepCacheEntry | undefined> {
    return patiently(async () => {
      const stat = await fs.promises.stat(this.path).catch((error) => {
        if (error.code !== 'ENOENT') throw error;
      });
      if (!stat) return undefined;
      const state = `${stat.ino} ${stat.mtimeMs} ${stat.size}`;
      // The file is only ever replaced as a whole, so it can be read while another process writes.
      if (this.read?.state !== state) this.read = { state, entries: this.checked(readJson(this.path, {})) };
      return this.read.entries[key];
    });
  }

  /** Add an entry to those in the file. Rejects, and leaves the file as it was, when the entry is no plain data. */
  async set(key: string, value: StepCacheEntry): Promise<void> {
    const entry = plain(value, '') as StepCacheEntry;
    await patiently(() => updateJson<Entries>(this.path, {}, (entries) => { this.checked(entries)[key] = entry; }));
  }

  /** Add an entry unless there is one under `key`, also when several processes try at once. */
  async add(key: string, value: StepCacheEntry): Promise<boolean> {
    const entry = plain(value, '') as StepCacheEntry;
    return patiently(() => updateJson<Entries, boolean>(this.path, {}, (entries) => {
      if (key in this.checked(entries)) return false;
      entries[key] = entry;
      return true;
    }));
  }

  /** Remove the file. */
  async clear(): Promise<void> {
    if (!fs.existsSync(this.path)) return;
    await patiently(() => withLock(this.path, () => fs.promises.rm(this.path, { force: true })));
  }

  private checked(entries: unknown): Entries {
    if (typeof entries !== 'object' || entries === null || Array.isArray(entries)) throw new Error(`${this.path} is not a step cache file.`);
    return entries as Entries;
  }
}
