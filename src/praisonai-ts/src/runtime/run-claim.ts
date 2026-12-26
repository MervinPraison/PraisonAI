/**
 * One run, one process: who works on a run holds a lock on a small file beside the
 * journal (`journal.db-locks/`), one for each run.
 *
 * The lock is SQLite's own on that file, which the operating system gives back the moment
 * the process ends, however it ends. So nobody has to guess from a time or a process id
 * whether the other one is still alive, and a tool may keep the process busy for as long as
 * it likes. It holds between threads, processes and containers, wherever SQLite itself can
 * share the journal. The tables stay those of Python, which does not know the lock.
 */
import { createHash } from 'crypto';
import { closeSync, existsSync, mkdirSync, openSync, unlinkSync } from 'fs';
import { dirname, join } from 'path';
import { openWithAnyDriver, type SqliteConnection } from '../db/sqlite-driver';

/** Referred to from here, so that no lock is given back because its owner was collected. */
const held = new Set<SqliteConnection>();

const lockFile = (journal: string, runId: string): string =>
  // An id can be any text, and a file name cannot.
  join(`${journal}-locks`, createHash('sha256').update(runId).digest('hex').slice(0, 32));

const isTaken = (error: any): boolean => /SQLITE_BUSY|SQLITE_LOCKED|database is locked/.test(`${error?.code} ${error?.message}`);

async function lock(file: string, waitMs: number): Promise<SqliteConnection | undefined> {
  const { connection } = await openWithAnyDriver(file);
  try {
    connection.exec(`PRAGMA busy_timeout = ${waitMs}`);
    connection.exec('BEGIN EXCLUSIVE');
    return connection;
  } catch (error) {
    connection.close();
    if (isTaken(error)) return undefined;
    throw error;
  }
}

/** `forgetClaim` in another process may remove the file just when this one has opened it: SQLite says "disk I/O error" then. */
async function insist<T>(work: () => Promise<T>, tries = 5): Promise<T> {
  try {
    return await work();
  } catch (error) {
    if (tries <= 1) throw error;
    return insist(work, tries - 1);
  }
}

/** Take the run, or `undefined` when it is taken. `over`: the run has ended, and its file is not needed again. */
export async function claimRun(journal: string, runId: string): Promise<((over: boolean) => void) | undefined> {
  const file = lockFile(journal, runId);
  const connection = await insist(() => {
    makePrivateFile(file);
    // `isClaimed` holds a lock for a moment as well.
    return lock(file, 100);
  });
  if (!connection) return undefined;
  held.add(connection);
  return (over) => {
    if (!held.delete(connection)) return;
    connection.close();
    // Whoever takes the file between these two lines reads in the journal that the run has ended.
    if (over) forgetClaim(journal, runId);
  };
}

export async function isClaimed(journal: string, runId: string): Promise<boolean> {
  const file = lockFile(journal, runId);
  return insist(async () => {
    if (!existsSync(file)) return false;
    const connection = await lock(file, 0);
    connection?.close();
    return !connection;
  });
}

/** Remove the file of a run that ended. Windows keeps one that is open, which does no harm. */
export function forgetClaim(journal: string, runId: string): void {
  try {
    unlinkSync(lockFile(journal, runId));
  } catch { /* there is none, or it is in use */ }
}

/** Make the file, and the folders above it, for the current user only. What is there stays as it is. */
export function makePrivateFile(path: string): void {
  if (existsSync(path)) return;
  mkdirSync(dirname(path), { recursive: true, mode: 0o700 });
  try {
    // Only a new file is opened here: closing one that SQLite has open would undo its locks.
    closeSync(openSync(path, 'wx', 0o600));
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
  }
}
