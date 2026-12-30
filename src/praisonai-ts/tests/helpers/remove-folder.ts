import { rmSync } from 'fs';

/**
 * Delete the folder of a test. A SQLite store stays open as long as the process
 * runs, and Windows deletes no open file: there the folder may stay, which says
 * nothing about the test.
 */
export function removeFolder(folder: string): void {
  try {
    rmSync(folder, { recursive: true, force: true });
  } catch (error) {
    if (process.platform !== 'win32' || !['EBUSY', 'EPERM', 'ENOTEMPTY'].includes((error as NodeJS.ErrnoException).code!)) throw error;
  }
}
