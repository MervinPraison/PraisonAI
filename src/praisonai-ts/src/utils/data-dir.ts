import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { findDataDir } from './find-data-dir';

/** PraisonAI data directory: see {@link findDataDir}. */
export function getDataDir(): string {
  return findDataDir(fs, os, path);
}

/** Is the file in the data directory, or one level below it? A link counts as the file it points to. */
export function isOwnFile(file: string): boolean {
  const own = getDataDir();
  const folder = path.dirname(fs.realpathSync(file));
  return fs.existsSync(own) && [folder, path.dirname(folder)].includes(fs.realpathSync(own));
}
