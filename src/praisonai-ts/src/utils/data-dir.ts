import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { findDataDir } from './find-data-dir';

/** PraisonAI data directory: see {@link findDataDir}. */
export function getDataDir(): string {
  return findDataDir(fs, os, path);
}
