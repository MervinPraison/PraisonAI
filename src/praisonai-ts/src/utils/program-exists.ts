import { accessSync, constants, statSync } from 'fs';
import * as path from 'path';

/**
 * Whether `spawn(name)` would find a program. `which` is not there on Windows.
 * There only `.exe` and `.com` count: Node starts the `.cmd` files of npm with a
 * shell only, which would read the arguments as commands.
 */
export function programExists(name: string, env: NodeJS.ProcessEnv = process.env, platform: string = process.platform): boolean {
  const windows = platform === 'win32';
  const names = !windows || /\.(?:exe|com)$/i.test(name) ? [name] : [`${name}.com`, `${name}.exe`];
  // Windows writes `Path`, and a copy of `process.env` no longer ignores case.
  const [, places = ''] = Object.entries(env).find(([key]) => key === 'PATH' || (windows && key.toUpperCase() === 'PATH')) ?? [];
  const folders = /[/\\]/.test(name) ? [''] : places.split(windows ? ';' : ':').filter(Boolean);
  return folders.some((folder) => names.some((one) => {
    const file = folder ? path.join(folder, one) : one;
    try {
      accessSync(file, constants.X_OK);
      return statSync(file).isFile();
    } catch {
      return false;
    }
  }));
}
