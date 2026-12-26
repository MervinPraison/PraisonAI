import { execFileSync, type ExecFileSyncOptions } from 'child_process';
import * as path from 'path';

/** Run npm. On Windows it is a batch file, which Node does not start, so the script behind it runs there. */
export function runNpm(args: string[], options: ExecFileSyncOptions = {}): void {
  if (process.platform !== 'win32') execFileSync('npm', args, options);
  else execFileSync(process.execPath, [path.join(path.dirname(process.execPath), 'node_modules', 'npm', 'bin', 'npm-cli.js'), ...args], options);
}
