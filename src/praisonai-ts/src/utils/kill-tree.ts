import type { ChildProcess, spawn as Spawn } from 'child_process';
import { buildChildEnv } from './child-env';

/**
 * End a program and all that it started. On Windows `child.kill()` ends only the
 * program itself, so `taskkill` does it there, at once whatever `signal` says.
 * Elsewhere the program has to lead a group: start it with `detached`.
 */
export function killTree(child: ChildProcess, spawn: typeof Spawn, signal: NodeJS.Signals = 'SIGKILL', platform: string = process.platform): void {
  if (!child.pid) return;
  try {
    if (platform === 'win32') spawn('taskkill', ['/pid', String(child.pid), '/t', '/f'], { stdio: 'ignore', env: buildChildEnv() }).on('error', () => child.kill());
    else process.kill(-child.pid, signal);
  } catch {
    child.kill(signal);
  }
}
