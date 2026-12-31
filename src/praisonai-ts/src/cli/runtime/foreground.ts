/**
 * Programs that a command keeps running, and that another command can stop.
 *
 * The running command touches `<name>.run` while it lives and looks for
 * `<name>.stop`. No process id is stored, so nothing else is ever signalled.
 */
import { spawn } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import { buildChildEnv } from '../../utils/child-env';
import { cliPath } from './local-store';

const BEAT_MS = 250;
/** Without a sign of life for this long, the command that ran it is gone. */
const GONE_MS = 5_000;

const marker = (name: string, kind: 'run' | 'stop') => cliPath('running', `${encodeURIComponent(name)}.${kind}`);

export function isRunning(name: string): boolean {
  const beat = fs.statSync(marker(name, 'run'), { throwIfNoEntry: false });
  return beat !== undefined && Date.now() - beat.mtimeMs < GONE_MS;
}

/** Run `command` on this terminal until it ends. Resolves with its exit code; rejects when it cannot start. */
export async function runInForeground(name: string, command: string, args: string[], onStart: () => void): Promise<number> {
  if (isRunning(name)) throw new Error(`${name} is already running`);
  const run = marker(name, 'run');
  const stop = marker(name, 'stop');
  fs.mkdirSync(path.dirname(run), { recursive: true, mode: 0o700 });
  fs.rmSync(stop, { force: true });

  // API keys of this shell stay here, except the names in PRAISONAI_SHELL_ENV_ALLOWLIST.
  const child = spawn(command, args, { stdio: 'inherit', env: buildChildEnv() });
  let stopping = false;
  const end = () => {
    if (stopping) return;
    stopping = true;
    child.kill('SIGTERM');
    setTimeout(() => child.kill('SIGKILL'), GONE_MS).unref();
  };
  // Stay until the program has ended, so that the marker is removed.
  process.on('SIGINT', end);
  process.on('SIGTERM', end);
  const beat = setInterval(() => {
    const now = new Date();
    fs.utimesSync(run, now, now);
    if (fs.existsSync(stop)) end();
  }, BEAT_MS);
  try {
    return await new Promise<number>((resolve, reject) => {
      child.once('error', (error) => reject(new Error(`Could not start ${command}: ${error.message}`)));
      child.once('spawn', () => {
        fs.writeFileSync(run, '');
        onStart();
      });
      child.once('close', (code) => resolve(stopping ? 0 : code ?? 1));
    });
  } finally {
    clearInterval(beat);
    process.off('SIGINT', end);
    process.off('SIGTERM', end);
    fs.rmSync(run, { force: true });
    fs.rmSync(stop, { force: true });
  }
}

/** Ask the command that runs `name` to end it, and wait until it has. False when it is not running. */
export async function stopRunning(name: string): Promise<boolean> {
  if (!isRunning(name)) return false;
  fs.writeFileSync(marker(name, 'stop'), '');
  const deadline = Date.now() + 2 * GONE_MS;
  while (isRunning(name)) {
    if (Date.now() > deadline) throw new Error(`${name} did not stop`);
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
  return true;
}
