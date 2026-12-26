/** The npm scripts that a contributor is told to use start something. */
import { execFileSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import { Logger, LogLevel } from '../../../src/utils/logger';

jest.mock('boxen', () => ({ __esModule: true, default: () => { throw new Error('no box'); } }));

const ROOT = path.join(__dirname, '../../..');
const { scripts, version } = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
const run = (file: string, ...args: string[]) =>
  execFileSync(process.execPath, [path.join(ROOT, 'node_modules', file), ...args], { cwd: ROOT, encoding: 'utf8' });

it.each(['start', 'dev', 'example:arxiv'])('`npm run %s` names a file with code in it', (name) => {
  const file = scripts[name].split(' ').pop();
  expect(fs.readFileSync(path.join(ROOT, file), 'utf8')).toMatch(/\bimport\b/);
});

it('`npm start` runs the command line tool', () => {
  const [command, ...args] = scripts.start.split(' ');
  expect(command).toBe('ts-node');
  expect(run('ts-node/dist/bin.js', ...args, 'version')).toContain(`praisonai-ts v${version}`);
}, 60_000);

it('`npm run lint` looks for promises that nobody waits for', () => {
  const { rules } = JSON.parse(run('eslint/bin/eslint.js', '--print-config', 'src/core.ts'));
  for (const rule of ['no-floating-promises', 'no-misused-promises', 'await-thenable']) {
    expect(rules[`@typescript-eslint/${rule}`][0]).toBe(2);
  }
}, 60_000);

it('the log calls that `npm run lint` lets nobody wait for never reject', async () => {
  const { rules } = JSON.parse(run('eslint/bin/eslint.js', '--print-config', 'src/core.ts'));
  const [safe] = rules['@typescript-eslint/no-floating-promises'][1].allowForKnownSafeCalls;
  for (const stream of ['log', 'warn', 'error'] as const) jest.spyOn(console, stream).mockImplementation(() => undefined);
  Logger.setPretty(true);
  Logger.setLevel('debug');
  try {
    for (const name of safe.name) {
      const call = (Logger as any)[name](...(name === 'log' ? [LogLevel.ERROR] : []), 'a line', { a: 1 });
      await expect(call.then(() => name, () => `${name} rejects`)).resolves.toBe(name);
    }
  } finally {
    Logger.setPretty(false);
    Logger.setLevel('info');
    jest.restoreAllMocks();
  }
}, 60_000);
