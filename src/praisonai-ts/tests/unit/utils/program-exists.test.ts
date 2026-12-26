import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { commandToStart, programExists } from '../../../src/utils/program-exists';

let dir: string;
const put = (name: string, mode = 0o755) => fs.writeFileSync(path.join(dir, name), '', { mode });
beforeEach(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'programs-')); });
afterEach(() => fs.rmSync(dir, { recursive: true, force: true }));

it('finds the program that this test runs in', async () => {
  expect(await programExists(process.execPath)).toBe(true);
  expect(await programExists(path.basename(process.execPath), { PATH: path.dirname(process.execPath) })).toBe(true);
  expect(await programExists('no-such-program-anywhere')).toBe(false);
});

it('on Windows it looks for .exe, in the variable Path, and without `which`', async () => {
  put('claude.exe');
  put('codex.cmd');
  const env = { Path: `C:\\nowhere;${dir}` };
  expect(await programExists('claude', env, 'win32')).toBe(true);
  expect(await programExists('claude.exe', env, 'win32')).toBe(true);
  expect(await programExists('codex', env, 'win32')).toBe(false); // Node would not start it
  expect(await programExists('claude', {}, 'win32')).toBe(false);
});

it('elsewhere a folder and a file that may not be run do not count', async () => {
  put('tool');
  put('notes', 0o644);
  fs.mkdirSync(path.join(dir, 'folder'));
  const env = { PATH: `/nowhere:${dir.replace(/^[A-Z]:/i, '')}` };
  expect(await programExists('tool', env, 'linux')).toBe(true);
  expect(await programExists('folder', env, 'linux')).toBe(false);
  // Windows itself does not have the permission to run a file.
  if (process.platform !== 'win32') expect(await programExists('notes', env, 'linux')).toBe(false);
  expect(await programExists('tool', { Path: dir }, 'linux')).toBe(false);
});

it('starts the words of a command as they are, and a batch file of Windows through its shell with its words in quotes', async () => {
  put('tool.exe');
  put('npm.cmd');
  const env = { Path: dir };
  const words = ['run', 'a b', 'x&y', 'say "hi"', '--dir=C:\\app', ''];
  expect(await commandToStart(['tool', ...words], env, 'win32')).toEqual({ command: 'tool', args: words, shell: false });
  expect(await commandToStart(['npm', ...words], env, 'win32'))
    .toEqual({ command: 'npm run "a b" "x&y" "say ""hi""" --dir=C:\\app ""', args: [], shell: true });
  expect(await commandToStart(['npm', ...words], env, 'linux')).toEqual({ command: 'npm', args: words, shell: false });
});
