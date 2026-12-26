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

it('on Windows it takes PATH before Path when an environment has both, as spawn does', async () => {
  put('claude.exe');
  expect(await programExists('claude', { Path: '/nowhere', PATH: dir }, 'win32')).toBe(true);
  expect(await programExists('claude', { Path: dir, PATH: '/nowhere' }, 'win32')).toBe(false);
});

// Windows cannot run this one: it has no permission to run a file, and the `:` of `C:` would divide the PATH.
const itOnUnix = process.platform === 'win32' ? it.skip : it;
itOnUnix('elsewhere a folder and a file that may not be run do not count', async () => {
  put('tool');
  put('notes', 0o644);
  fs.mkdirSync(path.join(dir, 'folder'));
  const env = { PATH: `/nowhere:${dir}` };
  expect(await programExists('tool', env, 'linux')).toBe(true);
  expect(await programExists('folder', env, 'linux')).toBe(false);
  expect(await programExists('notes', env, 'linux')).toBe(false);
  expect(await programExists('tool', { Path: dir }, 'linux')).toBe(false);
});

itOnUnix('elsewhere an empty entry of PATH is the current folder', async () => {
  put('tool');
  const before = process.cwd();
  process.chdir(dir);
  try {
    expect(await programExists('tool', { PATH: '/nowhere:' }, 'linux')).toBe(true);
    expect(await programExists('tool', { PATH: '/nowhere' }, 'linux')).toBe(false);
    expect(await programExists('tool', {}, 'linux')).toBe(false);
  } finally {
    process.chdir(before);
  }
});

it('starts the words of a command as they are, and a batch file of Windows through its shell with its words in quotes', async () => {
  put('tool.exe');
  put('npm.cmd');
  const env = { Path: dir };
  const words = ['run', 'a b', 'x&y', 'say "hi"', '--dir=C:\\app', ''];
  expect(await commandToStart(['tool', ...words], env, 'win32')).toEqual({ command: 'tool', args: words, shell: false });
  expect(await commandToStart(['npm', ...words], env, 'win32'))
    .toEqual({ command: 'npm run "a b" "x&y" "say ""hi""" "--dir=C:\\app" ""', args: [], shell: true });
  expect(await commandToStart(['npm', ...words], env, 'linux')).toEqual({ command: 'npm', args: words, shell: false });
});

it.each([
  ['a backslash at the end stays one', ['npm', 'C:\\my dir\\'], String.raw`npm "C:\my dir\\"`],
  ['so does one before a quote', ['npm', 'a\\"b'], String.raw`npm "a\\""b"`],
  ['a batch file gets = and , in quotes, as it splits there', ['npm', 'a=b', 'c,d'], 'npm "a=b" "c,d"'],
  ['a program in a folder is found, and an address is left alone', ['./bin/my tool', 'https://a.example/b'], String.raw`".\bin\my tool" https://a.example/b`],
])('through the shell of Windows %s', async (_name, words, command) => {
  expect(await commandToStart(words, {}, 'win32')).toEqual({ command, args: [], shell: true });
});

it('does not cut a command of Windows at a line break', async () => {
  put('tool.exe');
  for (const word of ['one\ntwo', 'one\r']) {
    await expect(commandToStart(['npm', word], {}, 'win32')).rejects.toThrow('"npm" is started through the shell of Windows, which cannot pass on a word with a line break');
    expect((await commandToStart(['tool', word], { Path: dir }, 'win32')).args).toEqual([word]);
  }
});
