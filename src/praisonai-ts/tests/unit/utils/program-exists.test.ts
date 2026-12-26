import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { programExists } from '../../../src/utils/program-exists';

let dir: string;
const put = (name: string, mode = 0o755) => fs.writeFileSync(path.join(dir, name), '', { mode });
beforeEach(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'programs-')); });
afterEach(() => fs.rmSync(dir, { recursive: true, force: true }));

it('finds the program that this test runs in', () => {
  expect(programExists(process.execPath)).toBe(true);
  expect(programExists(path.basename(process.execPath), { PATH: path.dirname(process.execPath) })).toBe(true);
  expect(programExists('no-such-program-anywhere')).toBe(false);
});

it('on Windows it looks for .exe, in the variable Path, and without `which`', () => {
  put('claude.exe');
  put('codex.cmd');
  const env = { Path: `C:\\nowhere;${dir}` };
  expect(programExists('claude', env, 'win32')).toBe(true);
  expect(programExists('claude.exe', env, 'win32')).toBe(true);
  expect(programExists('codex', env, 'win32')).toBe(false); // Node would not start it
  expect(programExists('claude', {}, 'win32')).toBe(false);
});

it('elsewhere a folder and a file that may not be run do not count', () => {
  put('tool');
  put('notes', 0o644);
  fs.mkdirSync(path.join(dir, 'folder'));
  const env = { PATH: `/nowhere:${dir.replace(/^[A-Z]:/i, '')}` };
  expect(programExists('tool', env, 'linux')).toBe(true);
  expect(programExists('folder', env, 'linux')).toBe(false);
  // Windows itself does not have the permission to run a file.
  if (process.platform !== 'win32') expect(programExists('notes', env, 'linux')).toBe(false);
  expect(programExists('tool', { Path: dir }, 'linux')).toBe(false);
});
