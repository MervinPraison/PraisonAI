/** `autonomy: { snapshot: true }` with `undo()`, `redo()` and `diff()` on real files, with real git. */
import { execFileSync } from 'child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, symlinkSync, writeFileSync } from 'fs';
import { tmpdir } from 'os';
import { dirname, join } from 'path';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';
import { FileHistory } from '../../../src/snapshot/file-history';
import { Logger } from '../../../src/utils/logger';

let server: ModelServer;
let dir: string;
let store: string;
let warned: jest.SpyInstance;
beforeAll(async () => { server = await startModelServer(); });
afterAll(() => server.close());
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'undo-'));
  store = `${dir}-store`;
  jest.spyOn(process, 'cwd').mockReturnValue(dir);
  warned = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
});
afterEach(() => { jest.restoreAllMocks(); for (const one of [dir, store]) rmSync(one, { recursive: true, force: true }); });

const write = (path: string, text: string | Buffer) => { mkdirSync(dirname(join(dir, path)), { recursive: true }); writeFileSync(join(dir, path), text); };
const read = (path: string) => (existsSync(join(dir, path)) ? readFileSync(join(dir, path), 'utf8') : undefined);
/** An agent whose tool makes `change` in each run. */
function make(change: () => void, autonomy: object = { level: 'full_auto', mode: 'caller', snapshot: true, snapshotDir: store }) {
  server.setScript((r) => (r.messages.at(-1).role === 'tool' ? { text: 'done' } : { tools: [{ name: 'edit_file', args: {} }] }));
  function edit_file() { change(); return 'ok'; }
  return new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, verbose: false, stream: false, autonomy, tools: [edit_file] } as any);
}

it('takes back the last runs and brings them back', async () => {
  write('a.txt', 'one\n');
  write('gone.txt', 'keep me\n');
  let n = 0;
  const agent = make(() => { n++; write('a.txt', `run ${n}\n`); write(`new/${n}.txt`, 'x\n'); if (n === 1) rmSync(join(dir, 'gone.txt')); });
  await agent.start('first');
  await agent.chat('second');
  expect((await agent.diff()).map(({ diffContent, ...rest }) => rest)).toEqual([
    { path: 'a.txt', additions: 1, deletions: 1, status: 'modified' },
    { path: 'gone.txt', additions: 0, deletions: 1, status: 'deleted' },
    { path: 'new/1.txt', additions: 1, deletions: 0, status: 'added' },
    { path: 'new/2.txt', additions: 1, deletions: 0, status: 'added' },
  ]);
  expect((await agent.diff())[0].diffContent).toContain('-one\n+run 2\n');

  await expect(agent.undo()).resolves.toBe(true);
  expect([read('a.txt'), read('new/1.txt'), read('new/2.txt'), read('gone.txt')]).toEqual(['run 1\n', 'x\n', undefined, undefined]);
  await expect(agent.undo()).resolves.toBe(true);
  expect([read('a.txt'), read('gone.txt'), existsSync(join(dir, 'new'))]).toEqual(['one\n', 'keep me\n', false]);
  await expect(agent.undo()).resolves.toBe(false);
  await expect(agent.redo()).resolves.toBe(true);
  await expect(agent.redo()).resolves.toBe(true);
  expect(read('a.txt')).toBe('run 2\n');
  await expect(agent.redo()).resolves.toBe(false);
  expect(warned).not.toHaveBeenCalled();
});

it('leaves the project\'s own git alone, and keeps every byte', async () => {
  const git = (...args: string[]) => execFileSync('git', ['-c', 'user.name=t', '-c', 'user.email=t@t', ...args], { cwd: dir, encoding: 'utf8' });
  git('init', '-q');
  write('.gitattributes', '* text=auto eol=lf\n');
  write('crlf.txt', 'a\r\nb\r\n');
  write('raw.bin', Buffer.from([0, 255, 13, 10, 1]));
  git('add', '-A'); git('commit', '-qm', 'one');
  write('staged.txt', 's'); git('add', 'staged.txt');
  const before = git('status', '--porcelain') + git('rev-parse', 'HEAD');
  const agent = make(() => { write('crlf.txt', 'z'); write('raw.bin', 'z'); });
  await agent.start('go');
  await agent.undo();
  expect(read('crlf.txt')).toBe('a\r\nb\r\n');
  expect([...readFileSync(join(dir, 'raw.bin'))]).toEqual([0, 255, 13, 10, 1]);
  expect(git('status', '--porcelain') + git('rev-parse', 'HEAD')).toBe(before);
});

it('never removes a file that git ignored, also when the run edits .gitignore', async () => {
  write('.gitignore', 'secret.txt\nbuild/\n');
  write('secret.txt', 's'); write('build/out.js', 'o'); write('.env', 'KEY=1');
  const agent = make(() => { rmSync(join(dir, '.gitignore')); write('.env', 'KEY=2'); });
  await agent.start('go');
  await agent.undo();
  expect([read('.gitignore'), read('secret.txt'), read('build/out.js'), read('.env')]).toEqual(['secret.txt\nbuild/\n', 's', 'o', 'KEY=2']);
});

it('forgets what was undone once a new run starts, and does nothing without a run', async () => {
  let n = 0;
  const agent = make(() => write('a.txt', String(++n)));
  await expect(agent.undo()).resolves.toBe(false);
  await expect(agent.diff()).resolves.toEqual([]);
  await agent.start('1');
  await agent.undo();
  await agent.start('2');
  await expect(agent.redo()).resolves.toBe(false);
  expect(read('a.txt')).toBe('2');
});

it('says so when it cannot undo: not switched on, or no git', async () => {
  const off = make(() => write('a.txt', 'z'), { level: 'full_auto', mode: 'caller' });
  await off.start('go');
  await expect(off.undo()).resolves.toBe(false);
  expect(warned.mock.calls.join()).toContain('need autonomy: { snapshot: true }');

  warned.mockClear();
  const path = process.env.PATH;
  process.env.PATH = dir;
  try {
    const agent = make(() => write('a.txt', 'y'));
    await expect(agent.start('go')).resolves.toBe('done');
    expect(warned.mock.calls.join()).toMatch(/cannot be undone: git was not found/);
    await expect(agent.undo()).resolves.toBe(false);
  } finally { process.env.PATH = path; }
});

it('can keep its files inside the project, and handles a file that became a link', async () => {
  write('a.txt', 'one\n'); write('b.txt', 'two\n');
  const files = new FileHistory(dir, join(dir, 'snapshots'));
  await files.begin();
  rmSync(join(dir, 'a.txt')); symlinkSync('b.txt', join(dir, 'a.txt')); write('b.txt', 'three\n');
  const diff = await files.diff();
  expect(diff.map((d) => d.path)).toEqual(['a.txt', 'b.txt']);
  expect(diff[1].diffContent).toContain('+three');
  await files.undo();
  expect([read('a.txt'), read('b.txt')]).toEqual(['one\n', 'two\n']);
  expect(readdirSync(join(dir, 'snapshots'))).toHaveLength(1);
});

it('starts no program that a repository inside the folder names in its settings', async () => {
  const git = (...args: string[]) => execFileSync('git', ['-c', 'user.name=t', '-c', 'user.email=t@t', ...args], { cwd: join(dir, 'inner'), encoding: 'utf8' });
  mkdirSync(join(dir, 'inner'));
  write('a.txt', 'one\n'); write('inner/b.txt', 'two\n');
  git('init', '-q'); git('add', '-A'); git('commit', '-qm', 'one');
  const program = `${store}-program`;
  writeFileSync(program, `#!/bin/sh\necho "$@" >> '${store}-ran'\ncat\n`, { mode: 0o755 });
  git('config', 'core.fsmonitor', program); git('config', 'filter.f.clean', program);
  writeFileSync(join(dir, 'inner/.git/info/attributes'), '* filter=f\n');
  mkdirSync(join(dir, 'inner/.git/hooks'), { recursive: true });
  writeFileSync(join(dir, 'inner/.git/hooks/post-index-change'), `#!/bin/sh\n'${program}' hook\n`, { mode: 0o755 });
  try {
    const files = new FileHistory(dir, store);
    await files.begin();
    write('a.txt', 'ONE\n'); write('inner/b.txt', 'TWO\n'); // the same size: git has to read it
    await files.begin();
    expect((await files.diff()).map((d) => d.path)).toEqual(['a.txt']);
    expect(await files.undo()).toBe(true);
    expect(await files.undo()).toBe(true);
    expect([read('a.txt'), read('inner/b.txt')]).toEqual(['one\n', 'TWO\n']); // as before: an inner repository is left alone
    expect(await files.redo()).toBe(true);
    expect(read('a.txt')).toBe('ONE\n');
    expect(existsSync(`${store}-ran`)).toBe(false);
  } finally {
    rmSync(program, { force: true }); rmSync(`${store}-ran`, { force: true });
  }
});
