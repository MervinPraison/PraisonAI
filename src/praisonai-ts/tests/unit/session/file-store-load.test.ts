/** What is in the file counts, whether or not `load()` was called. */
import { promises as fs } from 'fs';
import * as os from 'os';
import * as path from 'path';
import { createSessionStore, FileSessionStore, type StoredSession } from '../../../src/session/store';
import { Logger } from '../../../src/utils/logger';

let dir: string;
let file: string;
let warned: jest.SpyInstance;
beforeEach(async () => {
  dir = await fs.mkdtemp(path.join(os.tmpdir(), 'sessions-'));
  file = path.join(dir, 'sessions.json');
  warned = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
});
afterEach(async () => {
  jest.restoreAllMocks();
  await fs.rm(dir, { recursive: true, force: true });
});

const session = (id: string, turn = 1): StoredSession => ({ id, data: { turn }, metadata: {}, createdAt: 1, updatedAt: 1 });
const inFile = async () => Object.fromEntries(
  (JSON.parse(await fs.readFile(file, 'utf8')) as StoredSession[]).map(({ id, data }) => [id, data.turn]));
async function saved(...sessions: StoredSession[]): Promise<void> {
  const store = new FileSessionStore(file);
  for (const one of sessions) await store.set(one);
  await store.close();
}

it('a new store finds the sessions of an earlier one, and adds to them', async () => {
  await saved(session('one'));
  const store = createSessionStore({ type: 'file', filePath: file }) as FileSessionStore;
  expect((await store.list()).map(({ id }) => id)).toEqual(['one']);
  expect((await store.get('one'))?.data).toEqual({ turn: 1 });
  await store.set(session('two'));
  await store.close();
  expect(await inFile()).toEqual({ one: 1, two: 1 });
});

it('keeps earlier sessions when the first call is set(), delete() or clear()', async () => {
  await saved(session('one'), session('two'));
  await saved(session('three'), session('one', 2));
  expect(await inFile()).toEqual({ one: 2, two: 1, three: 1 });

  const deleting = new FileSessionStore(file);
  expect(await deleting.delete('two')).toBe(true);
  await deleting.close();
  expect(await inFile()).toEqual({ one: 2, three: 1 });

  const clearing = new FileSessionStore(file);
  await clearing.list();
  await saved(session('later'));
  await clearing.clear();
  await clearing.set(session('one', 2));
  expect((await clearing.list()).map(({ id }) => id)).toEqual(['one']);
  jest.spyOn(fs, 'rename').mockRejectedValueOnce(new Error('disk full'));
  await expect(clearing.save()).rejects.toThrow('disk full');
  await clearing.close();
  expect(await inFile()).toEqual({ one: 2 });
});

it('two stores on one file keep each other\'s changes, also when they save at once', async () => {
  await saved(session('one'), session('two'), session('three'));
  const a = new FileSessionStore(file);
  const b = new FileSessionStore(file);
  await Promise.all([a.list(), b.list()]);
  await a.set(session('one', 2));
  await a.set(session('of-a'));
  await b.delete('two');
  (await b.get('three'))!.data.turn = 3; // changed in place: save() writes that too
  await b.set(session('of-b'));
  await Promise.all([a.save(), b.save()]);
  const all = { one: 2, three: 3, 'of-a': 1, 'of-b': 1 };
  expect(await inFile()).toEqual(all);
  await a.save();
  await b.save();
  expect(await inFile()).toEqual(all);
  expect((await a.list()).map(({ id }) => id).sort()).toEqual(Object.keys(all).sort());
  expect(await fs.readdir(dir)).toEqual(['sessions.json']);
});

it('load() reads the file again and drops what was not saved', async () => {
  await saved(session('one'));
  const store = new FileSessionStore(file);
  await store.set(session('unsaved'));
  await store.load();
  expect((await store.list()).map(({ id }) => id)).toEqual(['one']);
  await saved(session('two'));
  expect(await store.get('two')).toBeNull();
  await store.load();
  expect(await store.get('two')).not.toBeNull();
});

it.each(['[{"id":"one","data"', '{"sessions":[]}', '[null]'])('keeps a damaged file aside: %s', async (text) => {
  await fs.writeFile(file, text);
  const store = new FileSessionStore(file);
  await store.load();
  expect(await store.list()).toEqual([]);
  expect(await fs.readFile(file, 'utf8')).toBe(text); // reading alone changes nothing
  await store.set(session('new'));
  await store.close();
  expect(await inFile()).toEqual({ new: 1 });
  const kept = (await fs.readdir(dir)).filter((name) => name !== 'sessions.json');
  expect(kept).toEqual([expect.stringMatching(/^sessions\.json\.corrupt-\d+$/)]);
  expect(await fs.readFile(path.join(dir, kept[0]), 'utf8')).toBe(text);
  expect(warned.mock.calls.join()).toContain(kept[0]);
});

it('does not write over a file that cannot be read at the moment', async () => {
  await saved(session('one'));
  const store = new FileSessionStore(file);
  const failure = Object.assign(new Error('too many open files'), { code: 'EMFILE' });
  await store.set(session('two'));
  const read = jest.spyOn(fs, 'readFile').mockRejectedValue(failure);
  await expect(store.list()).rejects.toBe(failure);
  await expect(store.load()).rejects.toBe(failure);
  await expect(store.save()).rejects.toBe(failure);
  read.mockRestore();
  expect(await inFile()).toEqual({ one: 1 });
  await store.close();
  expect(await inFile()).toEqual({ one: 1, two: 1 });
});
