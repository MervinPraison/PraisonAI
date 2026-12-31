/** A session that has expired is also gone from the file, whichever call found out. */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { FileSessionStore, MemorySessionStore, createStoredSession, type ISessionStore, type StoredSession } from '../../../src/session/store';

let dir: string;
beforeEach(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'sessions-')); });
afterEach(() => fs.rmSync(dir, { recursive: true, force: true }));

const session = (id: string, expiresAt?: number): StoredSession => ({ ...createStoredSession({ id }), id, expiresAt });
const lookups: [string, (store: ISessionStore) => Promise<unknown>, unknown][] = [
  ['get', (store) => store.get('old'), null],
  ['list', async (store) => (await store.list()).map(({ id }) => id), ['new']],
];

it.each(lookups)('%s()', async (_name, look, answer) => {
  const file = path.join(dir, 'sessions.json');
  const inFile = () => JSON.parse(fs.readFileSync(file, 'utf8')).map((one: StoredSession) => one.id);
  const store = new FileSessionStore(file);
  await store.set(session('old', 1));
  await store.set(session('new'));
  await store.save();
  expect(inFile()).toEqual(['old', 'new']);
  expect(await look(store)).toEqual(answer);
  await store.close();
  expect(inFile()).toEqual(['new']);
});

it('close() writes after a change only', async () => {
  const file = path.join(dir, 'sessions.json');
  const store = new FileSessionStore(file, { defaultTTL: 60_000 });
  await store.set(session('one'));
  expect((await store.get('one'))!.expiresAt).toBeGreaterThan(Date.now());
  await store.close();
  fs.rmSync(file);
  expect(await store.delete('nosuch')).toBe(false);
  await store.get('one');
  await store.list();
  await store.close();
  expect(fs.existsSync(file)).toBe(false);
  expect(await store.delete('one')).toBe(true);
  await store.close();
  expect(fs.readFileSync(file, 'utf8')).toBe('[]');
  fs.rmSync(file);
  await store.clear();
  await store.close();
  expect(fs.existsSync(file)).toBe(true);
});

it.each(lookups)('%s() in memory', async (_name, look, answer) => {
  const store = new MemorySessionStore();
  await store.set(session('old', 1));
  await store.set(session('new'));
  expect(await look(store)).toEqual(answer);
});
