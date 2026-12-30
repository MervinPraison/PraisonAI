/**
 * `npm install praisonai` does not install better-sqlite3. The two stores that
 * needed it use the SQLite built into Node instead, and still write a real file.
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { SQLiteAdapter } from '../../../src/db/sqlite';
import { SQLiteLearnBackend } from '../../../src/memory/learn/stores';
import { removeFolder } from '../../helpers/remove-folder';

const notInstalled = () => {
  throw Object.assign(new Error("Cannot find module 'better-sqlite3'"), { code: 'MODULE_NOT_FOUND' });
};
jest.mock('better-sqlite3', () => notInstalled());

const [major, minor] = process.versions.node.split('.').map(Number);
const onNodeWithSqlite = major > 22 || (major === 22 && minor >= 13) ? it : it.skip;

describe('without better-sqlite3', () => {
  let dir: string;
  beforeEach(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'praison-sqlite-')); });
  afterEach(() => {
    jest.restoreAllMocks();
    removeFolder(dir);
  });

  onNodeWithSqlite('SQLiteAdapter saves to the file', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    const filename = path.join(dir, 'chat.db');
    const first = new SQLiteAdapter({ filename });
    await first.createSession('s1', { user: 'ann' });
    await first.addMessage({ id: 'm1', sessionId: 's1', role: 'user', content: 'hello', createdAt: 1 });
    await first.close();

    const second = new SQLiteAdapter({ filename });
    expect((await second.getSession('s1'))?.metadata).toEqual({ user: 'ann' });
    expect((await second.getMessages('s1')).map((m) => m.content)).toEqual(['hello']);
    expect(await second.getMessages('s1', 1)).toHaveLength(1);
    for (const none of [0, -1, NaN]) expect(await second.getMessages('s1', none)).toEqual([]);
    await second.close();
    await second.close(); // as harmless as with better-sqlite3
    expect(warn).not.toHaveBeenCalled();
  });

  onNodeWithSqlite('SQLiteAdapter still prints its SQL when verbose', async () => {
    const log = jest.spyOn(console, 'log').mockImplementation(() => {});
    const db = new SQLiteAdapter({ filename: path.join(dir, 'chat.db'), verbose: true });
    await db.createSession('s1');
    await db.close();
    expect(log.mock.calls.flat().join('\n')).toMatch(/INSERT OR REPLACE INTO sessions/);
  });

  it('SQLiteAdapter says that nothing is saved, and what to install, when no driver works', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    process.env.PRAISONAI_SQLITE_DRIVER = 'better-sqlite3';
    try {
      const db = new SQLiteAdapter({ filename: path.join(dir, 'chat.db') });
      await db.createSession('s1');
      expect(await db.getSession('s1')).toMatchObject({ id: 's1' });
      expect(String(warn.mock.calls[0])).toMatch(/nothing is saved to disk[\s\S]*npm install better-sqlite3/);
    } finally {
      delete process.env.PRAISONAI_SQLITE_DRIVER;
    }
  });

  onNodeWithSqlite('the learn store saves to the file', () => {
    const file = path.join(dir, 'learn.db');
    new SQLiteLearnBackend(file).save('persona', { likes: 'tea' });
    const again = new SQLiteLearnBackend(file);
    expect(again.load('persona')).toEqual({ likes: 'tea' });
    expect(again.listKeys('per')).toEqual(['persona']);
    expect([again.exists('persona'), again.exists('other')]).toEqual([true, false]);
    expect([again.delete('persona'), again.delete('persona')]).toEqual([true, false]);
  });

  it('the learn store says what to install when Node has no SQLite either', () => {
    const node = process as unknown as { getBuiltinModule?: (name: string) => unknown };
    const original = node.getBuiltinModule;
    node.getBuiltinModule = () => undefined;
    try {
      expect(() => new SQLiteLearnBackend(path.join(dir, 'learn.db'))).toThrow(/npm install better-sqlite3/);
    } finally {
      node.getBuiltinModule = original;
    }
  });
});
