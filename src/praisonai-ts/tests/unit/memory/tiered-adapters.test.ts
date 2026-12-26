import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { SqliteMemoryAdapter } from '../../../src/memory/sqlite-memory';
import { MongodbMemoryAdapter } from '../../../src/memory/mongodb-memory';
import { openWithAnyDriver } from '../../../src/db/sqlite-adapter';

describe('SqliteMemoryAdapter', () => {
  let dir: string;
  beforeEach(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-tiers-')); });
  afterEach(() => fs.rmSync(dir, { recursive: true, force: true }));

  it('keeps short and long term apart, with ids, scores, users and deletion', async () => {
    const memory = new SqliteMemoryAdapter({ short_db: path.join(dir, 'new', 's.db'), long_db: path.join(dir, 'l.db') });
    const short = await memory.storeShortTerm('The meeting is at noon', { user_id: 'ana' });
    const long = await memory.storeLongTerm('Ana is allergic to peanuts', { user_id: 'ana' });
    await memory.storeLongTerm('Bob has no allergies', { user_id: 'bob' });
    expect([short, long]).toEqual(['1', '1']);
    expect(await memory.searchShortTerm('allergies')).toEqual([]);
    expect(await memory.searchLongTerm('What allergies does she have?', 5, { userId: 'ana' })).toMatchObject([
      { id: '1', text: 'Ana is allergic to peanuts', metadata: { user_id: 'ana' }, type: 'long', score: expect.any(Number) },
    ]);
    expect(await memory.getAllMemories()).toHaveLength(3);
    expect(await memory.deleteMemory('1', 'short')).toBe(true);
    expect(await memory.deleteMemory('1', 'short')).toBe(false);
    await memory.resetLongTerm();
    expect(await memory.getAllMemories()).toEqual([]);
    await memory.close();
    await memory.close();
    expect(await memory.storeShortTerm('open again')).toBe('2');
    await memory.close();
  });

  it('reads a file that Python wrote, and sees what another program adds', async () => {
    const file = path.join(dir, 'python.db');
    const { connection } = await openWithAnyDriver(file);
    connection.exec('CREATE TABLE long_term_memory (id INTEGER PRIMARY KEY AUTOINCREMENT, content TEXT NOT NULL, metadata TEXT, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)');
    const insert = connection.prepare('INSERT INTO long_term_memory (content, metadata) VALUES (?, ?)');
    insert.run('User: the office is in Oslo\nAssistant: Noted', '{"user_id": "ana", "score": NaN}');
    insert.run('No metadata', null);
    const memory = new SqliteMemoryAdapter({ dbPath: file });
    expect((await memory.searchLongTerm('Where is the office?')).map(({ metadata }) => metadata)).toEqual([{}]);
    insert.run('The office moves to Bergen', '{}');
    expect(await memory.searchLongTerm('Where is the office?')).toHaveLength(2);
    connection.close();
    await memory.close();
  });
});

describe('MongodbMemoryAdapter', () => {
  /** The calls the adapter makes, over arrays. It was also run against MongoDB 7. */
  function client() {
    const data: Record<string, any[]> = {};
    const collection = (name: string) => {
      const docs = (data[name] ??= []);
      const cursor = (list: any[]) => ({
        sort: () => cursor([...list].reverse()), limit: (n: number) => cursor(list.slice(0, n)), toArray: async () => list,
      });
      const fits = (doc: any, filter: any) => (!filter['metadata.user_id'] || doc.metadata.user_id === filter['metadata.user_id'])
        && (!filter.$text || filter.$text.$search.toLowerCase().split(/\W+/).some((word: string) => word.length > 3 && doc.content.toLowerCase().split(/\W+/).includes(word)));
      return {
        createIndex: jest.fn(async () => 'ok'),
        insertOne: async (doc: any) => { docs.push(doc); },
        find: (filter: any) => cursor(docs.filter((doc) => fits(doc, filter)).map((doc) => (filter.$text ? { ...doc, score: 1 } : doc))),
        deleteOne: async ({ _id }: any) => { const at = docs.findIndex((doc) => doc._id === _id); if (at >= 0) docs.splice(at, 1); return { deletedCount: at >= 0 ? 1 : 0 }; },
        deleteMany: async () => { docs.length = 0; },
      };
    };
    return { data, db: jest.fn(() => ({ collection })), close: jest.fn() };
  }

  it('writes Python\'s documents, finds by words and other forms of a word, and keeps users apart', async () => {
    const own = client();
    const memory = new MongodbMemoryAdapter({ client: own, config: { connection_string: 'mongodb://me:secret@localhost/admin' } });
    const id = await memory.storeLongTerm('Ana is allergic to peanuts', { user_id: 'ana' });
    expect(own.db).toHaveBeenCalledWith('praisonai');
    expect(own.data.long_term_memory).toEqual([{ _id: id, content: 'Ana is allergic to peanuts', metadata: { user_id: 'ana' }, created_at: expect.any(Date), memory_type: 'long_term' }]);
    expect(await memory.searchLongTerm('peanuts')).toMatchObject([{ id, score: 1, type: 'long' }]);
    // MongoDB itself finds only the question that was saved before
    await memory.storeLongTerm('What allergies are there?', { user_id: 'cy' });
    expect((await memory.searchLongTerm('What allergies are there?')).map((hit) => hit.id)).toContain(id);
    expect(await memory.searchLongTerm('peanuts', 5, { userId: 'bob' })).toEqual([]);
    expect(await memory.searchShortTerm('peanuts')).toEqual([]);
    expect(await memory.deleteMemory(id, 'short')).toBe(false);
    expect(await memory.deleteMemory(id)).toBe(true);
    await memory.close();
    expect(own.close).not.toHaveBeenCalled(); // the app's own client
    expect(JSON.stringify(memory)).not.toContain('secret');
  });
});
