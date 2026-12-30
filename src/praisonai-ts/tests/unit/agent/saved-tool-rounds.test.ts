import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/index';
import { MemoryDbAdapter } from '../../../src/db/memory-adapter';
import { SqliteDbAdapter } from '../../../src/db/sqlite-adapter';
import { SessionFileStore } from '../../../src/session/file-store';
import { removeFolder } from '../../helpers/remove-folder';

let server: ModelServer;
let folder: string;
beforeEach(async () => {
  folder = mkdtempSync(join(tmpdir(), 'chat-'));
  server = await startModelServer(({ messages }) => {
    const last = messages[messages.length - 1];
    return last.role === 'user' && last.content.startsWith('look')
      ? { tools: [{ name: 'look', args: { q: 'x' }, id: `c${messages.length}` }] }
      : { text: 'ok' };
  });
});
afterEach(async () => { await server.close(); removeFolder(folder); jest.restoreAllMocks(); });

const agent = (config: Record<string, unknown>) => new Agent({
  instructions: 'Help.', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, sessionId: 's', verbose: false, stream: false,
  tools: [function look(q: string) { return `found ${q}`; }], ...config,
} as any);
const lastRoles = () => server.requests[server.requests.length - 1].messages.slice(1).map((m) => m.role);

describe('a saved chat with tool calls', () => {
  it.each([
    ['SQLite', () => new SqliteDbAdapter(join(folder, 'chat.db'))],
    ['memory', () => new MemoryDbAdapter()],
  ])('comes back as it was (%s)', async (_, open) => {
    const db = open();
    const first = agent({ db });
    await first.chat('look 1');
    await first.chat('plain');
    await first.chat('look 2');
    const second = agent({ db });
    await second.chat('and now');
    expect(second.getHistory().slice(0, -2)).toEqual(first.getHistory());
    expect(lastRoles()).toEqual(['user', 'assistant', 'tool', 'assistant', 'user', 'assistant', 'user', 'assistant', 'tool', 'assistant', 'user']);
  });

  it('starts with whole tool rounds when only the latest messages are read', async () => {
    const db = new MemoryDbAdapter();
    await agent({ db }).chat('look 1');
    for (const [historyLimit, roles] of [[1, ['assistant']], [2, ['assistant']], [3, ['assistant', 'tool', 'assistant']]] as const) {
      const copy = { getMessages: (id: string, n: number) => db.getMessages(id, n), saveMessage: async () => undefined };
      await agent({ db: copy, historyLimit }).chat('go');
      expect(lastRoles()).toEqual([...roles, 'user']);
    }
  });

  it('starts with a question when the limit cuts a turn in two', async () => {
    const db = new MemoryDbAdapter();
    const first = agent({ db });
    await first.chat('look 1');
    await first.chat('look 2');
    const later = agent({ db, historyLimit: 7 });
    await later.chat('go');
    expect(lastRoles()).toEqual(['user', 'assistant', 'tool', 'assistant', 'user']);
    // A chat that was read in full may begin with a greeting.
    const greeted = new MemoryDbAdapter();
    await greeted.saveMessage({ id: 'g', sessionId: 's', role: 'assistant', content: 'Hello!', createdAt: 1 });
    await agent({ db: greeted }).chat('go');
    expect(lastRoles()).toEqual(['assistant', 'user']);
  });

  it.each([
    ['SQLite', () => new SqliteDbAdapter(join(folder, 'chat.db'))],
    ['memory', () => new MemoryDbAdapter()],
    ['files', () => new SessionFileStore(folder)],
  ])('is not read with historyLimit: 0, and still goes on (%s)', async (_, open) => {
    const db = open();
    await agent({ db }).chat('old');
    await agent({ db, historyLimit: 0 }).chat('new');
    expect(lastRoles()).toEqual(['user']);
    expect((await db.getMessages('s')).map((m) => m.content)).toEqual(['old', 'ok', 'new', 'ok']);
    for (const none of [0, -1, NaN]) expect(await db.getMessages('s', none)).toEqual([]);
  });

  it('comes back as text from a store that keeps text only', async () => {
    const rows: any[] = [];
    const db = {
      getMessages: async () => [...rows],
      saveMessage: async ({ id, sessionId, role, content, createdAt }: any) => void rows.push({ id, sessionId, role, content, createdAt }),
    };
    await agent({ db }).chat('look 1');
    await agent({ db }).chat('go');
    expect(lastRoles()).toEqual(['user', 'assistant', 'user']);
  });

  it('keeps every message when the context is bounded', async () => {
    const db = new MemoryDbAdapter();
    const a = agent({ db, context: { maxTokens: 600 } });
    for (let i = 0; i < 10; i++) await a.chat(`look ${i} ${'z'.repeat(400)}`);
    expect(await db.getMessages('s')).toHaveLength(40);
    const b = agent({ db, context: { maxTokens: 600 } });
    await b.chat('go');
    expect(lastRoles().length).toBeLessThan(20);
    expect(b.getHistory()).toHaveLength(42);
  });

  it('keeps the pairs together when turns overlap', async () => {
    const db = new MemoryDbAdapter();
    const a = agent({ db });
    await Promise.all(['look a', 'look b', 'c'].map((q) => a.chat(q)));
    await agent({ db }).chat('go');
    const roles = lastRoles().join(' ');
    expect(roles.match(/user assistant tool assistant/g)).toHaveLength(2);
  });
});
