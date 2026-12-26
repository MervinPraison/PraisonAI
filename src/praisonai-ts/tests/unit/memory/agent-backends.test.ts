/**
 * The `memory` option of an agent, a team and a task over real files, a real
 * SQLite database and a Chroma server.
 */
import { randomUUID } from 'crypto';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { Agent } from '../../../src/agent/simple';
import { AgentTeam } from '../../../src/agent/team';
import { forkAgent, sharesMemory } from '../../../src/agent/fork';
import { createDbAdapter } from '../../../src/db';
import { FileMemory } from '../../../src/memory/file-memory';
import { ChromaMemory, InMemoryAdapter } from '../../../src/memory/adapters';
import { SqliteMemoryAdapter } from '../../../src/memory/sqlite-memory';
import { MemorySource } from '../../../src/memory/source';
import { Logger } from '../../../src/utils/logger';
import { mockModel } from '../../../src/testing';
import { startChromaServer } from '../../helpers/chroma-server';
import { removeFolder } from '../../helpers/remove-folder';

const FACT = 'I am allergic to peanuts';
const QUESTION = 'Which foods should I avoid because of my allergies?';

describe('Agent memory backends', () => {
  let dir: string;
  let cwd: string;
  let warn: jest.SpyInstance;
  let always: jest.SpyInstance;
  const { REDIS_URL, DATABASE_URL } = process.env;
  beforeEach(() => {
    cwd = process.cwd();
    dir = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-memory-')));
    process.chdir(dir);
    warn = jest.spyOn(Logger, 'warn').mockResolvedValue(undefined as never);
    always = jest.spyOn(Logger, 'warnAlways').mockImplementation((text) => Logger.warn(text));
  });
  afterEach(() => {
    for (const [name, value] of Object.entries({ REDIS_URL, DATABASE_URL })) if (value === undefined) delete process.env[name]; else process.env[name] = value;
    process.chdir(cwd);
    removeFolder(dir);
    warn.mockRestore();
    always.mockRestore();
  });

  const agent = (memory: any, llm = mockModel(['ok', 'ok', 'ok']), more: object = {}) =>
    ({ llm, agent: new Agent({ name: 'M', instructions: 'Help.', llm, memory, stream: false, ...more }) });
  /** What a new agent with this memory is told when it is asked. */
  async function told(memory: any, question = QUESTION): Promise<string> {
    const { agent: asked, llm } = agent(memory);
    await asked.chat(question);
    return String((llm.requests[0] as any).messages[0].content);
  }

  it.each([
    ['a file in a folder that is not there yet', () => './data/me/memory.jsonl'],
    ['the file backend', () => ({ backend: 'file', userId: 'ana' })],
    ['the sqlite backend', () => ({ backend: 'sqlite', userId: 'ana' })],
    ['a sqlite address', () => 'sqlite:./data/memory.db'],
    ['one sqlite file, as in Python', () => ({ provider: 'sqlite', config: { db_path: './data/py.db' } })],
  ])('recalls in a new agent from %s', async (_name, memory) => {
    await agent(memory()).agent.chat(FACT);
    expect(await told(memory())).toContain(FACT);
  });

  it('loads a file that an earlier version wrote, and keeps every line of it', async () => {
    const old = [
      { id: 'fmem_1700000000000_a', content: FACT, role: 'user', timestamp: 1700000000000, metadata: { agent: 'M' } },
      { id: 'fmem_1700000000001_b', content: 'I moved to Oslo', role: 'user', timestamp: 1700000000001, embedding: [0.1, 0.2] },
      { id: 'fmem_1700000000002_c', content: 'gone', role: 'user', timestamp: 1700000000002 },
      { id: 'fmem_1700000000002_c', deleted: true },
    ].map((entry) => JSON.stringify(entry)).join('\n');
    fs.writeFileSync('old.jsonl', old); // the last line was cut short of its newline
    expect(await told('./old.jsonl')).toContain(FACT);
    expect(await told({ backend: 'file', config: { filePath: './old.jsonl' } }, 'Where did I move to?')).toContain('I moved to Oslo');
    expect(fs.readFileSync('old.jsonl', 'utf8').startsWith(`${old}\n`)).toBe(true);
  });

  it('keeps users apart, in one file as well', async () => {
    const memory = (userId: string) => ({ backend: 'sqlite', userId, config: { dbPath: './all.db' } });
    await agent(memory('ana')).agent.chat(FACT);
    expect(await told(memory('ana'))).toContain(FACT);
    expect(await told(memory('bob'))).not.toContain(FACT);
    const file = (userId: string) => ({ backend: 'file', userId, config: { filePath: './all.jsonl' } });
    await agent(file('ana')).agent.chat(FACT);
    expect(await told(file('ana'))).toContain(FACT);
    expect(await told(file('bob'))).not.toContain(FACT);
  });

  it('a name alone gets a database of its own and says so', async () => {
    await agent('sqlite').agent.chat(FACT);
    expect(warn.mock.calls.flat().join()).toMatch(/has no userId/);
    expect(await told('sqlite')).not.toContain(FACT);
    expect(fs.readdirSync('.praisonai').every((name) => /^(short|long)_term_agent-[0-9a-f]{12}\.db$/.test(name))).toBe(true);
  });

  it('refuses a user id that names another folder', async () => {
    const { agent: asked } = agent({ backend: 'sqlite', userId: '../ana' });
    await expect(asked.chat(FACT)).resolves.toBe('ok');
    expect(warn.mock.calls.flat().join()).toMatch(/must not contain path separators/);
  });

  it('uses a file that is a database as one, and leaves what is in it alone', async () => {
    const chat = () => createDbAdapter({ type: 'sqlite', path: './app.db' });
    const talk = async (text: string) => {
      const db = chat();
      const { agent: asked } = agent('./app.db', undefined, { db, sessionId: 's' });
      await asked.chat(text);
      await db.disconnect();
    };
    await talk(FACT);
    for (let i = 0; i < 6; i++) await talk(`Number ${i} ${'z'.repeat(900)}`);
    expect(await told('sqlite:./app.db')).toContain(FACT);
    const db = chat();
    expect(await db.getMessages('s')).toHaveLength(14);
    await db.disconnect();
  });

  it('writes both tiers, readable by the adapter', async () => {
    await agent('sqlite:tiers.db').agent.chat(FACT);
    const adapter = new SqliteMemoryAdapter({ dbPath: 'tiers.db' });
    expect((await adapter.searchShortTerm(QUESTION)).map(({ text }) => text)).toEqual([FACT]);
    expect((await adapter.searchLongTerm(QUESTION)).map(({ text }) => text)).toEqual([FACT]);
    await adapter.close();
  });

  it('takes a tiered adapter as it is', async () => {
    const tiers = new InMemoryAdapter();
    tiers.storeLongTerm('The user is allergic to peanuts');
    expect(await told(tiers)).toContain('allergic to peanuts');

    const server = await startChromaServer();
    try {
      const chroma = () => new ChromaMemory({ port: server.port, embedder: (text) => [/allerg/.test(text) ? 1 : 0, 0.1] });
      await agent(chroma()).agent.chat(FACT);
      expect(await told(chroma())).toContain(`(user) ${FACT}`);
      expect((await chroma().getAllMemories())).toHaveLength(4); // two turns: each message once
      expect(await told({ backend: 'chroma', userId: 'ana@x.org', config: { port: server.port, embedder: () => [1] } })).not.toContain(FACT);
      expect([...server.collections.keys()]).toContain('memory_ana_x.org');
    } finally {
      await server.close();
    }
  });

  it('says which settings a backend does not use', async () => {
    await agent({ backend: 'sqlite', userId: 'ana', maxEntries: 5, embeddingProvider: { embed: async () => [1] } }).agent.chat(FACT);
    expect(warn.mock.calls.flat().join()).toMatch(/maxEntries is not used.*embeddingProvider is not used/);
  });

  it.each([
    ['sqllite', /no memory backend of that name\. Available: file, redis, postgres, chroma, in_memory, mongodb, sqlite\. /],
    ['mem0', /no JavaScript adapter/],
    ['redis', /Set REDIS_URL to/],
    ['postgres', /Set DATABASE_URL to/], // which is there, for another database
  ])('remembers within the program where there is no backend for %s, and says why once', async (name, why) => {
    delete process.env.REDIS_URL;
    process.env.DATABASE_URL = 'mysql://localhost/app';
    const { agent: asked, llm } = agent(name);
    await asked.chat(FACT);
    asked.setHistory([]);
    await asked.chat(QUESTION);
    expect(String((llm.requests[1] as any).messages[0].content)).toContain(FACT);
    expect(warn.mock.calls.flat().filter((text) => /lasts only until the program ends/.test(String(text)))).toEqual([expect.stringMatching(why)]);
  });

  it("'memory' is a memory in the program, as in 1.12.0", async () => {
    const { agent: asked } = agent('memory');
    await asked.chat(FACT);
    expect((asked.getMemory() as any).getAll()).toHaveLength(2);
    expect(warn).not.toHaveBeenCalled();
  });

  it('recalls from Redis at REDIS_URL, each user their own', async () => {
    const texts = new Map<string, string>();
    const lists = new Map<string, Array<[number, string]>>();
    const commands: Record<string, (...args: string[]) => unknown> = {
      SET: (key, text) => { texts.set(key, text); },
      ZADD: (key, score, id) => { lists.set(key, [...lists.get(key) ?? [], [Number(score), id] as [number, string]].sort((a, b) => a[0] - b[0])); },
      ZRANGE: (key, from) => (lists.get(key) ?? []).slice(Number(from)).map(([, id]) => id),
      MGET: (...keys) => keys.map((key) => texts.get(key) ?? null),
    };
    const urls: string[] = [];
    jest.doMock('redis', () => ({
      createClient: ({ url }: any) => {
        urls.push(url);
        return { isOpen: true, on() {}, ref() {}, unref() {}, connect: async () => undefined, sendCommand: async ([name, ...args]: string[]) => commands[name](...args) };
      },
    }), { virtual: true });
    process.env.REDIS_URL = 'redis://localhost:1/0';
    try {
      const memory = (userId: string) => ({ backend: 'redis', userId });
      await agent(memory('ana')).agent.chat(FACT);
      expect(await told(memory('ana'))).toContain(FACT);
      expect(await told(memory('bob'))).not.toContain(FACT);
      await agent('redis://other:1').agent.chat(FACT);
      // One connection for each address, however many agents use it.
      expect(urls).toEqual(['redis://localhost:1/0', 'redis://other:1']);
    } finally {
      jest.dontMock('redis');
    }
  });

  // With the packages `redis` and `pg` installed.
  for (const [backend, url] of [['redis', process.env.PRAISONAI_TEST_REDIS_URL], ['postgres', process.env.PRAISONAI_TEST_POSTGRES_URL]]) {
    (url ? it : it.skip)(`recalls from a real ${backend} server`, async () => {
      process.env.REDIS_URL = process.env.DATABASE_URL = url;
      const id = randomUUID();
      const memory = (userId: string) => ({ backend, userId: `${userId}-${id}` });
      await agent(memory('ana')).agent.chat(FACT);
      expect(await told(memory('ana'))).toContain(FACT);
      expect(await told(memory('bob'))).not.toContain(FACT);
      const db = createDbAdapter({ type: backend as 'redis' | 'postgres', connectionString: url });
      expect((await db.listSessions(1000)).filter((session) => session.id.includes(id))).toEqual([]);
      for (const user of ['ana', 'bob']) await db.deleteSession(`praisonai-memory:${user}-${id}`);
      await db.disconnect();
      expect(warn).not.toHaveBeenCalled();
    });
  }

  it('answers without a memory that cannot be opened, and says why once', async () => {
    fs.writeFileSync('taken', '');
    const { agent: asked } = agent('sqlite:./taken/memory.db');
    expect(await asked.chat('one')).toBe('ok');
    expect(await asked.chat('two')).toBe('ok');
    const said = warn.mock.calls.flat().filter((text) => /works without its memory/.test(String(text)));
    expect(said).toHaveLength(1);
  });

  it('copies of an agent share one open file or database', async () => {
    const { agent: original } = agent('./shared.jsonl');
    expect(sharesMemory(original)).toBe(true);
    const [a, b] = [forkAgent(original), forkAgent(original)];
    await b.chat('hello');
    await a.chat(FACT);
    expect(a.getMemory()).toBe(b.getMemory());
    expect(a.getMemory()).toBeInstanceOf(FileMemory);
  });

  it('autoMemory saves what the user states as facts of their own, once', async () => {
    const { agent: asked } = agent({ autoMemory: true });
    await asked.chat('My name is José and I prefer metric units.');
    await asked.chat('Again: my name is José.');
    const saved = (asked.getMemory() as any).getAll().filter((entry: any) => entry.metadata.source === 'auto_memory');
    expect(saved.map((entry: any) => entry.content)).toEqual(["User's name: José", "User's preference: metric units"]);
    // On by request only
    const { agent: plain } = agent(true);
    await plain.chat('My name is José.');
    expect((plain.getMemory() as any).getAll()).toHaveLength(2);
  });

  it('autoMemory works with a database', async () => {
    const memory = { backend: 'sqlite', userId: 'ana', autoMemory: true };
    await agent(memory).agent.chat('By the way, call me Ana. I live in Rio de Janeiro.');
    expect(await told(memory, 'What is the location of the user?')).toContain("User's location: Rio de Janeiro");
  });

  it('a team keeps its memory in a database, under its own user', async () => {
    const run = async (memory: any, task: string) => {
      const llm = mockModel('Noted.');
      const member = new Agent({ name: 'T', instructions: 'Help.', llm, stream: false });
      await new AgentTeam({ agents: [member], tasks: [task], memory }).start();
      return JSON.stringify((llm.requests[0] as any).messages);
    };
    await run({ backend: 'sqlite', userId: 'praison' }, FACT);
    expect(fs.existsSync('.praisonai/long_term_praison.db')).toBe(true);
    expect(await run({ backend: 'sqlite', userId: 'praison' }, QUESTION)).toContain(FACT);
    await run({ user_id: 'ana', config: { provider: 'sqlite', db_path: 'team.db' } }, 'We ship on Friday');
    expect(await run({ user_id: 'ana', config: { provider: 'sqlite', db_path: 'team.db' } }, 'When do we ship it?')).toContain('We ship on Friday');
    expect(await run({ user_id: 'bob', config: { provider: 'sqlite', db_path: 'team.db' } }, 'When do we ship it?')).not.toContain('Friday');
  });

  it.each([
    ['a name', 'sqlite'],
    ['a backend', { backend: 'file' }],
    ['a config', { config: { provider: 'sqlite' } }],
  ])('a team without a userId, given %s, has a memory of its own and says so once', async (_name, memory) => {
    const make = (...tasks: string[]) => {
      const llm = mockModel(['ok', 'ok', 'ok', 'ok']);
      const member = new Agent({ name: 'T', instructions: 'Help.', llm, stream: false });
      return { llm, team: new AgentTeam({ agents: [member], tasks, memory: memory as any }) };
    };
    const first = make(FACT, QUESTION);
    await first.team.start();
    expect(JSON.stringify((first.llm.requests[1] as any).messages)).toContain(FACT);
    expect(warn.mock.calls.flat().filter((text) => /has no userId/.test(String(text)))).toHaveLength(1);
    const second = make(QUESTION);
    await second.team.start();
    expect(JSON.stringify((second.llm.requests[0] as any).messages)).not.toContain(FACT);
  });
});

describe('MemorySource', () => {
  it('opens once for everyone, and after a failure waits before it tries again', async () => {
    const store = { search: async () => [], add: async () => undefined };
    let works = false;
    const load = jest.fn(async () => { if (!works) throw new Error('down'); return store; });
    const source = new MemorySource(load);
    const now = jest.spyOn(Date, 'now').mockReturnValue(1_000_000);
    try {
      await expect(source.open()).rejects.toThrow('down');
      works = true;
      await expect(source.open()).rejects.toThrow('down');
      now.mockReturnValue(1_031_000);
      expect(await Promise.all([source.open(), source.open()])).toEqual([store, store]);
      expect(load).toHaveBeenCalledTimes(2);
    } finally {
      now.mockRestore();
    }
  });
});
