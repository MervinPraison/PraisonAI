/** `Knowledge` with a `vector_store`: documents are there for the next program, in a file or a database. */
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { Knowledge } from '../../../src/knowledge/knowledge';
import { registerKnowledgeFactory } from '../../../src/knowledge/adapters';
import { openWithAnyDriver } from '../../../src/db/sqlite-adapter';
import { createMemoryVectorStore } from '../../../src/integrations/vector';
import { startChroma, startPinecone, startQdrant, startWeaviate, type VectorServer } from '../../helpers/vector-servers';
import { removeFolder } from '../../helpers/remove-folder';

/** Texts that share words are near each other. */
const embeddingProvider = {
  calls: 0,
  async embed(text: string) {
    this.calls++;
    const vector = new Array(32).fill(0.001);
    for (const word of text.toLowerCase().match(/[a-z]+/g) ?? []) vector[[...word].reduce((h, c) => (h * 31 + c.charCodeAt(0)) % 9973, 7) % 32] += 1;
    return vector;
  },
  async embedBatch(texts: string[]) { return Promise.all(texts.map((text) => this.embed(text))); },
};

let folder: string;
beforeEach(() => { folder = fs.mkdtempSync(path.join(os.tmpdir(), 'saved-')); });
afterEach(() => removeFolder(folder));

type Place = { start?: () => Promise<VectorServer>; store: (url: string) => { provider: any; config?: object } };
const places: Record<string, Place> = {
  sqlite: { store: () => ({ provider: 'sqlite', config: { db_path: path.join(folder, 'sub', 'k.db') } }) },
  qdrant: { start: () => startQdrant({ strict: true }), store: (url) => ({ provider: 'qdrant', config: { host: '127.0.0.1', port: new URL(url).port, collection_name: 'docs' } }) },
  pinecone: { start: () => startPinecone(), store: (url) => ({ provider: 'pinecone', config: { api_key: 'test-key', index_name: 'my_docs', controller_url: url } }) },
  weaviate: { start: () => startWeaviate(), store: (url) => ({ provider: 'weaviate', config: { clusterUrl: url, collectionName: 'docs' } }) },
  chroma: { start: startChroma, store: (url) => ({ provider: 'chroma', config: { url } }) },
};

describe.each(Object.entries(places))('Knowledge saved in %s', (_name, place) => {
  let server: VectorServer | undefined;
  const open = (config: object = {}) => new Knowledge({ vector_store: place.store(server?.url ?? ''), embeddingProvider, ...config });
  beforeEach(async () => { server = await place.start?.(); });
  afterEach(() => server?.close());

  it('gives the documents to the next program', async () => {
    expect((await open().search('refunds')).results).toEqual([]);
    const first = await open().store('Refunds take 5 days.', { userId: 'u1', metadata: { source: 'faq.md', tags: ['x', 'y'] } });
    expect(first.success).toBe(true);
    await open().store('Shipping is free.', { userId: 'u2' });

    const next = open();
    const [best] = (await next.search('how long do refunds take', { limit: 1 })).results;
    expect(best).toMatchObject({ id: first.id, text: 'Refunds take 5 days.', source: 'faq.md', metadata: { tags: ['x', 'y'], user_id: 'u1' } });
    expect((await next.search('refunds', { userId: 'u2' })).results.map((r) => r.text)).toEqual(['Shipping is free.']);
    expect((await next.search('refunds', { filters: { source: 'faq.md' } })).results).toHaveLength(1);
  });

  it('keeps one copy of what a program adds at each start, and embeds it once', async () => {
    const file = path.join(folder, 'faq.txt');
    fs.writeFileSync(file, 'Refunds take 5 days.');
    const start = async (userId = 'u1') => {
      const kb = open();
      await kb.store('Shipping is free.', { userId });
      await kb.store('Shipping is free.', { userId, metadata: { source: 'terms.md' } });
      return (await kb.add(file, { userId })).metadata.results.map((entry: any) => entry.id);
    };
    const ids = await start();
    embeddingProvider.calls = 0;
    expect(await start()).toEqual(ids);
    expect(embeddingProvider.calls).toBe(0);
    expect((await open().agetAll({ userId: 'u1' })).results).toHaveLength(3);

    await start('u2');
    expect((await open().agetAll()).results).toHaveLength(6);
    // A text that was changed since stays as it was changed.
    await open().update(ids[0], 'Refunds take 9 days.');
    await start();
    expect((await open().agetAll({ userId: 'u1' })).results.map((item) => item.text).sort())
      .toEqual(['Refunds take 5 days.', 'Refunds take 9 days.', 'Shipping is free.', 'Shipping is free.']);
  });

  it('changes and deletes documents, by id and by scope', async () => {
    const kb = open();
    const { id } = await kb.store('Refunds take 5 days.', { userId: 'u1' });
    await kb.store('Shipping is free.', { userId: 'u2' });
    expect((await kb.update(id, 'Refunds take 9 days.')).success).toBe(true);
    expect(await open().aget(id)).toMatchObject({ text: 'Refunds take 9 days.', metadata: { user_id: 'u1' } });
    expect((await kb.update('nothing', 'x')).success).toBe(false);
    expect(await kb.adelete(id)).toBe(true);
    expect(await kb.adelete(id)).toBe(false);
    expect(kb.history(id).map((entry) => entry.event)).toEqual(['ADD', 'UPDATE', 'DELETE']);

    await kb.store('Refunds need a receipt.', { userId: 'u1' });
    await kb.adeleteAll({ userId: 'u2' });
    expect((await open().agetAll()).results.map((r) => r.text)).toEqual(['Refunds need a receipt.']);
    await kb.areset();
    expect((await open().agetAll()).results).toEqual([]);
  });

  it('indexes a folder once, also in the next program, and replaces a changed file', async () => {
    const docs = path.join(folder, 'docs');
    fs.mkdirSync(docs);
    fs.writeFileSync(path.join(docs, 'a.md'), 'Refunds take 5 days.');
    fs.writeFileSync(path.join(docs, 'b.md'), 'Shipping is free.');
    expect((await open().index(docs)).filesIndexed).toBe(2);
    fs.writeFileSync(path.join(docs, 'a.md'), 'Refunds take 12 days now.');
    expect(await open().index(docs)).toMatchObject({ filesIndexed: 1, filesSkipped: 1 });
    expect((await open().agetAll()).results.map((r) => r.text).sort()).toEqual(['Refunds take 12 days now.', 'Shipping is free.']);
  });

  it('indexes a folder for each user, and does not store a file twice after a run that was killed', async () => {
    const docs = path.join(folder, 'docs');
    fs.mkdirSync(docs);
    fs.writeFileSync(path.join(docs, 'a.md'), 'Refunds take 5 days.');
    expect((await open().index(docs, { userId: 'u1' })).filesIndexed).toBe(1);
    expect((await open().index(docs, { userId: 'u2' })).filesIndexed).toBe(1);
    expect((await open().search('refunds', { userId: 'u2' })).results).toHaveLength(1);
    expect((await open().index(docs, { userId: 'u1' })).filesSkipped).toBe(1);

    // The state file is written last, so a killed run leaves none.
    fs.rmSync(path.join(docs, '.praisonai'), { recursive: true });
    expect((await open().index(docs, { userId: 'u1' })).filesSkipped).toBe(1);
    fs.writeFileSync(path.join(docs, 'a.md'), 'Refunds take 12 days now.');
    await open().index(docs, { userId: 'u1' });
    expect((await open().agetAll()).results.map((r) => r.text).sort()).toEqual(['Refunds take 12 days now.', 'Refunds take 5 days.']);
  });

  it('says what to call instead of the methods that cannot wait', () => {
    expect(() => open().getAll()).toThrow(/agetAll\(\)/);
  });
});

describe('Knowledge saved in one file', () => {
  const file = () => path.join(folder, 'k.db');
  const open = (config: object = {}) => new Knowledge({ vector_store: { provider: 'sqlite', config: { db_path: file() } }, ...config });

  it('saves the vectors, so the next program embeds only the question', async () => {
    await open({ embeddingProvider }).add(['Refunds take 5 days', 'Shipping is free']);
    embeddingProvider.calls = 0;
    expect((await open({ embeddingProvider }).search('when do refunds come', { limit: 1 })).results[0].text).toBe('Refunds take 5 days');
    expect(embeddingProvider.calls).toBe(1);
  });

  it('indexes one folder into two files without storing or embedding it again', async () => {
    const docs = path.join(folder, 'docs');
    fs.mkdirSync(docs);
    fs.writeFileSync(path.join(docs, 'a.md'), 'Refunds take 5 days.');
    const stores = ['one.db', 'two.db'].map((name) => () =>
      open({ embeddingProvider, vector_store: { provider: 'sqlite', config: { db_path: path.join(folder, name) } } }));
    for (const store of stores) await store().index(docs);
    embeddingProvider.calls = 0;
    for (const store of [...stores, ...stores]) expect((await store().index(docs)).filesSkipped).toBe(1);
    expect(embeddingProvider.calls).toBe(0);
    fs.unlinkSync(path.join(docs, 'a.md'));
    for (const store of stores) {
      await store().index(docs);
      expect((await store().agetAll()).results).toEqual([]);
    }
  });

  it('keeps the old text of a changed file when the new one cannot be embedded', async () => {
    const docs = path.join(folder, 'docs');
    fs.mkdirSync(docs);
    fs.writeFileSync(path.join(docs, 'a.md'), 'Refunds take 5 days.');
    await open({ embeddingProvider }).index(docs);
    fs.writeFileSync(path.join(docs, 'a.md'), 'Refunds take 12 days now.');
    const down = { embed: async () => { throw new Error('down'); }, embedBatch: async () => { throw new Error('down'); } };
    expect(await open({ embeddingProvider: down }).index(docs)).toMatchObject({ success: false });
    expect((await open().agetAll()).results.map((r) => r.text)).toEqual(['Refunds take 5 days.']);
  });

  it('searches by words when there is no embedding model', async () => {
    await open().store('Refunds take 5 days.');
    await open().store('Shipping is free.');
    expect((await open().search('refunds')).results.map((r) => r.text)).toEqual(['Refunds take 5 days.']);
  });

  it('sees what another program wrote meanwhile', async () => {
    const [one, two] = [open(), open()];
    await one.store('Refunds take 5 days.');
    expect((await two.agetAll()).results).toHaveLength(1);
    await one.store('Shipping is free.');
    expect((await two.search('shipping')).results).toHaveLength(1);
    await two.adeleteAll();
    expect((await one.agetAll()).results).toEqual([]);
  });

  it('opens a file that Python wrote', async () => {
    const { connection } = await openWithAnyDriver(file());
    connection.exec('CREATE TABLE knowledge (id TEXT PRIMARY KEY, content TEXT NOT NULL, metadata TEXT, user_id TEXT, agent_id TEXT, run_id TEXT, created_at REAL)');
    connection.prepare('INSERT INTO knowledge VALUES (?, ?, ?, ?, ?, ?, ?)').run('17', 'Refunds take 5 days.', '{"source": "faq.md"}', 'u1', null, null, 1.5);
    connection.close();
    const kb = open({ embeddingProvider });
    expect((await kb.search('refunds', { userId: 'u1' })).results).toMatchObject([{ id: '17', source: 'faq.md' }]);
    expect((await kb.search('refunds', { userId: 'u2' })).results).toEqual([]);
  });
});

describe('vector_store', () => {
  it('without one, documents stay in memory and the plain methods work', async () => {
    for (const config of [null, {}, { vector_store: { provider: 'memory' } }]) {
      const kb = new Knowledge(config);
      await kb.store('Refunds take 5 days.');
      expect(kb.getAll().results).toHaveLength(1);
      expect((await kb.agetAll()).results).toHaveLength(1);
    }
  });

  it('takes a vector store object', async () => {
    const vector_store = { provider: createMemoryVectorStore(), config: { collection_name: 'docs' } };
    await new Knowledge({ vector_store, embeddingProvider }).store('Refunds take 5 days.');
    expect((await new Knowledge({ vector_store, embeddingProvider }).search('refunds')).results).toHaveLength(1);
  });

  it('is found under both names, with its settings flat or in `config`', async () => {
    const db = (name: string) => path.join(folder, `${name}.db`);
    const forms: Array<[string, object]> = [
      ['a', { vectorStore: { provider: 'sqlite', dbPath: db('a') } }],
      ['b', { vectorStore: { provider: 'sqlite', config: { db_path: db('b') } } }],
      ['c', { vector_store: { provider: 'sqlite', db_path: db('c') } }],
      ['d', { vector_store: { provider: 'sqlite', config: { dbPath: db('d') } } }],
    ];
    for (const [name, config] of forms) {
      expect((await new Knowledge(config).store('Refunds take 5 days.')).success).toBe(true);
      expect(fs.existsSync(db(name))).toBe(true);
      expect((await new Knowledge(config).agetAll()).results).toHaveLength(1);
    }
    await new Knowledge({ vectorStore: createMemoryVectorStore(), embeddingProvider }).store('a');
  });

  it('keeps the same text once, also in memory', async () => {
    for (const vector_store of [undefined, { provider: 'sqlite', db_path: path.join(folder, 'once.db') }]) {
      const kb = new Knowledge({ vector_store });
      const first = await kb.store('Refunds take 5 days.');
      expect((await kb.store('Refunds take 5 days.')).id).toBe(first.id);
      await kb.store('Refunds take 5 days.', { userId: 'u1' });
      expect((await kb.agetAll()).results).toHaveLength(2);
      await kb.update(first.id, 'Refunds take 9 days.');
      await kb.store('Refunds take 5 days.');
      expect((await kb.agetAll()).results.map((item) => item.text).sort()).toEqual(['Refunds take 5 days.', 'Refunds take 5 days.', 'Refunds take 9 days.']);
    }
  });

  it('refuses an unknown name and lists the known ones', async () => {
    await expect(new Knowledge({ vector_store: { provider: 'nowhere' } }).search('x')).rejects.toThrow(/"nowhere".*chroma, pinecone, qdrant, sqlite, weaviate.*registerKnowledgeFactory/);
  });

  it('takes a place that a program registered', async () => {
    const added: string[] = [];
    registerKnowledgeFactory('mine', ({ settings }) => ({
      add: async (text: string) => { added.push(`${settings.where}: ${text}`); return { id: String(added.length), success: true }; },
      search: async () => ({ results: [], totalCount: 0 }),
    }) as any);
    await new Knowledge({ vector_store: { provider: 'mine', config: { where: 'here' } } }).add(['one', 'two']);
    expect(added).toEqual(['here: one', 'here: two']);
  });

  it('refuses vectors of another embedding model and names the way out', async () => {
    const provider = createMemoryVectorStore();
    const open = (size: number) => new Knowledge({
      vector_store: { provider }, embeddingProvider: { embed: async () => new Array(size).fill(1), embedBatch: async (t: string[]) => t.map(() => new Array(size).fill(1)) },
    });
    await open(2).store('a');
    jest.spyOn(console, 'error').mockImplementation(() => {});
    expect((await open(3).store('b')).message).toMatch(/2 numbers.*gives 3.*collection_name/);
  });

  it('saves in a file, with a notice, when Chroma is given only a folder', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    await new Knowledge({ vector_store: { provider: 'chroma', config: { path: folder } } }).store('Refunds take 5 days.');
    expect(fs.existsSync(path.join(folder, 'knowledge.db'))).toBe(true);
    expect(warn.mock.calls.join()).toContain('chroma run');
  });

  it('keeps keys out of JSON', () => {
    const kb = new Knowledge({ vector_store: { provider: 'qdrant', config: { api_key: 'secret-key' } }, embedder: { provider: 'openai', config: { api_key: 'secret-key' } } });
    expect(kb.config.vector_store.config.api_key).toBe('secret-key');
    expect(JSON.stringify(kb)).not.toContain('secret-key');
  });

  afterEach(() => jest.restoreAllMocks());
});

describe('reranking a search', () => {
  it('uses the words of the query when no reranker is named', async () => {
    const kb = new Knowledge({ vector_store: { provider: 'sqlite', config: { db_path: path.join(folder, 'r.db') } }, embeddingProvider: { embed: async () => [1], embedBatch: async (t: string[]) => t.map(() => [1]) }, reranker: { default_rerank: true } });
    await kb.add(['shipping is free', 'parking is behind the house', 'refunds take 5 days']);
    expect((await kb.search('refunds take days', { limit: 1 })).results[0].text).toBe('refunds take 5 days');
  });
});
