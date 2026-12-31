import { ChromaVectorStore } from '../../../src/integrations/vector/chroma';
import { ChromaMemory } from '../../../src/memory/adapters';
import { startChromaServer } from '../../helpers/chroma-server';

describe('Chroma over its v2 API', () => {
  let server: Awaited<ReturnType<typeof startChromaServer>>;
  beforeAll(async () => { server = await startChromaServer(); });
  afterAll(() => server.close());

  it('creates, writes, searches, lists, updates and deletes', async () => {
    const store = new ChromaVectorStore({ port: server.port, apiKey: 'secret-token' });
    await store.createIndex({ indexName: 'docs', dimension: 2, metric: 'cosine' });
    await store.createIndex({ indexName: 'docs', dimension: 2, metric: 'cosine' }); // there already
    await store.upsert({ indexName: 'docs', vectors: [
      { id: 'a', vector: [1, 0], content: 'east', metadata: { side: 'e', year: 1 } },
      { id: 'b', vector: [0, 1], content: 'north', metadata: { side: 'n', year: 1 } },
    ] });

    const hits = await store.query({ indexName: 'docs', vector: [1, 0.1], topK: 1 });
    expect(hits).toMatchObject([{ id: 'a', content: 'east', metadata: { side: 'e' } }]);
    expect(hits[0].score).toBeGreaterThan(0.9);
    expect(await store.query({ indexName: 'docs', vector: [1, 0], filter: { side: 'n', year: 1 } })).toMatchObject([{ id: 'b' }]);
    expect(await store.describeIndex('docs')).toEqual({ dimension: 2, count: 2, metric: 'cosine' });
    expect(await store.listIndexes()).toEqual(['docs']);

    await store.update('docs', 'b', { side: 's' });
    await store.delete({ indexName: 'docs', filter: { side: 's' } });
    expect((await store.list({ indexName: 'docs' })).map(({ id }) => id)).toEqual(['a']);

    expect(server.requests.every(({ path, token }) => path.includes('/api/v2/') && token === 'secret-token')).toBe(true);
    expect(JSON.stringify(store)).not.toContain('secret-token');
  });

  it('goes on when another program made the collection anew', async () => {
    const store = new ChromaVectorStore({ port: server.port });
    await store.createIndex({ indexName: 'moved', dimension: 1 });
    const other = new ChromaVectorStore({ port: server.port });
    await other.deleteIndex('moved');
    await other.createIndex({ indexName: 'moved', dimension: 1 });
    await store.upsert({ indexName: 'moved', vectors: [{ id: 'x', vector: [1], content: 'x' }] });
    expect(await other.list({ indexName: 'moved' })).toHaveLength(1);
    await expect(store.query({ indexName: 'never', vector: [1] })).rejects.toThrow('Chroma API error: 404');
  });

  it('ChromaMemory saves, finds and lists, for one user when asked', async () => {
    const memory = new ChromaMemory({ port: server.port, embedder: (text) => [text.includes('tea') ? 1 : 0, 1] });
    await memory.add('Ana drinks tea', { user_id: 'ana' });
    await memory.add('Bob drinks tea', { user_id: 'bob' });
    expect((await memory.search('tea', 5)).length).toBe(2);
    expect((await memory.search('tea', 5, { userId: 'bob' })).map(({ text }) => text)).toEqual(['Bob drinks tea']);
    expect((await memory.getAllMemories({ user_id: 'ana' })).map(({ text }) => text)).toEqual(['Ana drinks tea']);
    await memory.resetLongTerm();
    expect(await memory.getAllMemories()).toEqual([]);
  });
});
