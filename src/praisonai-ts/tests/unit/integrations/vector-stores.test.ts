/** Every vector database client against a server that speaks the vendor's API and refuses what it refuses. */
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import {
  createChromaStore, createPineconeStore, createQdrantStore, createWeaviateStore, createMemoryVectorStore,
} from '../../../src/integrations/vector';
import { startChroma, startPinecone, startQdrant, startWeaviate, type VectorServer } from '../../helpers/vector-servers';
import type { BaseVectorStore } from '../../../src/integrations/vector';

const kinds: Record<string, { start?: () => Promise<VectorServer>; open: (url: string) => BaseVectorStore }> = {
  memory: { open: () => createMemoryVectorStore() },
  qdrant: { start: () => startQdrant({ apiKey: 'secret' }), open: (url) => createQdrantStore({ url, apiKey: 'secret' }) },
  'qdrant cloud': { start: () => startQdrant({ strict: true }), open: (url) => createQdrantStore({ url }) },
  pinecone: { start: () => startPinecone(), open: (url) => createPineconeStore({ apiKey: 'test-key', controllerUrl: url }) },
  'pinecone namespace': { start: () => startPinecone(), open: (url) => createPineconeStore({ apiKey: 'test-key', controllerUrl: url, namespace: 'n1' }) },
  weaviate: { start: () => startWeaviate({ apiKey: 'secret' }), open: (url) => createWeaviateStore({ host: url, apiKey: 'secret' }) },
  chroma: { start: startChroma, open: (url) => createChromaStore({ path: url }) },
};

describe.each(Object.entries(kinds))('%s vector store', (_name, { start, open }) => {
  let server: VectorServer | undefined;
  let store: BaseVectorStore;
  const indexName = 'my_docs';

  beforeEach(async () => {
    server = await start?.();
    store = open(server?.url ?? '');
    await store.createIndex({ indexName, dimension: 2 });
    await store.upsert({
      indexName,
      vectors: [
        { id: 'refunds', vector: [1, 0], content: 'Refunds take "5" days', metadata: { topic: 'money', page: 1, tags: ['a', 'b'], author: { name: 'Ann' }, none: null } },
        { id: 'parking', vector: [0, 1], content: 'Park in lot 7', metadata: { topic: 'cars', page: 2 } },
        { id: '42', vector: [0.9, 0.1], content: 'Fees', metadata: { topic: 'money', page: 2 } },
      ],
    });
  });
  afterEach(() => server?.close());

  it('finds the nearest documents, with their own ids, text and metadata', async () => {
    const hits = await store.query({ indexName, vector: [1, 0], topK: 2 });
    expect(hits.map((hit) => String(hit.id))).toEqual(['refunds', '42']);
    expect(hits[0]).toMatchObject({ content: 'Refunds take "5" days', metadata: { topic: 'money', page: 1, tags: ['a', 'b'], author: { name: 'Ann' } } });
    expect(hits[0].score).toBeCloseTo(1);
    expect(hits[1].score).toBeLessThan(hits[0].score);
  });

  it('filters by one and by two fields', async () => {
    const find = async (filter: Record<string, any>) => (await store.query({ indexName, vector: [0, 1], filter })).map((hit) => String(hit.id));
    expect(await find({ topic: 'money' })).toEqual(['42', 'refunds']);
    expect(await find({ topic: 'money', page: 1 })).toEqual(['refunds']);
    expect(await find({ topic: 'none' })).toEqual([]);
  });

  it('lists documents by filter and by id, over several pages', async () => {
    await store.upsert({ indexName, vectors: Array.from({ length: 150 }, (_, i) => ({ id: `n${i}`, vector: [0.5, 0.5], content: `n ${i}`, metadata: { topic: 'numbers' } })) });
    const listed = await store.list({ indexName, filter: { topic: 'numbers' }, limit: 1000 });
    expect(new Set(listed.map((doc) => doc.id)).size).toBe(150);
    expect(await store.list({ indexName, limit: 1000 })).toHaveLength(153);
    expect(await store.list({ indexName, limit: 120 })).toHaveLength(120);
    const [one, ...rest] = await store.list({ indexName, ids: ['parking', 'missing'] });
    expect([one, rest]).toMatchObject([{ id: 'parking', content: 'Park in lot 7', metadata: { topic: 'cars' } }, []]);
  });

  it('changes metadata without losing the text, and deletes', async () => {
    await store.update(indexName, 'parking', { topic: 'garage' });
    expect(await store.list({ indexName, ids: ['parking'] })).toMatchObject([{ content: 'Park in lot 7', metadata: { topic: 'garage', page: 2 } }]);
    await store.delete({ indexName, ids: ['parking'] });
    await store.delete({ indexName, filter: { topic: 'money' } });
    expect(await store.list({ indexName })).toEqual([]);
  });

  it('tells about its indexes', async () => {
    expect(await store.hasIndex(indexName)).toBe(true);
    expect(await store.hasIndex('other')).toBe(false);
    expect(await store.describeIndex(indexName)).toMatchObject({ count: 3, metric: 'cosine' });
    await store.deleteIndex(indexName);
    expect(await store.listIndexes()).toEqual([]);
  });

  it('refuses vectors of another length', async () => {
    if (!server) return; // memory takes any
    await expect(store.upsert({ indexName, vectors: [{ id: 'x', vector: [1, 2, 3] }] })).rejects.toThrow(/dimension|lengths/);
  });
});

it('says which server cannot be reached', async () => {
  await expect(createQdrantStore({ url: 'http://127.0.0.1:1' }).listIndexes()).rejects.toThrow(/Qdrant.*127\.0\.0\.1:1/);
});

it('gives up on a server that takes the request and never answers', async () => {
  const server = createServer(() => undefined);
  await new Promise<void>((done) => server.listen(0, '127.0.0.1', done));
  const limit = AbortSignal.timeout.bind(AbortSignal);
  const spy = jest.spyOn(AbortSignal, 'timeout').mockImplementation(() => limit(50));
  try {
    const { port } = server.address() as AddressInfo;
    await expect(createQdrantStore({ url: `http://127.0.0.1:${port}` }).listIndexes()).rejects.toThrow(/Qdrant cannot be reached .*timeout/);
  } finally {
    spy.mockRestore();
    server.closeAllConnections();
    server.close();
  }
}, 5000);

it('takes a list of allowed values in a Qdrant filter', async () => {
  const server = await startQdrant();
  const store = createQdrantStore({ url: server.url });
  await store.createIndex({ indexName: 'd', dimension: 1 });
  await store.upsert({ indexName: 'd', vectors: ['a', 'b', 'c'].map((id) => ({ id, vector: [1], metadata: { id } })) });
  expect(await store.query({ indexName: 'd', vector: [1], filter: { id: ['a', 'c'] } })).toHaveLength(2);
  await server.close();
});
