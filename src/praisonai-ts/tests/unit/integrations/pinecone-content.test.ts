/** Pinecone stores only vectors and metadata: a document's text has to survive the round trip. */
import { createPineconeStore } from '../../../src/integrations/vector/pinecone';
import { searchKnowledge } from '../../../src/agent/features/knowledge-search';

describe('PineconeVectorStore content', () => {
  let stored: any[];
  beforeEach(() => {
    stored = [];
    jest.spyOn(globalThis, 'fetch').mockImplementation(async (url: any, init: any) => {
      const reply = String(url).endsWith('/vectors/upsert')
        ? (stored.push(...JSON.parse(init.body).vectors), { upsertedCount: 1 })
        : String(url).endsWith('/query')
          ? { matches: stored.map((v) => ({ id: v.id, score: 1, metadata: v.metadata })) }
          : { host: 'index.example' };
      return new Response(JSON.stringify(reply));
    });
  });
  afterEach(() => jest.restoreAllMocks());

  const store = createPineconeStore({ apiKey: 'dummy' });
  const save = (vector: object) => store.upsert({ indexName: 'docs', vectors: [{ id: 'a', vector: [1], ...vector }] });
  const find = () => store.query({ indexName: 'docs', vector: [1] });

  it('returns the text and leaves the metadata as it was given', async () => {
    await save({ content: 'Refunds take 5 days', metadata: { source: 'faq' } });
    expect(await find()).toEqual([
      { id: 'a', score: 1, content: 'Refunds take 5 days', metadata: { source: 'faq' }, vector: undefined },
    ]);
    expect(await searchKnowledge({ search: find } as any, 'refund')).toContain('Refunds take 5 days');
  });

  it('adds nothing to a document without text', async () => {
    await save({ metadata: { source: 'faq' } });
    expect(stored[0].metadata).toEqual({ source: 'faq' });
    expect((await find())[0]).toMatchObject({ metadata: { source: 'faq' }, content: undefined });
  });

  it("keeps a caller's own _content field", async () => {
    await save({ content: 'Refunds take 5 days', metadata: { _content: 7 } });
    expect((await find())[0]).toMatchObject({ content: 'Refunds take 5 days', metadata: { _content: 7 } });
  });
});
