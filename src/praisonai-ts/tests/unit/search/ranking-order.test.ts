/** Best match first, in every place that ranks: turning one of these sorts around must fail a test. */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { Memory } from '../../../src/memory/memory';
import { FileMemory } from '../../../src/memory/file-memory';
import { KnowledgeBase } from '../../../src/knowledge/rag';
import { Knowledge } from '../../../src/knowledge/knowledge';
import { CrossEncoderReranker, LLMReranker } from '../../../src/knowledge/reranker';
import { MemoryVectorStore as PipelineStore } from '../../../src/knowledge/rag-pipeline';
import { MemoryVectorStore } from '../../../src/integrations/vector/base';

// Added in neither order, so that no sort at all fails too.
const texts = ['green tea', 'green tea with lemon and honey', 'plain water'];
const added = [texts[1], texts[2], texts[0]];
const vectors: Record<string, number[]> = {
  [texts[0]]: [1, 0.1], [texts[1]]: [1, 1], [texts[2]]: [0.1, 1], 'tea, green?': [1, 0],
};
const embedder = {
  embed: async (text: string) => vectors[text],
  embedBatch: async (list: string[]) => list.map((text) => vectors[text]),
};
const query = 'tea, green?';

let dir: string;
beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ranking-')); });
afterAll(() => fs.rmSync(dir, { recursive: true, force: true }));

describe.each([['by keywords', undefined, 2], ['by meaning', embedder, 3]] as const)('%s', (name, embeddingProvider, found) => {
  const expected = texts.slice(0, found);

  it('memory', async () => {
    const memory = new Memory({ embeddingProvider });
    for (const text of added) await memory.add(text, 'user');
    expect((await memory.search(query)).map((hit) => hit.entry.content)).toEqual(expected);
    expect((await memory.search(query, 1)).map((hit) => hit.entry.content)).toEqual([texts[0]]);
  });

  it('file memory', async () => {
    const memory = new FileMemory({ filePath: path.join(dir, `${name}.jsonl`), embeddingProvider });
    for (const text of added) await memory.add(text, 'user');
    expect((await memory.search(query)).map((hit) => hit.entry.content)).toEqual(expected);
    const gone = (await memory.getAll()).find((entry) => entry.content === texts[0])!;
    await memory.delete(gone.id);
    expect((await memory.search(query)).map((hit) => hit.entry.content)).toEqual(expected.slice(1));
  });

  it('knowledge', async () => {
    const kb = new KnowledgeBase({ embeddingProvider });
    await kb.addBatch(added.map((content) => ({ id: content, content })));
    expect((await kb.search(query)).map((hit) => hit.document.id)).toEqual(expected);
    const knowledge = new Knowledge({ embeddingProvider });
    for (const text of added) await knowledge.store(text);
    expect((await knowledge.search(query)).results.map((hit) => hit.text)).toEqual(expected);
  });

  it('reranker', async () => {
    const reranker = new CrossEncoderReranker(embeddingProvider && { embedFn: embeddingProvider.embedBatch });
    const ranked = await reranker.rerank(query, added.map((content, i) => ({ id: String(i), content })));
    expect(ranked.map((hit) => hit.content)).toEqual(texts);
    expect(ranked.map((hit) => hit.originalRank)).toEqual([2, 0, 1]);
  });
});

it('model reranker', async () => {
  const reranker = new LLMReranker({ generateFn: async (prompt) => String(10 - texts.findIndex((text) => prompt.includes(`Document: ${text}\n`))) });
  const ranked = await reranker.rerank(query, added.map((content, i) => ({ id: String(i), content })));
  expect(ranked.map((hit) => hit.content)).toEqual(texts);
});

it('vector stores', async () => {
  const pipeline = new PipelineStore();
  for (const text of added) await pipeline.insert(text, vectors[text]);
  expect((await pipeline.search([1, 0])).map((hit) => hit.id)).toEqual(texts);

  const store = new MemoryVectorStore();
  await store.createIndex({ indexName: 'i', dimension: 2 });
  await store.upsert({ indexName: 'i', vectors: added.map((id) => ({ id, vector: vectors[id] })) });
  expect((await store.query({ indexName: 'i', vector: [1, 0], topK: 3 })).map((hit) => hit.id)).toEqual(texts);
});

describe('with an embedder', () => {
  const far = { embed: async (text: string) => (text === 'q' ? [1, 0] : [0.35, 1]), embedBatch: async (list: string[]) => list.map(() => [0.35, 1]) };

  it('knowledge has no cut-off of its own, and keeps the one that was set', async () => {
    const open = new KnowledgeBase({ embeddingProvider: far });
    await open.add({ id: 'a', content: 'a' });
    expect(await open.search('q')).toHaveLength(1); // similarity 0.33
    const strict = new KnowledgeBase({ embeddingProvider: far, similarityThreshold: 0.7 });
    await strict.add({ id: 'a', content: 'a' });
    expect(await strict.search('q')).toEqual([]);
  });

  it('entries saved without a vector are still found by their words', async () => {
    const filePath = path.join(dir, 'older.jsonl');
    await new FileMemory({ filePath }).add('My dog is called Rex', 'user');
    const memory = new FileMemory({ filePath, embeddingProvider: { ...far, embed: async () => [1, 0] } });
    expect((await memory.search('What is my dog called?')).map((hit) => hit.entry.content)).toEqual(['My dog is called Rex']);
  });

  it('a long document gives its best passages, not all of it', async () => {
    const kb = new KnowledgeBase({ embeddingProvider: far });
    await kb.add({ id: 'a', content: `${'Nothing to see here. '.repeat(1000)}The garden gate is green. ${'More of the same. '.repeat(1000)}` });
    const context = kb.buildContext(await kb.search('garden gate?'));
    expect(context).toContain('The garden gate is green.');
    expect(context.length).toBeLessThan(4000);
  });
});
