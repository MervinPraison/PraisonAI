/** The arithmetic is shared; what each place says about vectors of unequal length is its own. */
import * as embeddings from '../../../src/embeddings';
import * as llm from '../../../src/llm/embeddings';
import { EmbeddingAgent } from '../../../src/agent/embedding';
import { FastContext } from '../../../src/cli/features/fast-context';
import { DocsManager } from '../../../src/memory/docs-manager';
import { MemoryVectorStore } from '../../../src/knowledge/rag-pipeline';
import { MemoryVectorStore as IntegrationMemoryVectorStore } from '../../../src/integrations/vector/base';
import { cosineSimilarity } from '../../../src/search/entries';

type Similarity = (a: number[], b: number[]) => number | Promise<number>;

const stored: Similarity = async (a, b) => {
  const store = new MemoryVectorStore();
  await store.insert('one', b);
  return (await store.search(a))[0].score;
};
const embedder = (a: number[], b: number[]) => async (text: string) => (text === 'query' ? a : b);
const docs: Similarity = async (a, b) => {
  const manager = new DocsManager({ embedder: embedder(a, b) });
  await manager.addDocument('one', 'text');
  return (await manager.search('query'))[0].score;
};
const fast: Similarity = async (a, b) => {
  const context = new FastContext({ embeddingProvider: { embed: embedder(a, b) } });
  context.registerSource('one', 'custom', ['text']);
  return (await context.getContext('query')).sources[0].relevance!;
};

const integrationStore = (metric: 'cosine' | 'euclidean'): Similarity => async (a, b) => {
  const store = new IntegrationMemoryVectorStore({ id: 'test' });
  await store.createIndex({ indexName: 'idx', dimension: b.length, metric });
  await store.upsert({ indexName: 'idx', vectors: [{ id: 'one', vector: b }] });
  return (await store.query({ indexName: 'idx', vector: a }))[0].score;
};

const places: [string, Similarity, string | undefined][] = [
  ['search/entries', cosineSimilarity, undefined],
  ['embeddings.cosineSimilaritySafe', embeddings.cosineSimilaritySafe, undefined],
  ['rag-pipeline', stored, undefined],
  ['docs-manager', docs, undefined],
  ['fast-context', fast, undefined],
  ['integrations/vector/base', integrationStore('cosine'), 'Vector dimensions must match'],
  ['embeddings', embeddings.cosineSimilarity, 'Embeddings must have same dimensions'],
  ['llm/embeddings', llm.cosineSimilarity, 'Vectors must have the same length'],
  ['EmbeddingAgent', (a, b) => new EmbeddingAgent({}).cosineSimilarity(a, b), 'Embeddings must have the same dimensions'],
];

it.each(places)('%s', async (_name, similarity, refusal) => {
  expect(await similarity([1, 2, 3], [1, 2, 3])).toBeCloseTo(1, 12);
  expect(await similarity([1, 0], [0, 1])).toBe(0);
  expect(await similarity([1, 2], [-1, -2])).toBeCloseTo(-1, 12);
  expect(await similarity([3, 4], [4, 3])).toBe(24 / 25);
  expect(await similarity([0, 0], [1, 2])).toBe(0);
  const unequal = (async () => similarity([1, 2], [1, 2, 3]))();
  if (refusal) await expect(unequal).rejects.toThrow(new Error(refusal));
  else expect(await unequal).toBe(0);
});

it.each([
  ['embeddings', embeddings.euclideanDistance, 'Embeddings must have same dimensions'],
  ['llm/embeddings', llm.euclideanDistance, 'Vectors must have the same length'],
])('euclidean distance of %s', (_name, distance, refusal) => {
  expect(distance([0, 0], [3, 4])).toBe(5);
  expect(distance([1, 2], [1, 2])).toBe(0);
  expect(() => distance([1], [1, 2])).toThrow(new Error(refusal));
});

it('integrations/vector/base delegates euclidean metric to shared distance helper', async () => {
  const query = integrationStore('euclidean');
  expect(await query([0, 0], [3, 4])).toBeCloseTo(1 / 6, 12);
  expect(await query([1, 2], [1, 2])).toBeCloseTo(1, 12);
  await expect(query([1], [1, 2])).rejects.toThrow('Vector dimensions must match');
});
