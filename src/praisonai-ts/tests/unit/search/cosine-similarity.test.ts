/** The arithmetic is shared; what each place says about vectors of unequal length is its own. */
import * as embeddings from '../../../src/embeddings';
import * as llm from '../../../src/llm/embeddings';
import { EmbeddingAgent } from '../../../src/agent/embedding';
import { FastContext } from '../../../src/cli/features/fast-context';
import { DocsManager } from '../../../src/memory/docs-manager';
import { MemoryVectorStore } from '../../../src/knowledge/rag-pipeline';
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

const places: [string, Similarity, string | undefined][] = [
  ['search/entries', cosineSimilarity, undefined],
  ['rag-pipeline', stored, undefined],
  ['docs-manager', docs, undefined],
  ['fast-context', fast, undefined],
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
