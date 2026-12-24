/**
 * Memory must not score noise.
 *
 * The default memory embedder was the sync placeholder in src/embeddings,
 * which returned `Math.random()` vectors. Every similarity search over memory
 * was therefore meaningless, with nothing to indicate it — the module even
 * claimed "Python parity" in its docstring.
 */

import { embed, embeddings, getDimensions } from '../../../src/embeddings';

jest.mock('../../../src/llm/embeddings', () => ({
  embed: jest.fn(async (_text: string, opts?: { model?: string }) => ({
    embedding: [0.1, 0.2, 0.3],
    usage: { tokens: 1 },
  })),
  embedMany: jest.fn(async (texts: string[]) => ({
    embeddings: texts.map(() => [0.1, 0.2, 0.3]),
  })),
  getDefaultEmbeddingModel: jest.fn(() => 'text-embedding-3-small'),
}));

describe('embedding functions in src/embeddings', () => {
  it('return the vectors of the real embedder, never random ones', async () => {
    expect((await embed('hello')).embedding).toEqual([0.1, 0.2, 0.3]);
    expect((await embeddings(['a', 'b'])).embeddings).toEqual([[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]]);
  });

  it('reports dimensions, which needs no network', () => {
    expect(getDimensions('text-embedding-3-small')).toBe(1536);
  });
});

describe('ChromaMemory default embedder', () => {
  it('routes through the real async embedder, not the sync placeholder', async () => {
    const { embed: realEmbed } = await import('../../../src/llm/embeddings');
    const { ChromaMemory } = await import('../../../src/memory/adapters');

    const memory = new ChromaMemory({ embeddingModel: 'text-embedding-3-small' });
    const vector = await (memory as any).embedText('hello', {});

    expect(realEmbed).toHaveBeenCalledWith('hello', { model: 'text-embedding-3-small' });
    expect(vector).toEqual([0.1, 0.2, 0.3]);
  });
});
