import { EntrySearch, type EmbeddedEntry } from '../../../src/search/entries';

const entries: EmbeddedEntry[] = [
  { id: '1', content: 'alpha topic', embedding: [1, 0] },
  { id: '2', content: 'beta topic', embedding: [0, 1] },
  { id: '3', content: 'gamma topic', embedding: [0.5, 0.5] },
];

describe('EntrySearch', () => {
  it.each([0, -1])('returns empty without calling embedder when limit is %s', async (limit) => {
    const embed = jest.fn(async () => [1, 0]);
    const search = new EntrySearch<EmbeddedEntry>({ embedder: { embed } });

    expect(await search.search(() => entries, 'alpha', limit)).toEqual([]);
    expect(embed).not.toHaveBeenCalled();
  });

  it('returns empty without calling embedder when there are no entries', async () => {
    const embed = jest.fn(async () => [1, 0]);
    const search = new EntrySearch<EmbeddedEntry>({ embedder: { embed } });

    expect(await search.search(() => [], 'alpha', 5)).toEqual([]);
    expect(embed).not.toHaveBeenCalled();
  });

  it('ranks embedded entries by cosine similarity and respects positive limit', async () => {
    const embed = jest.fn(async () => [1, 0]);
    const search = new EntrySearch<EmbeddedEntry>({ embedder: { embed } });

    const hits = await search.search(() => entries, 'alpha', 2);
    expect(hits.map((h) => h.item.id)).toEqual(['1', '3']);
    expect(embed).toHaveBeenCalledTimes(1);
  });
});
