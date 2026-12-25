/**
 * How memory and knowledge look something up: by meaning when there is an
 * embedder, by keywords when there is none.
 */
import { embedOnce } from '../memory/memory';
import { createKeywordSearch, type KeywordHit, type KeywordSearch, type SearchEntry } from './keyword';

export interface EmbeddedEntry extends SearchEntry {
  embedding?: number[];
}

/** Cosine similarity; 0 when the vectors do not fit together (another embedding model) or are empty. */
export function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const size = Math.sqrt(normA) * Math.sqrt(normB);
  return size === 0 ? 0 : dot / size;
}

/** The search of one store. */
export class EntrySearch<T extends EmbeddedEntry> {
  private readonly keywords: KeywordSearch<T>;
  private readonly embedder?: { embed(text: string): Promise<number[]> };
  private readonly lowest: number;

  /**
   * @param options.lowest - least similarity that counts, when an embedder is used (default: any)
   * @param options.newestFirst - which of two equal keyword matches comes first (default: the one added first)
   */
  constructor(options: { embedder?: { embed(text: string): Promise<number[]> }; lowest?: number; newestFirst?: boolean }) {
    this.keywords = createKeywordSearch<T>(options.newestFirst);
    this.embedder = options.embedder;
    this.lowest = options.lowest ?? -1;
  }

  async search(items: () => Iterable<T>, query: string, limit: number): Promise<Array<KeywordHit<T>>> {
    if (!this.embedder) return this.keywords.search(items(), query, limit);

    const { embedder } = this;
    const vector = await embedOnce(embedder, (text) => embedder.embed(text), query);
    const hits: Array<KeywordHit<T>> = [];
    // An entry saved before there was an embedder has no vector. It is still found by its words.
    const plain: T[] = [];
    for (const item of items()) {
      if (item.embedding?.length !== vector.length) { plain.push(item); continue; }
      const score = cosineSimilarity(vector, item.embedding);
      if (score >= this.lowest) hits.push({ item, score, exact: false });
    }
    if (plain.length > 0) hits.push(...this.keywords.search(plain, query, limit));
    return hits.sort((a, b) => b.score - a.score).slice(0, limit);
  }
}

/** Characters in one passage, and passages in one excerpt: 5 results stay near Python's 4,000 tokens. */
const PASSAGE_SIZE = 800;
const EXCERPT_PASSAGES = 4;

/** Cut a text at white space into passages of at most `size` characters. Together they are the text. */
export function passagesOf(text: string, size: number): string[] {
  return text.match(new RegExp(`[^]{1,${size}}(?=\\s|$)|[^]{1,${size}}`, 'gu')) ?? [];
}

type Passage = SearchEntry & { at: number };
/** The passages of texts that were asked about before, by text. */
export type ExcerptCache = Map<string, { passages: Passage[]; search: KeywordSearch<Passage> }>;
const CACHED_TEXTS = 10;

/**
 * The passages of a long text that answer `query` best, in their own order.
 * Undefined when the text is short. A `cache` spares a store from cutting and
 * indexing the same long document on every turn.
 */
export function excerptOf(text: string, query: string, cache?: ExcerptCache): string | undefined {
  if (text.length <= PASSAGE_SIZE * EXCERPT_PASSAGES) return undefined;
  let known = cache?.get(text);
  if (!known) {
    const passages = passagesOf(text, PASSAGE_SIZE).map((content, at) => ({ id: String(at), content, at }));
    known = { passages, search: createKeywordSearch<Passage>() };
  }
  if (cache) {
    cache.delete(text); // the last one used goes last
    cache.set(text, known);
    if (cache.size > CACHED_TEXTS) cache.delete(cache.keys().next().value!);
  }
  const { passages, search } = known;
  const ranked = search.search(passages, query, EXCERPT_PASSAGES).map((hit) => hit.item.at);
  // An answer often runs on into the next passage, or began in the one before.
  const near = new Set((ranked.length > 0 ? ranked : [0]).flatMap((i) => [i, i + 1, i - 1]).filter((i) => i in passages));
  const picked = new Set([...near].slice(0, EXCERPT_PASSAGES));
  return [...picked].sort((a, b) => a - b)
    .map((i) => (i > 0 && !picked.has(i - 1) ? `[...]${passages[i].content}` : passages[i].content))
    .join('');
}
