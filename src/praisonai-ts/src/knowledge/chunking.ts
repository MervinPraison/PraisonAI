/**
 * Chunking - Text chunking utilities for RAG
 */
import type { EmbeddingProvider } from './rag';

export type ChunkStrategy = 'size' | 'recursive' | 'sentence' | 'paragraph' | 'semantic';

export interface ChunkingConfig {
  /**
   * Most characters in a chunk (default 500), a positive integer. With `sentence` and
   * `paragraph`, a size you set joins short neighbours up to it; without one, each
   * sentence or paragraph is a chunk.
   */
  chunkSize?: number;
  /** Non-negative integer below chunkSize; default 50, or floor(10% of sizes <= 50). */
  overlap?: number;
  /**
   * `size`: windows of a fixed size. `recursive`: windows that end at a paragraph, line,
   * sentence or word. `sentence`, `paragraph`. `semantic`: where the subject changes,
   * with `embeddingModel` and `chunkAsync()`; without them, at headings and list items.
   */
  strategy?: ChunkStrategy;
  separator?: string;
  /** Compares sentences for `semantic`: an embedding provider, or the name of a model (Python `embedding_model`). */
  embeddingModel?: EmbeddingProvider | string;
}

export interface Chunk {
  content: string;
  index: number;
  startOffset: number;
  endOffset: number;
  metadata?: Record<string, any>;
}

type Span = [start: number, end: number];

const SPACE = /\s/;
/** Sentences shorter than this are compared together with the next one. */
const MIN_COMPARED = 24;
const EMBEDDED_AT_ONCE = 100;

function toChunks(text: string, spans: Span[]): Chunk[] {
  const chunks: Chunk[] = [];
  for (const [from, to] of spans) {
    const content = text.slice(from, to).trim();
    if (!content) continue;
    const startOffset = text.indexOf(content[0], from);
    chunks.push({ content, index: chunks.length, startOffset, endOffset: startOffset + content.length });
  }
  return chunks;
}

const isInsidePair = (text: string, at: number) => /^[\ud800-\udbff][\udc00-\udfff]$/.test(text.slice(at - 1, at + 1));

/** The best place to end a chunk in (start, limit]. A paragraph or a sentence must not leave less than half of it. */
function cutBefore(text: string, start: number, limit: number): number {
  const half = start + Math.floor((limit - start) / 2);
  const near = text.slice(half, limit + 1);
  const paragraph = Math.max(near.lastIndexOf('\n\n'), near.lastIndexOf('\n\r\n'));
  const line = near.lastIndexOf('\n');
  for (const at of [paragraph, line]) if (at > 0) return half + at;
  for (let at = limit; at > half; at--) if (endsSentence(text, at)) return at;
  for (let at = limit; at > start; at--) if (SPACE.test(text[at])) return at;
  return isInsidePair(text, limit) && limit - 1 > start ? limit - 1 : limit;
}

/** Does a sentence end right before `at`? "3.14" and "v1.2" are not two sentences. */
function endsSentence(text: string, at: number): boolean {
  if (/[。！？]/.test(text[at - 1])) return true;
  return (at >= text.length || SPACE.test(text[at])) && /[.!?…][)"'\]”’]?$/.test(text.slice(Math.max(0, at - 2), at));
}

/** Sentences and lines, joined until they have at least `least` characters. */
function sentenceSpans(text: string, least = 1): Span[] {
  const spans: Span[] = [];
  let start = -1; // of the first character of the sentence, and the place behind its last one
  let end = 0;
  for (let at = 1; at <= text.length; at++) {
    if (!SPACE.test(text[at - 1])) {
      if (start < 0) start = at - 1;
      end = at;
    }
    if (start < 0 || end - start < least) continue;
    if (at === text.length || text[at] === '\n' || endsSentence(text, at)) {
      spans.push([start, end]);
      start = -1;
    }
  }
  if (start >= 0) {
    if (spans.length > 0) spans[spans.length - 1][1] = end;
    else spans.push([start, end]);
  }
  return spans;
}

function paragraphSpans(text: string): Span[] {
  const spans: Span[] = [];
  let start = 0;
  for (const gap of text.matchAll(/\r?\n[ \t]*\r?\n\s*/g)) {
    spans.push([start, gap.index]);
    start = gap.index + gap[0].length;
  }
  spans.push([start, text.length]);
  return spans.filter(([from, to]) => to > from);
}

/**
 * Where the subject changes: sentences whose neighbourhood is clearly less like the
 * one before than usual in this text. No fixed limit, because each embedding model
 * has its own scale.
 */
async function subjectChanges(vectors: number[][]): Promise<Set<number>> {
  const { cosineSimilarity } = await import('../search/entries');
  const mean = (from: number, to: number) => {
    const near = vectors.slice(Math.max(0, from), to);
    return near[0].map((_, i) => near.reduce((sum, vector) => sum + vector[i], 0) / near.length);
  };
  const similarity = vectors.slice(1).map((_, i) => cosineSimilarity(mean(i - 1, i + 1), mean(i + 1, i + 3)));
  const average = similarity.reduce((a, b) => a + b, 0) / similarity.length;
  const spread = Math.sqrt(similarity.reduce((sum, s) => sum + (s - average) ** 2, 0) / similarity.length);
  const lowest = average - Math.max(spread / 2, 0.02);
  const changes = similarity.flatMap((s, i) =>
    s < lowest && s <= (similarity[i - 1] ?? 1) && s < (similarity[i + 1] ?? 1.1) ? [i + 1] : []);
  return new Set(changes);
}

/**
 * Chunking class for splitting text into chunks
 */
export class Chunking {
  private chunkSize: number;
  private overlap: number;
  private strategy: ChunkStrategy;
  private separator: string;
  private embeddingModel?: EmbeddingProvider | string;
  /** Join sentences or paragraphs up to `chunkSize`: only when a size was asked for. */
  private joins: boolean;

  constructor(config: ChunkingConfig = {}) {
    this.chunkSize = config.chunkSize ?? 500;
    this.overlap = config.overlap ?? (this.chunkSize > 50 ? 50 : Math.floor(this.chunkSize / 10));
    this.strategy = config.strategy ?? 'size';
    this.separator = config.separator ?? ' ';
    this.embeddingModel = config.embeddingModel;
    this.joins = config.chunkSize !== undefined && Number.isInteger(this.chunkSize) && this.chunkSize > 0;
    // Only the paths with windows use overlap, so only they can loop forever.
    // Sentence, paragraph and semantic configs that worked before still do.
    if (!['sentence', 'paragraph', 'semantic'].includes(this.strategy)) {
      this.validateSizeConfig();
    }
  }

  private validateSizeConfig(): void {
    if (!Number.isInteger(this.chunkSize) || this.chunkSize <= 0) {
      throw new RangeError('chunkSize must be a positive integer');
    }
    if (!Number.isInteger(this.overlap) || this.overlap < 0 || this.overlap >= this.chunkSize) {
      throw new RangeError('overlap must be a non-negative integer smaller than chunkSize');
    }
  }

  /**
   * Chunk text based on configured strategy
   */
  chunk(text: string): Chunk[] {
    switch (this.strategy) {
      case 'recursive':
        return this.chunkByRecursive(text);
      case 'sentence':
        return this.joins ? this.join(text, sentenceSpans(text), this.overlap) : this.chunkBySentence(text);
      case 'paragraph':
        return this.joins ? this.join(text, paragraphSpans(text)) : this.chunkByParagraph(text);
      case 'semantic':
        if (this.embeddingModel) {
          throw new Error('Chunking with an embeddingModel has to wait for the model: use `await chunkAsync(text)`');
        }
        return this.joins ? this.cutLong(text, this.chunkBySemantic(text)) : this.chunkBySemantic(text);
      default:
        return this.chunkBySize(text);
    }
  }

  /**
   * Chunk text based on configured strategy, also when that needs a model:
   * `semantic` with an `embeddingModel` starts a chunk where the subject changes.
   */
  async chunkAsync(text: string): Promise<Chunk[]> {
    if (this.strategy !== 'semantic' || !this.embeddingModel) return this.chunk(text);
    const spans = sentenceSpans(text, MIN_COMPARED);
    if (spans.length < 3) return this.join(text, spans);
    if (typeof this.embeddingModel === 'string') {
      const { createEmbeddingProvider } = await import('../llm/embeddings');
      this.embeddingModel = createEmbeddingProvider({ model: this.embeddingModel });
    }
    const vectors: number[][] = [];
    for (let i = 0; i < spans.length; i += EMBEDDED_AT_ONCE) {
      const batch = spans.slice(i, i + EMBEDDED_AT_ONCE).map(([start, end]) => text.slice(start, end));
      vectors.push(...await this.embeddingModel.embedBatch(batch));
    }
    if (vectors.length !== spans.length) throw new Error(`Expected ${spans.length} embeddings, received ${vectors.length}`);
    return this.join(text, spans, 0, await subjectChanges(vectors));
  }

  /**
   * Chunk by size, each chunk ending at the last paragraph, line, sentence or word
   * that fits. Text without spaces is cut at the size.
   */
  chunkByRecursive(text: string): Chunk[] {
    this.validateSizeConfig();
    return toChunks(text, this.windows(text, 0, text.length));
  }

  private windows(text: string, from: number, to: number): Span[] {
    const spans: Span[] = [];
    // The other strategies accept an overlap that no window can have
    const overlap = this.overlap < this.chunkSize ? this.overlap : 0;
    let start = from;
    while (start < to) {
      const end = start + this.chunkSize < to ? cutBefore(text, start, start + this.chunkSize) : to;
      spans.push([start, end]);
      if (end >= to) break;
      let next = Math.max(end - overlap, start + 1);
      // Begin the repeated part at a word
      if (next < end && !SPACE.test(text[next - 1])) {
        const space = text.slice(next, end + 1).search(SPACE);
        if (space >= 0) next += space;
      }
      while (next < to && SPACE.test(text[next])) next++;
      start = isInsidePair(text, next) ? next + 1 : next;
    }
    return spans;
  }

  private cutLong(text: string, chunks: Chunk[]): Chunk[] {
    return toChunks(text, chunks.flatMap(({ startOffset, endOffset }) =>
      endOffset - startOffset > this.chunkSize ? this.windows(text, startOffset, endOffset) : [[startOffset, endOffset] as Span]));
  }

  /** Join neighbours up to the chunk size, never across a break. A span that is longer than the size is cut. */
  private join(text: string, spans: Span[], overlap = 0, breaks: Set<number> = new Set()): Chunk[] {
    const joined: Span[] = [];
    let first = 0;
    for (let i = 0; i < spans.length; i++) {
      const next = spans[i + 1];
      if (next && !breaks.has(i + 1) && next[1] - spans[first][0] <= this.chunkSize) continue;
      const [start, end] = [spans[first][0], spans[i][1]];
      if (end - start > this.chunkSize) joined.push(...this.windows(text, start, end));
      else joined.push([start, end]);
      const before = first;
      first = i + 1;
      // Repeat the last sentences when they fit the overlap, and the next one still fits behind them
      while (next && first - 1 > before && end - spans[first - 1][0] <= overlap && next[1] - spans[first - 1][0] <= this.chunkSize) first--;
    }
    return toChunks(text, joined);
  }

  /**
   * Chunk by fixed size with overlap
   */
  chunkBySize(text: string): Chunk[] {
    this.validateSizeConfig();
    const chunks: Chunk[] = [];
    let startOffset = 0;
    let index = 0;

    while (startOffset < text.length) {
      let endOffset = Math.min(startOffset + this.chunkSize, text.length);
      // Half an emoji is no text: databases refuse the request with it
      if (isInsidePair(text, endOffset)) endOffset += endOffset - 1 - this.overlap > startOffset ? -1 : 1;
      const content = text.slice(startOffset, endOffset);

      chunks.push({
        content,
        index,
        startOffset,
        endOffset
      });

      startOffset = endOffset - this.overlap;
      if (startOffset >= text.length - this.overlap) break;
      if (isInsidePair(text, startOffset)) startOffset++;
      index++;
    }

    return chunks;
  }

  /**
   * Chunk by sentences
   */
  chunkBySentence(text: string): Chunk[] {
    const chunks: Chunk[] = [];
    // Periods between digits stay inside numbers, not at sentence boundaries.
    // Include the unterminated tail and punctuation-only spans as well.
    for (const match of text.matchAll(/(?:\d\.(?=\d)|[^.!?])+[.!?]*|[.!?]+/g)) {
      const content = match[0].trim();
      if (!content) continue;
      const startOffset = match.index + match[0].indexOf(content);
      chunks.push({
        content,
        index: chunks.length,
        startOffset,
        endOffset: startOffset + content.length
      });
    }
    return chunks;
  }

  /**
   * Chunk by paragraphs
   */
  chunkByParagraph(text: string): Chunk[] {
    const paragraphs = text.split(/\r?\n(?:\r?\n)+/).map(p => p.trim()).filter(Boolean);
    let offset = 0;

    return paragraphs.map((content, index) => {
      const startOffset = text.indexOf(content, offset);
      offset = startOffset + content.length;
      return {
        content,
        index,
        startOffset,
        endOffset: offset
      };
    });
  }

  /**
   * Chunk at headings and list items, without a model. For the meaning of the text,
   * set `embeddingModel` and call `chunkAsync()`.
   */
  chunkBySemantic(text: string): Chunk[] {
    // Simplified semantic chunking - split on headers, lists, etc.
    const patterns = [
      /^#{1,6}\s+.+$/gm,  // Headers
      /^\s*[-*]\s+/gm,    // List items
      /^\d+\.\s+/gm       // Numbered lists
    ];

    let chunks: Chunk[] = [];
    let lastEnd = 0;
    let index = 0;

    // Find semantic boundaries
    const boundaries: number[] = [0];
    for (const pattern of patterns) {
      let match;
      while ((match = pattern.exec(text)) !== null) {
        boundaries.push(match.index);
      }
    }
    boundaries.push(text.length);
    boundaries.sort((a, b) => a - b);

    // Create chunks from boundaries
    for (let i = 0; i < boundaries.length - 1; i++) {
      const start = boundaries[i];
      const end = boundaries[i + 1];
      const content = text.slice(start, end).trim();
      
      if (content.length > 0) {
        chunks.push({
          content,
          index: index++,
          startOffset: start,
          endOffset: end
        });
      }
    }

    return chunks.length > 0 ? chunks : this.chunkBySize(text);
  }

  /**
   * Merge small chunks
   */
  mergeSmallChunks(chunks: Chunk[], minSize: number = 100): Chunk[] {
    const merged: Chunk[] = [];
    let current: Chunk | null = null;

    for (const chunk of chunks) {
      if (!current) {
        current = { ...chunk };
      } else if (current.content.length < minSize) {
        current.content += '\n' + chunk.content;
        current.endOffset = chunk.endOffset;
      } else {
        merged.push(current);
        current = { ...chunk };
      }
    }

    if (current) {
      merged.push(current);
    }

    return merged.map((c, i) => ({ ...c, index: i }));
  }
}

/**
 * Create a Chunking instance
 */
export function createChunking(config?: ChunkingConfig): Chunking {
  return new Chunking(config);
}
