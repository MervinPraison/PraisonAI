/**
 * Fast Context - Fast retrieval and summarization pipeline
 * Minimizes tokens and latency with deterministic caching
 */

import { cosineSimilarity } from '../../search/entries';

export interface FastContextConfig {
  maxTokens?: number;
  cacheEnabled?: boolean;
  cacheTTL?: number;
  summarizer?: (text: string, maxTokens: number) => Promise<string>;
  embeddingProvider?: {
    embed: (text: string) => Promise<number[]>;
  };
}

export interface ContextSource {
  id: string;
  type: 'memory' | 'knowledge' | 'file' | 'custom';
  content: string;
  relevance?: number;
  metadata?: Record<string, any>;
}

export interface FastContextResult {
  context: string;
  sources: ContextSource[];
  tokenCount: number;
  cached: boolean;
  latencyMs: number;
}

// ============================================================================
// LineRange & FileMatch (Python parity with praisonaiagents/context/fast/result.py)
// ============================================================================

/**
 * Represents a range of lines in a file.
 * 
 * Python parity: praisonaiagents/context/fast/result.py:13-52
 */
export interface LineRange {
  /** Starting line number (1-indexed) */
  start: number;
  /** Ending line number (1-indexed, inclusive) */
  end: number;
  /** Optional content of the lines */
  content?: string;
  /** Score indicating relevance (0.0-1.0) */
  relevanceScore: number;
}

/**
 * Create a LineRange with defaults.
 */
export function createLineRange(config: Partial<LineRange> & { start: number; end: number }): LineRange {
  return {
    start: Math.max(1, config.start),
    end: Math.max(config.start, config.end),
    content: config.content,
    relevanceScore: config.relevanceScore ?? 1.0,
  };
}

/**
 * Get the number of lines in a range.
 */
export function getLineCount(range: LineRange): number {
  return range.end - range.start + 1;
}

/**
 * Check if two line ranges overlap.
 */
export function rangesOverlap(a: LineRange, b: LineRange): boolean {
  return !(a.end < b.start || a.start > b.end);
}

/**
 * Merge two overlapping line ranges.
 */
export function mergeRanges(a: LineRange, b: LineRange): LineRange {
  if (!rangesOverlap(a, b)) {
    throw new Error('Cannot merge non-overlapping ranges');
  }
  return {
    start: Math.min(a.start, b.start),
    end: Math.max(a.end, b.end),
    content: undefined, // Content needs to be re-fetched
    relevanceScore: Math.max(a.relevanceScore, b.relevanceScore),
  };
}

/**
 * Represents a file match from Fast Context search.
 * 
 * Python parity: praisonaiagents/context/fast/result.py:55-92
 */
export interface FileMatch {
  /** Absolute or relative path to the file */
  path: string;
  /** List of relevant line ranges in the file */
  lineRanges: LineRange[];
  /** Overall relevance score (0.0-1.0) */
  relevanceScore: number;
  /** Number of pattern matches found */
  matchCount: number;
}

/**
 * Create a FileMatch with defaults.
 */
export function createFileMatch(config: Partial<FileMatch> & { path: string }): FileMatch {
  return {
    path: config.path,
    lineRanges: config.lineRanges ?? [],
    relevanceScore: config.relevanceScore ?? 1.0,
    matchCount: config.matchCount ?? 0,
  };
}

/**
 * Add a line range to a file match, merging with existing overlapping ranges.
 */
export function addLineRangeToFileMatch(fileMatch: FileMatch, lineRange: LineRange): void {
  const overlapping: LineRange[] = [];
  const nonOverlapping: LineRange[] = [];
  
  for (const existing of fileMatch.lineRanges) {
    if (rangesOverlap(existing, lineRange)) {
      overlapping.push(existing);
    } else {
      nonOverlapping.push(existing);
    }
  }
  
  // Merge all overlapping ranges
  let merged = lineRange;
  for (const overlap of overlapping) {
    merged = mergeRanges(merged, overlap);
  }
  
  fileMatch.lineRanges = [...nonOverlapping, merged].sort((a, b) => a.start - b.start);
}

/**
 * Get total number of lines across all ranges in a file match.
 */
export function getTotalLines(fileMatch: FileMatch): number {
  return fileMatch.lineRanges.reduce((sum, r) => sum + getLineCount(r), 0);
}

export interface CacheEntry {
  result: FastContextResult;
  timestamp: number;
  hits: number;
}

/**
 * Fast Context class for efficient context retrieval
 */
export class FastContext {
  private config: FastContextConfig;
  private cache: Map<string, CacheEntry> = new Map();
  private cacheVersion = 0;
  private sources: Map<string, ContextSource[]> = new Map();
  private embeddings: WeakMap<ContextSource, number[]> = new WeakMap();

  constructor(config: FastContextConfig = {}) {
    this.config = {
      maxTokens: 4000,
      cacheEnabled: true,
      cacheTTL: 300000, // 5 minutes
      ...config
    };
  }

  /**
   * Register a context source
   */
  registerSource(
    id: string,
    type: ContextSource['type'],
    contents: string[],
    metadata?: Record<string, any>
  ): void {
    const sources: ContextSource[] = contents.map((content, i) => ({
      id: `${id}_${i}`,
      type,
      content,
      metadata
    }));
    this.sources.set(id, sources);
    this.clearCache();
  }

  /**
   * Register memory as a source
   */
  registerMemory(memory: { getAll: () => Array<{ content: string; metadata?: any }> }): void {
    const entries = memory.getAll();
    const sources: ContextSource[] = entries.map((entry, i) => ({
      id: `memory_${i}`,
      type: 'memory',
      content: entry.content,
      metadata: entry.metadata
    }));
    this.sources.set('memory', sources);
    this.clearCache();
  }

  /**
   * Register knowledge base as a source
   */
  registerKnowledge(
    knowledge: { search: (query: string, limit?: number) => Promise<Array<{ content: string; score: number }>> }
  ): void {
    // Store reference for dynamic retrieval
    (this as any)._knowledgeBase = knowledge;
    this.clearCache();
  }

  /**
   * Get context for a query
   */
  async getContext(query: string): Promise<FastContextResult> {
    const startTime = Date.now();

    // Check cache
    if (this.config.cacheEnabled) {
      const cached = this.getFromCache(query);
      if (cached) {
        return {
          ...cached.result,
          cached: true,
          latencyMs: Date.now() - startTime
        };
      }
    }

    // Gather relevant sources
    const cacheVersion = this.cacheVersion;
    const relevantSources = await this.gatherRelevantSources(query);

    // Build context within token limit
    const { context, sources, tokenCount } = await this.buildContext(relevantSources, query);

    const result: FastContextResult = {
      context,
      sources,
      tokenCount,
      cached: false,
      latencyMs: Date.now() - startTime
    };

    // Cache result, unless the sources changed while it was built
    if (this.config.cacheEnabled && cacheVersion === this.cacheVersion) {
      this.addToCache(query, result);
    }

    return result;
  }

  /**
   * Gather relevant sources for a query
   */
  private async gatherRelevantSources(query: string): Promise<ContextSource[]> {
    const allSources: ContextSource[] = [];

    // Get from registered sources
    for (const sources of this.sources.values()) {
      allSources.push(...sources);
    }

    // Get from knowledge base if registered
    const kb = (this as any)._knowledgeBase;
    if (kb) {
      try {
        const kbResults = await kb.search(query, 10);
        for (let i = 0; i < kbResults.length; i++) {
          allSources.push({
            id: `kb_${i}`,
            type: 'knowledge',
            content: kbResults[i].content,
            relevance: kbResults[i].score
          });
        }
      } catch {
        // Ignore knowledge base errors
      }
    }

    // Score copies: a score belongs to this query, the registered sources to all
    const scored = this.config.embeddingProvider
      ? await this.scoreRelevance(allSources, query)
      : this.scoreRelevanceSimple(allSources, query);

    // Sort by relevance
    return scored.sort((a, b) => (b.relevance || 0) - (a.relevance || 0));
  }

  /**
   * Score relevance using embeddings
   */
  private async scoreRelevance(sources: ContextSource[], query: string): Promise<ContextSource[]> {
    const provider = this.config.embeddingProvider!;
    const queryEmbedding = await provider.embed(query);
    const scored: ContextSource[] = [];

    for (const source of sources) {
      let relevance = source.relevance;
      if (relevance === undefined) {
        let embedding = this.embeddings.get(source);
        if (!embedding) {
          embedding = await provider.embed(source.content);
          this.embeddings.set(source, embedding);
        }
        relevance = cosineSimilarity(queryEmbedding, embedding);
      }
      scored.push({ ...source, relevance });
    }

    return scored;
  }

  /**
   * Simple text-based relevance scoring
   */
  private scoreRelevanceSimple(sources: ContextSource[], query: string): ContextSource[] {
    const queryWords = query.toLowerCase().split(/\s+/);

    return sources.map((source) => {
      if (source.relevance !== undefined) return { ...source };

      const contentLower = source.content.toLowerCase();
      let score = 0;

      for (const word of queryWords) {
        if (contentLower.includes(word)) {
          score += 1 / queryWords.length;
        }
      }

      // Boost for exact phrase match
      if (contentLower.includes(query.toLowerCase())) {
        score += 0.5;
      }

      return { ...source, relevance: Math.min(score, 1) };
    });
  }

  /**
   * Build context from sources within token limit
   */
  private async buildContext(
    sources: ContextSource[],
    query: string
  ): Promise<{ context: string; sources: ContextSource[]; tokenCount: number }> {
    const maxTokens = this.config.maxTokens || 4000;
    const usedSources: ContextSource[] = [];
    const contextParts: string[] = [];
    let tokenCount = 0;

    for (const source of sources) {
      const sourceTokens = this.estimateTokens(source.content);

      if (tokenCount + sourceTokens <= maxTokens) {
        contextParts.push(source.content);
        usedSources.push(source);
        tokenCount += sourceTokens;
      } else if (this.config.summarizer && sourceTokens > 100) {
        // Try to summarize if too long
        const remainingTokens = maxTokens - tokenCount;
        if (remainingTokens > 50) {
          const summary = await this.config.summarizer(source.content, remainingTokens);
          const summaryTokens = this.estimateTokens(summary);
          if (tokenCount + summaryTokens <= maxTokens) {
            contextParts.push(summary);
            usedSources.push({ ...source, content: summary, metadata: { ...source.metadata, summarized: true } });
            tokenCount += summaryTokens;
          }
        }
      }

      if (tokenCount >= maxTokens * 0.95) break;
    }

    return {
      context: contextParts.join('\n\n'),
      sources: usedSources,
      tokenCount
    };
  }

  /**
   * Get from cache
   */
  private getFromCache(key: string): CacheEntry | null {
    const entry = this.cache.get(key);
    if (!entry) return null;

    // Check TTL
    if (Date.now() - entry.timestamp > (this.config.cacheTTL || 300000)) {
      this.cache.delete(key);
      return null;
    }

    entry.hits++;
    return entry;
  }

  /**
   * Add to cache
   */
  private addToCache(key: string, result: FastContextResult): void {
    this.cache.set(key, {
      result,
      timestamp: Date.now(),
      hits: 0
    });

    // Limit cache size
    if (this.cache.size > 100) {
      const oldest = Array.from(this.cache.entries())
        .sort((a, b) => a[1].timestamp - b[1].timestamp)[0];
      if (oldest) {
        this.cache.delete(oldest[0]);
      }
    }
  }

  /**
   * Clear cache
   */
  clearCache(): void {
    this.cacheVersion++;
    this.cache.clear();
  }

  /**
   * Get cache stats
   */
  getCacheStats(): { size: number; totalHits: number } {
    let totalHits = 0;
    for (const entry of this.cache.values()) {
      totalHits += entry.hits;
    }
    return { size: this.cache.size, totalHits };
  }

  /**
   * Estimate token count
   */
  private estimateTokens(text: string): number {
    return Math.ceil(text.length / 4);
  }

  /**
   * Clear all sources
   */
  clearSources(): void {
    this.sources.clear();
    (this as any)._knowledgeBase = undefined;
    this.clearCache();
  }
}

/**
 * Create a fast context instance
 */
export function createFastContext(config?: FastContextConfig): FastContext {
  return new FastContext(config);
}

/**
 * Quick context retrieval
 */
export async function getQuickContext(
  query: string,
  sources: string[],
  maxTokens?: number
): Promise<string> {
  const fc = createFastContext({ maxTokens, cacheEnabled: false });
  fc.registerSource('quick', 'custom', sources);
  const result = await fc.getContext(query);
  return result.context;
}
