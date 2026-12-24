/**
 * Memory System - Conversation and context memory management
 */

import type { EntrySearch } from '../search/entries';

export interface MemoryEntry {
  id: string;
  content: string;
  role: 'user' | 'assistant' | 'system';
  timestamp: number;
  metadata?: Record<string, any>;
  embedding?: number[];
}

export interface MemoryConfig {
  maxEntries?: number;
  maxTokens?: number;
  embeddingProvider?: EmbeddingProvider;
}

export interface EmbeddingProvider {
  embed(text: string): Promise<number[]>;
  embedBatch(texts: string[]): Promise<number[][]>;
}

export interface SearchResult {
  entry: MemoryEntry;
  score: number;
}

/**
 * Memory class for managing conversation history and context
 */
export class Memory {
  private entries: Map<string, MemoryEntry> = new Map();
  private maxEntries: number;
  private maxTokens: number;
  private embeddingProvider?: EmbeddingProvider;
  /** Loaded and filled on the first search. */
  private finder?: EntrySearch<MemoryEntry>;

  constructor(config: MemoryConfig = {}) {
    this.maxEntries = config.maxEntries ?? 1000;
    if (this.maxEntries < 0) {
      throw new RangeError('maxEntries must be non-negative');
    }
    this.maxTokens = config.maxTokens ?? 100000;
    this.embeddingProvider = config.embeddingProvider;
  }

  /**
   * Add a memory entry
   */
  async add(content: string, role: 'user' | 'assistant' | 'system', metadata?: Record<string, any>): Promise<MemoryEntry> {
    const id = this.generateId();
    const entry: MemoryEntry = {
      id,
      content,
      role,
      timestamp: Date.now(),
      metadata
    };

    if (this.embeddingProvider) {
      entry.embedding = await this.embeddingProvider.embed(content);
    }

    this.entries.set(id, entry);
    this.enforceLimit();

    return entry;
  }

  /**
   * Get a memory entry by ID
   */
  get(id: string): MemoryEntry | undefined {
    return this.entries.get(id);
  }

  /**
   * Get all entries
   */
  getAll(): MemoryEntry[] {
    return Array.from(this.entries.values())
      .sort((a, b) => a.timestamp - b.timestamp);
  }

  /**
   * Get recent entries
   */
  getRecent(count: number): MemoryEntry[] {
    if (count === 0) return [];
    return this.getAll().slice(-count);
  }

  /**
   * The entries that answer `query` best, best first: by meaning with an
   * embedding provider, by the words of the query without one.
   */
  async search(query: string, limit: number = 5): Promise<SearchResult[]> {
    this.finder ??= new (await import('../search/entries')).EntrySearch<MemoryEntry>({ embedder: this.embeddingProvider, newestFirst: true });
    const hits = await this.finder.search(() => this.entries.values(), query, limit);
    return hits.map(({ item, score }) => ({ entry: item, score }));
  }

  /**
   * Delete a memory entry
   */
  delete(id: string): boolean {
    return this.entries.delete(id);
  }

  /**
   * Clear all memory
   */
  clear(): void {
    this.entries.clear();
  }

  /**
   * Get memory size
   */
  get size(): number {
    return this.entries.size;
  }

  /**
   * Build context string from recent memory
   */
  buildContext(count?: number): string {
    const entries = count !== undefined ? this.getRecent(count) : this.getAll();
    return entries
      .map(e => `${e.role}: ${e.content}`)
      .join('\n');
  }

  /**
   * Export memory to JSON
   */
  toJSON(): MemoryEntry[] {
    return this.getAll();
  }

  /**
   * Import memory from JSON
   */
  fromJSON(entries: MemoryEntry[]): void {
    this.entries.clear();
    for (const entry of entries) {
      this.entries.set(entry.id, entry);
    }
  }

  private generateId(): string {
    return `mem_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
  }

  private enforceLimit(): void {
    while (this.entries.size > this.maxEntries) {
      const oldest = this.getAll()[0];
      if (oldest) {
        this.entries.delete(oldest.id);
      }
    }
  }
}

/**
 * Create a memory instance
 */
export function createMemory(config?: MemoryConfig): Memory {
  return new Memory(config);
}
