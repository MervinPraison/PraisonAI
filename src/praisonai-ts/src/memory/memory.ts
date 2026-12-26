/**
 * Memory System - Conversation and context memory management
 */

import type { EntrySearch } from '../search/entries';
import { Logger } from '../utils/logger';
import type { MemoryHooks, MemoryHooksConfig } from './hooks';

type Hooks = MemoryHooks | Omit<MemoryHooksConfig, 'logging'>;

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
  /**
   * What to do before and after a memory is stored, found, read or deleted. For
   * `add()`, `search()`, `retrieve()` and `remove()`: the key is the id of the entry, the
   * value its content. `get()` and `delete()` cannot wait for a hook, so they run none.
   */
  hooks?: Hooks;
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
  private hooks?: Hooks;
  private saidNoHooks = false;

  constructor(config: MemoryConfig = {}) {
    this.maxEntries = config.maxEntries ?? 1000;
    if (this.maxEntries < 0) {
      throw new RangeError('maxEntries must be non-negative');
    }
    this.maxTokens = config.maxTokens ?? 100000;
    this.embeddingProvider = config.embeddingProvider;
    this.hooks = config.hooks;
  }

  private sayNoHooks(called: string, use: string, names: Array<Exclude<keyof MemoryHooksConfig, 'logging'>>): void {
    if (!this.hooks || this.saidNoHooks) return;
    const config = 'getConfig' in this.hooks ? this.hooks.getConfig() : this.hooks;
    if (!names.some((name) => config[name])) return;
    this.saidNoHooks = true;
    void Logger.warnAlways(`Memory.${called}() cannot wait for hooks, so it runs none. Use: await memory.${use}(id)`);
  }

  /**
   * Add a memory entry. One that a `beforeStore` hook cancels is returned, but not kept.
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

    const { hooks } = this;
    if (hooks?.beforeStore) {
      const kept = await hooks.beforeStore(id, content, metadata);
      if (!kept) return entry;
      Object.assign(entry, { id: kept.key, content: kept.value, metadata: kept.metadata ?? metadata });
    }

    const provider = this.embeddingProvider;
    if (provider) entry.embedding = await embedOnce(provider, (text) => provider.embed(text), entry.content);

    this.entries.set(entry.id, entry);
    this.enforceLimit();
    if (hooks?.afterStore) await hooks.afterStore(entry.id, entry.content, entry.metadata);

    return entry;
  }

  /**
   * Get a memory entry by ID
   */
  get(id: string): MemoryEntry | undefined {
    this.sayNoHooks('get', 'retrieve', ['beforeRetrieve', 'afterRetrieve']);
    return this.entries.get(id);
  }

  /** `get()`, with the hooks. */
  async retrieve(id: string): Promise<MemoryEntry | undefined> {
    const { hooks } = this;
    const key = hooks?.beforeRetrieve ? await hooks.beforeRetrieve(id) : id;
    if (key === null) return undefined;
    const entry = this.entries.get(key);
    if (!hooks?.afterRetrieve) return entry;
    const content = await hooks.afterRetrieve(key, entry?.content);
    return entry && { ...entry, content };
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
    const { hooks } = this;
    if (hooks?.beforeSearch) {
      const asked = await hooks.beforeSearch(query, { limit });
      if (!asked) return [];
      ({ query } = asked);
      limit = asked.options?.limit ?? limit;
    }
    this.finder ??= new (await import('../search/entries')).EntrySearch<MemoryEntry>({ embedder: this.embeddingProvider, newestFirst: true });
    const hits = await this.finder.search(() => this.entries.values(), query, limit);
    const results = hits.map(({ item, score }) => ({ entry: item, score }));
    return hooks?.afterSearch ? hooks.afterSearch(query, results) : results;
  }

  /**
   * Delete a memory entry
   */
  delete(id: string): boolean {
    this.sayNoHooks('delete', 'remove', ['beforeDelete', 'afterDelete']);
    return this.entries.delete(id);
  }

  /** `delete()`, with the hooks. False when a hook cancels it. */
  async remove(id: string): Promise<boolean> {
    const { hooks } = this;
    if (hooks?.beforeDelete && !(await hooks.beforeDelete(id))) return false;
    const removed = this.entries.delete(id);
    await hooks?.afterDelete?.(id, removed);
    return removed;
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

/**
 * One turn of an agent looks a prompt up in its knowledge and in its memory, and
 * then saves it. Each of them needs the vector of the same text, and embedding
 * services are paid by the call: so the last few vectors are kept.
 */
const KEPT = 8;
const byEmbedder = new WeakMap<object, Map<string, Promise<number[]>>>();

/** `embed(text)`, or its answer from a moment ago. `embedder` is what the vectors belong to. */
export function embedOnce(embedder: object, embed: (text: string) => Promise<number[]>, text: string, model = ''): Promise<number[]> {
  let recent = byEmbedder.get(embedder);
  if (!recent) byEmbedder.set(embedder, (recent = new Map()));
  const key = `${model}\n${text}`;
  let vector = recent.get(key);
  if (!vector) {
    const known = recent;
    vector = Promise.resolve().then(() => embed(text)); // also when it answers without a promise
    known.set(key, vector);
    if (known.size > KEPT) known.delete(known.keys().next().value!);
    const forget = () => { if (known.get(key) === vector) known.delete(key); };
    vector.then((numbers) => { if (!numbers?.length) forget(); }, forget);
  }
  return vector;
}
