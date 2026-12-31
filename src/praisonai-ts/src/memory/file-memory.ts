/**
 * File-based Memory Storage
 * Persistent memory using JSONL files. One FileMemory does its writes one after
 * the other. There is no lock between two of them, or two processes, on one file.
 */

import { embedOnce, MemoryEntry, MemoryConfig, SearchResult, EmbeddingProvider } from './memory';
import type { EntrySearch } from '../search/entries';

export interface FileMemoryConfig extends Omit<MemoryConfig, 'hooks'> {
  filePath: string;
  compactionThreshold?: number;
  autoCompact?: boolean;
}

export interface FileMemoryEntry extends MemoryEntry {
  deleted?: boolean;
}

/**
 * FileMemory - Append-only JSONL storage with compaction
 */
export class FileMemory {
  private filePath: string;
  private entries: Map<string, FileMemoryEntry> = new Map();
  private maxEntries: number;
  private saveEvictions: boolean;
  private embeddingProvider?: EmbeddingProvider;
  /** Loaded and filled on the first search. */
  private finder?: EntrySearch<FileMemoryEntry>;
  private compactionThreshold: number;
  private autoCompact: boolean;
  private initialized: boolean = false;
  private initPromise?: Promise<void>;
  private writeQueue: Promise<void> = Promise.resolve();
  private appendNeedsSeparator: boolean = false;
  private folderMade: boolean = false;
  /** Numbers add(), update(), clear() and fromJSON() in the order they were asked for. */
  private asked = 0;
  /** The number of the newest clear() or fromJSON() that was carried out. */
  private replacedAt = 0;
  /** The last update() of each entry whose embedding is being made or saved. */
  private updating: Map<string, { turn: number; saved: Promise<unknown> }> = new Map();

  constructor(config: FileMemoryConfig) {
    this.filePath = config.filePath;
    this.maxEntries = config.maxEntries ?? 10000;
    // The default limit only hides entries: never delete from the file unasked.
    this.saveEvictions = config.maxEntries !== undefined;
    if (this.maxEntries < 0) {
      throw new RangeError('maxEntries must be non-negative');
    }
    this.embeddingProvider = config.embeddingProvider;
    this.compactionThreshold = config.compactionThreshold ?? 1000;
    this.autoCompact = config.autoCompact ?? true;
  }

  /**
   * Initialize and load existing entries
   */
  async initialize(): Promise<void> {
    if (this.initialized) return;
    // Cache the in-flight initialization so concurrent callers await the same
    // work. The promise stays pending through any threshold-triggered
    // compaction, so add()/delete() cannot append before the rewrite finishes.
    if (!this.initPromise) {
      this.initPromise = this.doInitialize().catch((error) => {
        // Reset so a later caller can retry after a transient filesystem error.
        this.initialized = false;
        this.initPromise = undefined;
        throw error;
      });
    }
    return this.initPromise;
  }

  private async doInitialize(): Promise<void> {
    // A retry must rebuild from the current log, not a failed attempt's snapshot.
    const log = await this.readLog();
    this.entries = log?.entries ?? new Map();
    // A previous instance may have left a record without its final newline.
    this.appendNeedsSeparator = log?.unfinished ?? false;

    // Keep concurrent callers waiting until the automatic rewrite finishes.
    if (log && this.autoCompact && log.deletedCount > this.compactionThreshold) {
      await this.writeCompactedFile(log.entries, log.unreadable);
    }
    this.initialized = true;
  }

  /** What the file holds, or `undefined` when there is none. Any other error is thrown: it does not mean that nothing was saved. */
  private async readLog(): Promise<{
    entries: Map<string, FileMemoryEntry>; deletedCount: number; unreadable: string[]; unfinished: boolean;
  } | undefined> {
    const fs = await import('fs/promises');
    let content: string;
    try {
      content = await fs.readFile(this.filePath, 'utf-8');
    } catch (error: any) {
      if (error.code === 'ENOENT') return undefined;
      throw error;
    }
    const entries = new Map<string, FileMemoryEntry>();
    const unreadable: string[] = [];
    let deletedCount = 0;
    for (const line of content.trim().split('\n').filter(Boolean)) {
      try {
        const entry: FileMemoryEntry = JSON.parse(line);
        if (entry.deleted) {
          entries.delete(entry.id);
          deletedCount++;
        } else {
          entries.set(entry.id, entry);
        }
      } catch {
        unreadable.push(line);
      }
    }
    return { entries, deletedCount, unreadable, unfinished: content.length > 0 && !content.endsWith('\n') };
  }

  /**
   * Add a memory entry. A clear() or fromJSON() asked for while it is being
   * embedded wins: the entry is returned but not stored.
   */
  async add(
    content: string,
    role: 'user' | 'assistant' | 'system',
    metadata?: Record<string, any>
  ): Promise<MemoryEntry> {
    await this.initialize();
    const turn = ++this.asked;

    const id = this.generateId();
    const entry: FileMemoryEntry = {
      id,
      content,
      role,
      timestamp: Date.now(),
      metadata
    };

    const provider = this.embeddingProvider;
    if (provider) entry.embedding = await embedOnce(provider, (text) => provider.embed(text), content);

    // Memory changes only after the write, so a failed one leaves both as they were.
    return this.inTurn(async () => {
      // A clear() or fromJSON() asked for later ran while this one was embedded
      if (this.replacedAt > turn) return entry;
      const active = [...this.activeEntries(), entry];
      const evicted = active.slice(0, Math.max(0, Math.ceil(active.length - this.maxEntries)));
      const saved = this.saveEvictions ? evicted.map(({ id }) => ({ id, deleted: true }) as FileMemoryEntry) : [];
      await this.appendEntries([entry, ...saved]);

      this.entries.set(id, entry);
      this.index.clear(); // indexSearch() builds it again, with this entry
      for (const old of evicted) {
        if (this.saveEvictions) old.deleted = true;
        else this.entries.delete(old.id); // Only hidden: it stays in the file
        this.updating.delete(old.id); // No read of it waits for an update()
      }
      return entry;
    });
  }

  /**
   * Get a memory entry by ID. Waits for an update() of it that is still being
   * embedded, as getVersions() does.
   */
  async get(id: string): Promise<MemoryEntry | undefined> {
    await this.settled(id);
    const entry = this.entries.get(id);
    return entry && !entry.deleted ? entry : undefined;
  }

  /**
   * Get all entries
   */
  async getAll(): Promise<MemoryEntry[]> {
    await this.settled();
    return this.activeEntries()
      .sort((a, b) => a.timestamp - b.timestamp);
  }

  /**
   * Get recent entries
   */
  async getRecent(count: number): Promise<MemoryEntry[]> {
    const all = await this.getAll();
    if (count === 0) return [];
    return all.slice(-count);
  }

  /**
   * The entries that answer `query` best, best first: by meaning with an
   * embedding provider, by the words of the query without one.
   */
  async search(query: string, limit: number = 5): Promise<SearchResult[]> {
    await this.settled();
    const active = () => this.activeEntries();
    this.finder ??= new (await import('../search/entries')).EntrySearch<FileMemoryEntry>({ embedder: this.embeddingProvider, newestFirst: true });
    const hits = await this.finder.search(active, query, limit);
    return hits.map(({ item, score }) => ({ entry: item, score }));
  }

  /**
   * Delete a memory entry (soft delete)
   */
  async delete(id: string): Promise<boolean> {
    await this.initialize();

    return this.inTurn(async () => {
      const entry = this.entries.get(id);
      if (!entry || entry.deleted) return false;

      await this.appendEntries([{ id, deleted: true } as FileMemoryEntry]);
      entry.deleted = true;
      this.updating.delete(id); // An update() still being embedded changes nothing now
      return true;
    });
  }

  /**
   * Clear all memory
   */
  async clear(): Promise<void> {
    await this.initialize();
    const turn = ++this.asked;

    await this.inTurn(async () => {
      const fs = await import('fs/promises');
      await this.makeFolder();
      await fs.writeFile(this.filePath, '');
      this.appendNeedsSeparator = false;
      this.entries.clear();
      this.replacedAll(turn);
    });
  }

  /**
   * Compact the file by removing deleted entries. What other instances added to
   * it, and lines that cannot be read, stay.
   */
  async compact(): Promise<void> {
    await this.initialize();
    await this.inTurn(async () => {
      const log = await this.readLog();
      await this.writeCompactedFile(log?.entries ?? this.entries, log?.unreadable);
      this.appendNeedsSeparator = false;
    });
  }

  /**
   * Rewrite the log with only active entries. Does not call initialize(), so it
   * is safe to invoke from within the initialization flow without recursing.
   */
  private async writeCompactedFile(entries: Map<string, FileMemoryEntry>, unreadable: string[] = []): Promise<void> {
    const fs = await import('fs/promises');
    const lines = [...unreadable, ...Array.from(entries.values()).filter(e => !e.deleted).map(e => JSON.stringify(e))];
    const content = lines.map(line => line + '\n').join('');

    // Write to temp file first, then rename (atomic)
    const tempPath = `${this.filePath}.tmp`;
    await fs.writeFile(tempPath, content);
    await fs.rename(tempPath, this.filePath);
  }

  /**
   * Get memory size
   */
  get size(): number {
    return this.activeEntries().length;
  }

  /**
   * Export memory to JSON
   */
  async toJSON(): Promise<MemoryEntry[]> {
    return this.getAll();
  }

  /**
   * Import memory from JSON
   */
  async fromJSON(entries: MemoryEntry[]): Promise<void> {
    await this.initialize();
    const turn = ++this.asked;
    const imported = new Map(entries.map(entry => [entry.id, entry as FileMemoryEntry]));
    await this.inTurn(async () => {
      // One rename replaces the old file, so a failure leaves it as it was.
      await this.makeFolder();
      await this.writeCompactedFile(imported);
      this.appendNeedsSeparator = false;
      this.entries = imported;
      this.replacedAll(turn);
    });
  }

  /**
   * Build context string from recent memory
   */
  async buildContext(count?: number): Promise<string> {
    const entries = count !== undefined ? await this.getRecent(count) : await this.getAll();
    return entries
      .map(e => `${e.role}: ${e.content}`)
      .join('\n');
  }

  /** After clear() or fromJSON(): no read waits for an update() asked for before. */
  private replacedAll(turn: number): void {
    this.replacedAt = turn;
    this.index.clear(); // It lists the entries that were there before
    this.updating.forEach((pending, id) => {
      if (pending.turn < turn) this.updating.delete(id);
    });
  }

  /** Only inside inTurn(). */
  private async appendEntries(entries: FileMemoryEntry[]): Promise<void> {
    const lines = entries.map(e => JSON.stringify(e) + '\n').join('');
    const fs = await import('fs/promises');
    // A failed append may have left an unfinished JSONL line.
    const separator = this.appendNeedsSeparator ? '\n' : '';
    this.appendNeedsSeparator = true;
    await this.makeFolder();
    await fs.appendFile(this.filePath, separator + lines);
    this.appendNeedsSeparator = false;
  }

  /**
   * Run one write after those asked for before it. An error goes to its caller
   * and does not block later writes. A job must not call inTurn() or settled().
   */
  private async inTurn<T>(work: () => Promise<T>): Promise<T> {
    const write = this.writeQueue.then(work);
    this.writeQueue = write.then(() => {}, () => {});
    return write;
  }

  /**
   * For reading: loaded, and with every write that has reached the queue. An
   * add() or update() that is still being embedded has not, so that a slow
   * request does not hold up reads; only a read of the entry `id` waits for it.
   */
  private async settled(id?: string): Promise<void> {
    await this.initialize();
    if (id !== undefined) await this.updating.get(id)?.saved.catch(() => {});
    await this.writeQueue;
  }

  private activeEntries(): FileMemoryEntry[] {
    return Array.from(this.entries.values()).filter(e => !e.deleted);
  }

  /** A path in a folder that is not there yet is fine, as for a database file. */
  private async makeFolder(): Promise<void> {
    if (this.folderMade) return;
    const [fs, path] = await Promise.all([import('fs/promises'), import('path')]);
    await fs.mkdir(path.dirname(this.filePath), { recursive: true });
    this.folderMade = true;
  }

  private generateId(): string {
    return `fmem_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
  }

  // ============================================================================
  // VERSIONING SUPPORT (Phase 3.4)
  // ============================================================================

  private versions: Map<string, MemoryEntry[]> = new Map();

  /**
   * Get version history for an entry
   */
  async getVersions(id: string): Promise<MemoryEntry[]> {
    await this.settled(id);
    return this.versions.get(id) ?? [];
  }

  /**
   * Update entry with versioning
   */
  async update(id: string, content: string, metadata?: Record<string, any>): Promise<MemoryEntry | null> {
    await this.initialize();

    const known = this.entries.get(id);
    if (!known || known.deleted) return null;
    const turn = ++this.asked;
    const { replacedAt } = this;
    const timestamp = Date.now();

    const save = (embedding?: number[]) => this.inTurn(async () => {
      // Other writes came first. An entry that the default limit has hidden is
      // still in the file and is changed there; one that is deleted stays deleted,
      // and a clear() or fromJSON() asked for later is not written over.
      if (this.replacedAt > turn) return null;
      const existing = this.entries.get(id) ?? (replacedAt === this.replacedAt ? known : undefined);
      if (!existing || existing.deleted) return null;

      const changed: FileMemoryEntry = { ...existing, content, timestamp };
      if (metadata) changed.metadata = { ...existing.metadata, ...metadata };
      if (embedding) changed.embedding = embedding;
      await this.appendEntries([changed]);

      // Keep the version that was there before
      if (!this.versions.has(id)) this.versions.set(id, []);
      this.versions.get(id)!.push({ ...existing });
      this.index.clear(); // It may hold the old words; indexSearch() builds it again
      return Object.assign(existing, changed);
    });

    const provider = this.embeddingProvider;
    if (!provider) return save();

    // Embedded outside the queue, so that a slow request does not hold up other
    // writes. Updates of one entry are still saved in the order they were asked for.
    const embedding = (async () => provider.embed(content))();
    embedding.catch(() => {}); // Reported below, also when an earlier update is still running
    const earlier = this.updating.get(id)?.saved;
    const saved = (async () => {
      await earlier?.catch(() => {});
      return save(await embedding);
    })();
    this.updating.set(id, { turn, saved });
    try {
      return await saved;
    } finally {
      if (this.updating.get(id)?.saved === saved) this.updating.delete(id);
    }
  }

  /**
   * Restore to a specific version
   */
  async restore(id: string, versionIndex: number): Promise<MemoryEntry | null> {
    const versions = await this.getVersions(id);
    if (versionIndex < 0 || versionIndex >= versions.length) return null;

    const version = versions[versionIndex];
    return this.update(id, version.content, version.metadata);
  }

  // ============================================================================
  // ENHANCED SEARCH/QUERY (Phase 3.4)
  // ============================================================================

  /**
   * Query with filters
   */
  async query(options: {
    role?: 'user' | 'assistant' | 'system';
    since?: number;
    until?: number;
    metadata?: Record<string, any>;
    limit?: number;
  }): Promise<MemoryEntry[]> {
    await this.settled();

    let results = this.activeEntries();

    if (options.role) {
      results = results.filter(e => e.role === options.role);
    }

    if (options.since) {
      results = results.filter(e => e.timestamp >= options.since!);
    }

    if (options.until) {
      results = results.filter(e => e.timestamp <= options.until!);
    }

    if (options.metadata) {
      results = results.filter(e => {
        if (!e.metadata) return false;
        for (const [key, value] of Object.entries(options.metadata!)) {
          if (e.metadata[key] !== value) return false;
        }
        return true;
      });
    }

    results.sort((a, b) => b.timestamp - a.timestamp);

    if (options.limit) {
      results = results.slice(0, options.limit);
    }

    return results;
  }

  /**
   * Full-text search with ranking
   */
  async searchText(query: string, options?: { limit?: number; fuzzy?: boolean }): Promise<SearchResult[]> {
    await this.settled();

    const limit = options?.limit ?? 10;
    const queryLower = query.toLowerCase();
    const queryWords = queryLower.split(/\s+/).filter(Boolean);
    const results: SearchResult[] = [];

    for (const entry of this.entries.values()) {
      if (entry.deleted) continue;

      const contentLower = entry.content.toLowerCase();
      let score = 0;

      // Exact phrase match (highest score)
      if (contentLower.includes(queryLower)) {
        score += 0.5;
      }

      // Word matches
      for (const word of queryWords) {
        if (contentLower.includes(word)) {
          score += 0.1;
        }
      }

      if (score > 0) {
        results.push({ entry, score: Math.min(score, 1) });
      }
    }

    return results
      .sort((a, b) => b.score - a.score)
      .slice(0, limit);
  }

  // ============================================================================
  // FILE-BASED INDEXING (Phase 3.4)
  // ============================================================================

  private index: Map<string, Set<string>> = new Map();

  /**
   * Build search index
   */
  async buildIndex(): Promise<void> {
    await this.settled();
    this.index.clear();

    for (const entry of this.entries.values()) {
      if (entry.deleted) continue;
      this.indexEntry(entry);
    }
  }

  /**
   * Index single entry
   */
  private indexEntry(entry: MemoryEntry): void {
    const words = entry.content.toLowerCase().split(/\s+/).filter(w => w.length > 2);
    for (const word of words) {
      if (!this.index.has(word)) {
        this.index.set(word, new Set());
      }
      this.index.get(word)!.add(entry.id);
    }
  }

  /**
   * Search using index
   */
  async indexSearch(query: string, limit: number = 10): Promise<MemoryEntry[]> {
    await this.settled();

    if (this.index.size === 0) {
      await this.buildIndex();
    }

    const queryWords = query.toLowerCase().split(/\s+/).filter(w => w.length > 2);
    const idScores = new Map<string, number>();

    for (const word of queryWords) {
      const ids = this.index.get(word);
      if (ids) {
        for (const id of ids) {
          idScores.set(id, (idScores.get(id) ?? 0) + 1);
        }
      }
    }

    return Array.from(idScores.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, limit)
      .map(([id]) => this.entries.get(id)!)
      .filter(e => e && !e.deleted);
  }

  /**
   * Get stats
   */
  getStats(): { entryCount: number; deletedCount: number; indexSize: number; versionedEntries: number } {
    const entries = Array.from(this.entries.values());
    return {
      entryCount: entries.filter(e => !e.deleted).length,
      deletedCount: entries.filter(e => e.deleted).length,
      indexSize: this.index.size,
      versionedEntries: this.versions.size,
    };
  }
}

/**
 * Create a file-based memory instance
 */
export function createFileMemory(config: FileMemoryConfig): FileMemory {
  return new FileMemory(config);
}
