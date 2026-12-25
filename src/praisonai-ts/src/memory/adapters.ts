/**
 * Memory adapter registry and factories.
 *
 * Port of `praisonaiagents/memory/adapters/registry.py`,
 * `memory/adapters/factories.py`, `memory/adapters/in_memory_adapter.py` and
 * the default registrations in `memory/adapters/__init__.py`.
 *
 * Backends:
 * - `in_memory` — {@link InMemoryAdapter}, ported.
 * - `chroma` — {@link ChromaMemory} over the existing
 *   `integrations/vector/chroma.ts::ChromaVectorStore` (HTTP client).
 * - `sqlite` — short and long term tables in SQLite files, readable by Python
 *   (`./sqlite-memory`, loaded on first use).
 * - `mongodb` — short and long term collections, through the optional
 *   `mongodb` package (`./mongodb-memory`, loaded on first use).
 * - `mem0`, `dakera` — registered so the names resolve, but their factories
 *   throw {@link BackendNotAvailableError} with an explanatory message.
 *
 * The registry treats that error like Python's `ImportError`, so
 * `getMemoryAdapter(name)` returns `null` for a backend whose driver is
 * missing, and preference lists fall through.
 *
 * Python's registrations happen at import time; here they run lazily inside
 * {@link getDefaultMemoryRegistry} so importing the module has no side
 * effects (issue #4390).
 *
 * `safe_mem0_search` from `factories.py` is not ported: it patches a
 * mem0-specific upstream bug and has nothing to wrap without mem0.
 */

import { AdapterRegistry, BackendNotAvailableError } from '../utils/adapter-registry';
import type { AdapterClass, AdapterFactory, AdapterKwargs } from '../utils/adapter-registry';
import { ChromaVectorStore } from '../integrations/vector/chroma';
import type { ChromaConfig } from '../integrations/vector/chroma';
import { DEFAULT_EMBEDDING_MODELS, embedderOptions, getDimensions, mergeSettings, settingsOf, vendorOf } from '../embeddings';
import type { EmbeddingOptions } from '../llm/embeddings';
import { createKeywordSearch } from '../search/keyword';
import { embedOnce } from './memory';
import { notYetHonoured } from '../utils/parity-notice';
import { builtinSqlite } from './learn/builtin-sqlite';

export type MaybePromise<T> = T | Promise<T>;

/** A stored memory entry as returned by search / list operations. */
export interface MemoryRecord {
  id: string;
  text: string;
  metadata: Record<string, unknown> | null;
  score?: number;
  type?: string;
  [key: string]: unknown;
}

/**
 * Minimal contract for memory implementations
 * (Python `memory/protocols.py::MemoryProtocol`). Methods may be sync or
 * async because network-backed adapters (Chroma) cannot be synchronous in
 * JavaScript.
 */
export interface MemoryProtocol {
  storeShortTerm(text: string, metadata?: Record<string, unknown> | null, kwargs?: AdapterKwargs): MaybePromise<string>;
  searchShortTerm(query: string, limit?: number, kwargs?: AdapterKwargs): MaybePromise<MemoryRecord[]>;
  storeLongTerm(text: string, metadata?: Record<string, unknown> | null, kwargs?: AdapterKwargs): MaybePromise<string>;
  searchLongTerm(query: string, limit?: number, kwargs?: AdapterKwargs): MaybePromise<MemoryRecord[]>;
  getAllMemories(kwargs?: AdapterKwargs): MaybePromise<MemoryRecord[]>;
  /** True when both tiers are one store, so an agent saves each message once. */
  readonly sharedTiers?: boolean;
  /** Reach the file or server, or throw. An agent calls it once, before its first turn. */
  connect?(): Promise<void>;
}

/** What the SQLite and MongoDB adapters offer besides {@link MemoryProtocol}. */
export interface ManagedMemory extends MemoryProtocol {
  /** Delete by id, in one tier or in both; true if something was removed. */
  deleteMemory(memoryId: string, tier?: string | null): Promise<boolean>;
  resetShortTerm(): Promise<void>;
  resetLongTerm(): Promise<void>;
  /** Let go of the file or connection. The next call opens it again. */
  close(): Promise<void>;
}

/** An adapter whose code and driver are loaded by its first call. */
class DeferredMemory implements ManagedMemory {
  private loaded?: Promise<ManagedMemory>;

  constructor(private readonly load: () => Promise<ManagedMemory>) {}

  private adapter(): Promise<ManagedMemory> {
    return (this.loaded ??= this.load());
  }

  async storeShortTerm(...args: Parameters<MemoryProtocol['storeShortTerm']>): Promise<string> { return (await this.adapter()).storeShortTerm(...args); }
  async searchShortTerm(...args: Parameters<MemoryProtocol['searchShortTerm']>): Promise<MemoryRecord[]> { return (await this.adapter()).searchShortTerm(...args); }
  async storeLongTerm(...args: Parameters<MemoryProtocol['storeLongTerm']>): Promise<string> { return (await this.adapter()).storeLongTerm(...args); }
  async searchLongTerm(...args: Parameters<MemoryProtocol['searchLongTerm']>): Promise<MemoryRecord[]> { return (await this.adapter()).searchLongTerm(...args); }
  async getAllMemories(kwargs?: AdapterKwargs): Promise<MemoryRecord[]> { return (await this.adapter()).getAllMemories(kwargs); }
  async deleteMemory(memoryId: string, tier?: string | null): Promise<boolean> { return (await this.adapter()).deleteMemory(memoryId, tier); }
  async resetShortTerm(): Promise<void> { return (await this.adapter()).resetShortTerm(); }
  async resetLongTerm(): Promise<void> { return (await this.adapter()).resetLongTerm(); }
  async connect(): Promise<void> { await (await this.adapter()).connect?.(); }
  async close(): Promise<void> { if (this.loaded) await (await this.loaded).close(); }
}

// ---------------------------------------------------------------------------
// Registry (Python `memory/adapters/registry.py`)
// ---------------------------------------------------------------------------

/**
 * Registry for memory adapters (Python `MemoryAdapterRegistry`).
 */
export class MemoryAdapterRegistry extends AdapterRegistry<MemoryProtocol> {
  constructor() {
    super('Memory');
  }
}

let _defaultRegistry: MemoryAdapterRegistry | null = null;

/** Register the core adapters and lazy factories (Python `memory/adapters/__init__.py`). */
function registerDefaultAdapters(registry: MemoryAdapterRegistry): void {
  registry.registerFactory('sqlite', createSqliteMemoryAdapter);
  registry.registerAdapter('in_memory', InMemoryAdapter);
  registry.registerFactory('mem0', createMem0MemoryAdapter);
  registry.registerFactory('chroma', createChromaMemoryAdapter);
  registry.registerFactory('mongodb', createMongodbMemoryAdapter);
  registry.registerFactory('dakera', createDakeraMemoryAdapter);
}

/** The default global registry, created (and populated) on first use (Python `get_default_memory_registry`). */
export function getDefaultMemoryRegistry(): MemoryAdapterRegistry {
  if (_defaultRegistry === null) {
    _defaultRegistry = new MemoryAdapterRegistry();
    registerDefaultAdapters(_defaultRegistry);
  }
  return _defaultRegistry;
}

/** TypeScript-only test helper: drop the default registry so it is rebuilt on next use. */
export function resetDefaultMemoryRegistry(): void {
  _defaultRegistry = null;
}

/** Register a memory adapter class (Python `register_memory_adapter`). */
export function registerMemoryAdapter(name: string, adapterClass: AdapterClass<MemoryProtocol>): void {
  getDefaultMemoryRegistry().registerAdapter(name, adapterClass);
}

/** Register a memory adapter factory function (Python `register_memory_factory`). */
export function registerMemoryFactory(name: string, factoryFunc: AdapterFactory<MemoryProtocol>): void {
  getDefaultMemoryRegistry().registerFactory(name, factoryFunc);
}

/** Memory adapter instance by name, or `null` (Python `get_memory_adapter`). */
export function getMemoryAdapter(name: string, kwargs: AdapterKwargs = {}): MemoryProtocol | null {
  return getDefaultMemoryRegistry().getAdapter(name, kwargs);
}

/** All registered memory adapter names, sorted (Python `list_memory_adapters`). */
export function listMemoryAdapters(): string[] {
  return getDefaultMemoryRegistry().listAdapters();
}

/** Canonical alias for {@link registerMemoryAdapter} (Python `add_memory_adapter`). */
export function addMemoryAdapter(name: string, adapterClass: AdapterClass<MemoryProtocol>): void {
  registerMemoryAdapter(name, adapterClass);
}

/** Canonical alias for {@link registerMemoryFactory} (Python `add_memory_factory`). */
export function addMemoryFactory(name: string, factoryFunc: AdapterFactory<MemoryProtocol>): void {
  registerMemoryFactory(name, factoryFunc);
}

/** True if an adapter or factory is registered under `name` (Python `has_memory_adapter`). */
export function hasMemoryAdapter(name: string): boolean {
  return getDefaultMemoryRegistry().isAvailable(name);
}

/**
 * Accepted spellings for a backend, mapped to the adapter that serves them
 * (Python `MEMORY_PROVIDER_ALIASES`).
 */
export const MEMORY_PROVIDER_ALIASES: Readonly<Record<string, string>> = Object.freeze({
  rag: 'chroma',
  chromadb: 'chroma',
  none: 'in_memory',
});

/** Adapter name for `name`, or `null` if nothing is registered under it (Python `resolve_memory_adapter_name`). */
export function resolveMemoryAdapterName(name: string): string | null {
  const candidate = Object.prototype.hasOwnProperty.call(MEMORY_PROVIDER_ALIASES, name)
    ? MEMORY_PROVIDER_ALIASES[name]
    : name;
  return hasMemoryAdapter(candidate) ? candidate : null;
}

/**
 * First available memory adapter from `preferences` (default
 * `["sqlite", "in_memory"]`), as `[name, instance]` or `null`
 * (Python `get_first_available_memory_adapter`).
 */
export function getFirstAvailableMemoryAdapter(
  preferences: string[] | null = null,
  kwargs: AdapterKwargs = {},
): [string, MemoryProtocol] | null {
  const prefs = preferences ?? ['sqlite', 'in_memory'];
  return getDefaultMemoryRegistry().getFirstAvailable(prefs, kwargs);
}

// ---------------------------------------------------------------------------
// In-memory adapter (Python `memory/adapters/in_memory_adapter.py`)
// ---------------------------------------------------------------------------

/**
 * Lightweight in-memory store for tests and development
 * (Python `InMemoryAdapter`). FIFO eviction above `maxSize` (default 10 000);
 * ids come from a monotonic counter so they never collide after eviction.
 */
export class InMemoryAdapter implements MemoryProtocol {
  private _data: MemoryRecord[] = [];
  private readonly _maxSize: number;
  private _nextId = 0;
  private readonly _words = {
    short: createKeywordSearch<{ id: string; content: string; record: MemoryRecord }>(true),
    long: createKeywordSearch<{ id: string; content: string; record: MemoryRecord }>(true),
  };

  constructor(kwargs: AdapterKwargs = {}) {
    const maxSize = kwargs.maxSize ?? kwargs.max_size;
    this._maxSize = typeof maxSize === 'number' ? maxSize : 10_000;
  }

  private _evictIfNeeded(): void {
    if (this._data.length > this._maxSize) {
      this._data = this._data.slice(this._data.length - this._maxSize);
    }
  }

  private _store(text: string, type: 'short' | 'long', metadata: Record<string, unknown> | null): string {
    const entry: MemoryRecord = { id: String(this._nextId), text, type, metadata };
    this._nextId += 1;
    this._data.push(entry);
    this._evictIfNeeded();
    return entry.id;
  }

  /** The entries with the query in them, in the order they were stored; else those that share its words, best first. */
  private _search(query: string, type: 'short' | 'long', limit: number): MemoryRecord[] {
    const needle = query.toLowerCase();
    const tier = this._data.filter((e) => e.type === type);
    const exact = tier.filter((e) => e.text.toLowerCase().includes(needle));
    if (exact.length > 0) return exact.slice(0, limit);
    const entries = tier.map((record) => ({ id: record.id, content: record.text, record }));
    return this._words[type].search(entries, query, limit).map(({ item, score }) => ({ ...item.record, score }));
  }

  storeShortTerm(text: string, metadata: Record<string, unknown> | null = null, kwargs: AdapterKwargs = {}): string {
    void kwargs;
    return this._store(text, 'short', metadata);
  }

  searchShortTerm(query: string, limit: number = 5, kwargs: AdapterKwargs = {}): MemoryRecord[] {
    void kwargs;
    return this._search(query, 'short', limit);
  }

  storeLongTerm(text: string, metadata: Record<string, unknown> | null = null, kwargs: AdapterKwargs = {}): string {
    void kwargs;
    return this._store(text, 'long', metadata);
  }

  searchLongTerm(query: string, limit: number = 5, kwargs: AdapterKwargs = {}): MemoryRecord[] {
    void kwargs;
    return this._search(query, 'long', limit);
  }

  /** Delete by id, optionally scoped to a tier (`"short"` | `"long"`); true if removed. */
  deleteMemory(memoryId: string, tier: string | null = null, kwargs: AdapterKwargs = {}): boolean {
    void kwargs;
    const before = this._data.length;
    this._data = this._data.filter((e) => !(e.id === String(memoryId) && (tier === null || e.type === tier)));
    return this._data.length < before;
  }

  resetShortTerm(): void {
    this._data = this._data.filter((e) => e.type !== 'short');
  }

  resetLongTerm(): void {
    this._data = this._data.filter((e) => e.type !== 'long');
  }

  /** Defensive copies of every entry. */
  getAllMemories(kwargs: AdapterKwargs = {}): MemoryRecord[] {
    void kwargs;
    return this._data.map((entry) => ({ ...entry }));
  }
}

// ---------------------------------------------------------------------------
// Factories (Python `memory/adapters/factories.py`)
// ---------------------------------------------------------------------------

/** Sanitize metadata for Chroma: keep primitives, stringify the rest, drop null/undefined (Python `sanitize_chroma_metadata`). */
export function sanitizeChromaMetadata(metadata: Record<string, unknown>): Record<string, string | number | boolean> {
  const sanitized: Record<string, string | number | boolean> = {};
  for (const [k, v] of Object.entries(metadata)) {
    if (v === null || v === undefined) continue;
    if (typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean') {
      sanitized[k] = v;
    } else {
      sanitized[k] = typeof v === 'object' ? JSON.stringify(v) : String(v);
    }
  }
  return sanitized;
}

/** Python `create_chroma_memory_adapter`: returns a {@link ChromaMemory}. */
export function createChromaMemoryAdapter(kwargs: AdapterKwargs = {}): MemoryProtocol {
  return new ChromaMemory(kwargs as ChromaMemoryConfig);
}

/** Python `create_mem0_memory_adapter`: mem0 has no TypeScript adapter yet. */
export function createMem0MemoryAdapter(kwargs: AdapterKwargs = {}): MemoryProtocol {
  void kwargs;
  throw new BackendNotAvailableError(
    'mem0',
    'The mem0 memory backend is not available in praisonai-ts: no TypeScript adapter has been ported. ' +
      'Use "chroma" or "in_memory", or register your own with registerMemoryFactory("mem0", ...).',
  );
}

/**
 * Python `create_mongodb_memory_adapter`: short and long term collections in MongoDB.
 * Needs the `mongodb` package, or a connected `client` in the settings.
 */
export function createMongodbMemoryAdapter(kwargs: AdapterKwargs = {}): MemoryProtocol {
  if (!kwargs.client && !kwargs.assumeInstalled && !isInstalled('mongodb')) {
    throw new BackendNotAvailableError(
      'mongodb',
      'The mongodb memory backend needs the "mongodb" package. Install it with: npm install mongodb. ' +
        'Or register your own with registerMemoryFactory("mongodb", ...).',
      'npm install mongodb',
    );
  }
  return new DeferredMemory(async () => new (await import('./mongodb-memory')).MongodbMemoryAdapter(kwargs));
}

/** Python `create_dakera_memory_adapter`: Dakera has no TypeScript adapter yet. */
export function createDakeraMemoryAdapter(kwargs: AdapterKwargs = {}): MemoryProtocol {
  void kwargs;
  throw new BackendNotAvailableError(
    'dakera',
    'The dakera memory backend is not available in praisonai-ts: no TypeScript adapter has been ported. ' +
      'Use "chroma" or "in_memory", or register your own with registerMemoryFactory("dakera", ...).',
  );
}

/** Python `SqliteMemoryAdapter`: short and long term tables in SQLite files (`shortDb`, `longDb`). */
export function createSqliteMemoryAdapter(kwargs: AdapterKwargs = {}): MemoryProtocol {
  if (!kwargs.assumeInstalled && !builtinSqlite() && !isInstalled('better-sqlite3')) {
    throw new BackendNotAvailableError(
      'sqlite',
      'The sqlite memory backend needs Node 22.13 or later, or the "better-sqlite3" package. ' +
        'Install it with: npm install better-sqlite3. Or register your own with registerMemoryAdapter("sqlite", ...).',
      'npm install better-sqlite3',
    );
  }
  return new DeferredMemory(async () => new (await import('./sqlite-memory')).SqliteMemoryAdapter(kwargs));
}

/**
 * Whether the app has an optional package, without loading it. Node's modules are
 * not imported here: an agent loads this file, and a webview must be able to.
 * Before Node 20.16 there is no telling, and the first call says what is missing.
 */
function isInstalled(packageName: string): boolean {
  const { getBuiltinModule, cwd, argv } = process as typeof process & { getBuiltinModule?: (name: string) => any };
  const createRequire = getBuiltinModule?.('module')?.createRequire;
  if (!createRequire) return true;
  return [`${cwd()}/index.js`, argv[1]].filter(Boolean).some((from) => {
    try {
      return Boolean(createRequire(from).resolve(packageName));
    } catch {
      return false;
    }
  });
}

// ---------------------------------------------------------------------------
// ChromaMemory (Python `factories.py::ChromaMemoryAdapter`)
// ---------------------------------------------------------------------------

/** Text → embedding vector. Defaults to `embeddings.embed(text, { model })`. */
export type MemoryEmbedder = (text: string, model: string) => MaybePromise<number[]>;

/** Configuration for {@link ChromaMemory}. Snake_case spellings from Python are accepted too. */
export interface ChromaMemoryConfig extends ChromaConfig {
  /** Python `rag_db_path`; accepted for parity — the TypeScript client talks HTTP, not a local directory. Run `chroma run --path <dir>` on it. */
  ragDbPath?: string;
  /** Collection (index) name. Default `"memory_store"`. */
  collectionName?: string;
  /** Embedding model. Default: that of `setEmbeddingConfig()`, else `"text-embedding-3-small"`. */
  embeddingModel?: string;
  /** Injectable vector store (defaults to a `ChromaVectorStore` built from `host`/`port`/`path`). */
  store?: ChromaVectorStore;
  /** Injectable embedder (defaults to the `embeddings` module). */
  embedder?: MemoryEmbedder;
  [key: string]: unknown;
}

/** The user whose memories are asked for (`userId`, or Python's `user_id`). */
export function userOf(kwargs: AdapterKwargs): string | undefined {
  const userId = kwargs.userId ?? kwargs.user_id;
  return userId === undefined || userId === null ? undefined : String(userId);
}

function userFilter(kwargs: AdapterKwargs): Record<string, string> | undefined {
  const userId = userOf(kwargs);
  return userId === undefined ? undefined : { user_id: userId };
}

// Not from zero: programs that share a store and save in the same millisecond must not overwrite each other.
let _idCounter = BigInt(Math.floor(Math.random() * 1_000_000));

/** Epoch-nanosecond-style id like Python's `str(time.time_ns())`, unique within a process. */
export function nextMemoryId(): string {
  _idCounter = (_idCounter + 1n) % 1_000_000n;
  return (BigInt(Date.now()) * 1_000_000n + _idCounter).toString();
}

/**
 * How a store with vectors embeds: `embedder` as a function, Python's
 * `embedder: { provider, config: { model } }`, an `embeddingProvider`, or a model name.
 * What it does not say comes from `setEmbeddingConfig()`.
 */
export function embeddingOf(config: Record<string, unknown>): { model: string; dimensions?: number; embed: MemoryEmbedder } {
  const { embedder, embeddingProvider } = config;
  const named = pick<string>(config, 'embeddingModel', 'embedding_model');
  const own: EmbeddingOptions = mergeSettings(typeof embedder === 'function' ? {} : embedderOptions(embedder), { model: named });
  const { provider: vendor, dimensions, ...settings } = settingsOf(own);
  const bare = settings.model ?? DEFAULT_EMBEDDING_MODELS[vendorOf({ provider: vendor }) ?? 'openai'] ?? DEFAULT_EMBEDDING_MODELS.openai;
  const model = vendor && vendor !== 'openai' && !bare.includes('/') ? `${vendor}/${bare}` : bare;
  if (typeof embedder === 'function') {
    const own = embedder as MemoryEmbedder;
    return { model, embed: (text, name) => embedOnce(own, async (one) => own(one, name), text, name) };
  }
  const provider = embeddingProvider as { embed?(text: string): Promise<number[]> } | undefined;
  if (typeof provider?.embed === 'function') return { model, embed: (text) => embedOnce(provider, (one) => provider.embed!(one), text) };
  // The real async embedder. The sync placeholder in ../embeddings once returned random vectors here.
  const kept = {};
  return {
    model,
    dimensions,
    embed: (text, name) => embedOnce(kept, async (one) => {
      const { embed } = await import('../llm/embeddings');
      return (await embed(one, settingsOf(mergeSettings(own, { model: name })))).embedding;
    }, text, name),
  };
}

export function pick<T>(config: Record<string, unknown>, camel: string, snake: string): T | undefined {
  return (config[camel] ?? config[snake]) as T | undefined;
}

/**
 * Memory adapter over Chroma (Python `ChromaMemoryAdapter`), implemented on
 * the existing {@link ChromaVectorStore}. Short-term and long-term tiers
 * share one collection, exactly as in Python.
 *
 * Also exposes `add` / `search` aliases for callers that only want a plain
 * vector memory.
 */
export class ChromaMemory implements MemoryProtocol {
  readonly collectionName: string;
  readonly embeddingModel: string;
  readonly store: ChromaVectorStore;
  /** Both tiers are one collection. */
  readonly sharedTiers = true;
  private readonly embedder: MemoryEmbedder;
  private readonly dimensions: number;
  private ready: Promise<void> | null = null;

  constructor(config: ChromaMemoryConfig = {}) {
    const ragDbPath = pick<string>(config, 'ragDbPath', 'rag_db_path');
    if (ragDbPath !== undefined) {
      notYetHonoured('ChromaMemory', 'ragDbPath', 'The TypeScript Chroma client is HTTP-only; configure host/port/path instead.');
    }
    this.collectionName = pick<string>(config, 'collectionName', 'collection_name') ?? 'memory_store';
    const { model, dimensions, embed } = embeddingOf(config);
    this.embeddingModel = model;
    this.dimensions = dimensions ?? getDimensions(model);
    const { host, port, path, tenant, database, apiKey, fetchImpl } = config;
    this.store = config.store ?? new ChromaVectorStore({ host, port, path, tenant, database, apiKey, fetchImpl });
    this.embedder = embed;
  }

  /** Reach the server and make the collection when it is not there. */
  connect(): Promise<void> {
    return this.ensureCollection();
  }

  /** Get-or-create the collection once (Python `get_collection` / `create_collection`). */
  private ensureCollection(): Promise<void> {
    if (this.ready === null) {
      this.ready = (async () => {
        try {
          await this.store.describeIndex(this.collectionName);
        } catch {
          await this.store.createIndex({
            indexName: this.collectionName,
            dimension: this.dimensions,
            metric: 'cosine',
          });
        }
      })().catch((err) => {
        this.ready = null;
        throw err;
      });
    }
    return this.ready;
  }

  private async embedText(text: string, kwargs: AdapterKwargs): Promise<number[]> {
    const model = (kwargs.embeddingModel ?? kwargs.embedding_model ?? this.embeddingModel) as string;
    const vector = await this.embedder(text, model);
    return Array.isArray(vector) ? vector : [];
  }

  storeShortTerm(text: string, metadata: Record<string, unknown> | null = null, kwargs: AdapterKwargs = {}): Promise<string> {
    return this.storeLongTerm(text, metadata, kwargs);
  }

  searchShortTerm(query: string, limit: number = 5, kwargs: AdapterKwargs = {}): Promise<MemoryRecord[]> {
    return this.searchLongTerm(query, limit, kwargs);
  }

  /** Store text with its embedding; resolves to the new id (Python `store_long_term`). */
  async storeLongTerm(text: string, metadata: Record<string, unknown> | null = null, kwargs: AdapterKwargs = {}): Promise<string> {
    const vector = await this.embedText(text, kwargs);
    if (vector.length === 0) {
      throw new Error('Failed to generate embedding for text');
    }
    await this.ensureCollection();
    const id = nextMemoryId();
    await this.store.upsert({
      indexName: this.collectionName,
      vectors: [{ id, vector, content: text, metadata: sanitizeChromaMetadata(metadata ?? {}) }],
    });
    return id;
  }

  /** Vector-similarity search (Python `search_long_term`). */
  async searchLongTerm(query: string, limit: number = 5, kwargs: AdapterKwargs = {}): Promise<MemoryRecord[]> {
    const vector = await this.embedText(query, kwargs);
    if (vector.length === 0) return [];
    await this.ensureCollection();
    const filter = userFilter(kwargs);
    const results = await this.store.query({ indexName: this.collectionName, vector, topK: limit, ...(filter && { filter }) });
    return results.map((r) => ({
      id: r.id,
      text: r.content ?? '',
      metadata: r.metadata ?? {},
      score: r.score,
    }));
  }

  /** Alias for {@link storeLongTerm}. */
  add(text: string, metadata: Record<string, unknown> | null = null, kwargs: AdapterKwargs = {}): Promise<string> {
    return this.storeLongTerm(text, metadata, kwargs);
  }

  /** Alias for {@link searchLongTerm}. */
  search(query: string, limit: number = 5, kwargs: AdapterKwargs = {}): Promise<MemoryRecord[]> {
    return this.searchLongTerm(query, limit, kwargs);
  }

  /** Every stored memory (Python `get_all_memories`). */
  async getAllMemories(kwargs: AdapterKwargs = {}): Promise<MemoryRecord[]> {
    await this.ensureCollection();
    const all = await this.store.list({ indexName: this.collectionName, filter: userFilter(kwargs), limit: Infinity });
    return all.map(({ id, content, metadata }) => ({ id, text: content ?? '', metadata: metadata ?? {}, type: 'long_term' }));
  }

  /** Drop and recreate the collection (Python `_reset_collection`). */
  private async resetCollection(): Promise<void> {
    try {
      await this.store.deleteIndex(this.collectionName);
    } catch {
      // Collection may not exist yet; recreate regardless.
    }
    this.ready = null;
    await this.ensureCollection();
  }

  resetShortTerm(): Promise<void> {
    return this.resetCollection();
  }

  resetLongTerm(): Promise<void> {
    return this.resetCollection();
  }

  /** No persistent client to close for the HTTP store (Python `close`). */
  close(): void {
    this.ready = null;
  }
}
