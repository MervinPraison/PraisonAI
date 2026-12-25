/**
 * Where `Knowledge` can keep its documents besides the memory of the program,
 * and the registry of those places.
 *
 * Port of `praisonaiagents/knowledge/adapters`. Built in: `sqlite` (one file,
 * no server; the same table as Python's), `chroma`, `qdrant`, `pinecone` and
 * `weaviate`. Anything else can be added with `registerKnowledgeFactory()`.
 */
import { createHash } from 'crypto';
import * as fs from 'fs';
import * as path from 'path';

import { BaseVectorStore } from '../integrations/vector/base';
import { ChromaVectorStore } from '../integrations/vector/chroma';
import { PineconeVectorStore } from '../integrations/vector/pinecone';
import { QdrantVectorStore } from '../integrations/vector/qdrant';
import { WeaviateVectorStore } from '../integrations/vector/weaviate';
import type { SqliteConnection } from '../db/sqlite-adapter';
import { AdapterCreationError, AdapterRegistry, type AdapterClass, type AdapterFactory } from '../utils/adapter-registry';
import { embedOnce } from '../memory/memory';
import { randomUUID } from '../utils/uuid';
import { KnowledgeBase, type Document, type EmbeddingProvider } from './rag';
import {
  createAddResult,
  createSearchResult,
  createSearchResultItem,
  DEFAULT_GET_ALL_LIMIT,
  DEFAULT_SEARCH_LIMIT,
  type AddResult,
  type KnowledgeAddOptions,
  type KnowledgeGetAllOptions,
  type KnowledgeScope,
  type KnowledgeSearchOptions,
  type KnowledgeStoreProtocol,
  type SearchResult,
  type SearchResultItem,
} from './protocols';

/** A place for documents. `addMany` is optional; without it texts are added one by one. */
export interface KnowledgeAdapter extends KnowledgeStoreProtocol {
  addMany?(texts: string[], options?: KnowledgeAddOptions): Promise<string[]>;
}

// ------------------------------------------------------------------- documents

/** Scope keys stored on each document's metadata. */
const SCOPE_KEYS: Array<[keyof KnowledgeScope, string]> = [
  ['userId', 'user_id'],
  ['agentId', 'agent_id'],
  ['runId', 'run_id'],
];

function scopeOf(options: KnowledgeScope & { filters?: Record<string, any> | null }): Record<string, any> {
  const filter: Record<string, any> = { ...(options.filters ?? {}) };
  for (const [option, key] of SCOPE_KEYS) {
    if (options[option] !== null && options[option] !== undefined) filter[key] = options[option];
  }
  return filter;
}

function matches(metadata: Record<string, any> | undefined, filter: Record<string, any>): boolean {
  return Object.entries(filter).every(([key, value]) => metadata?.[key] === value);
}

function itemOf(doc: { id: string; content?: string; metadata?: Record<string, any> }, score: number): SearchResultItem {
  const metadata = doc.metadata ?? {};
  return createSearchResultItem({
    id: doc.id, text: doc.content ?? '', score, metadata,
    source: metadata.source, filename: metadata.filename, createdAt: metadata.created_at, updatedAt: metadata.updated_at,
  });
}

/** The same text with the same settings has the same id: a program that adds its documents at each start adds them once. */
function idOf(content: string, metadata: Record<string, any>): string {
  const hash = createHash('sha256').update(JSON.stringify([content, metadata])).digest('hex');
  return hash.replace(/^(.{8})(.{4}).(.{3}).(.{3})(.{12}).*$/, '$1-$2-8$3-8$4-$5');
}

/** What both kinds of store share: documents go in and out, and the scope is part of the metadata. */
abstract class DocumentAdapter implements KnowledgeAdapter {
  protected abstract put(docs: Document[]): Promise<void>;
  protected abstract find(query: string, limit: number, filter: Record<string, any>): Promise<SearchResultItem[]>;
  protected abstract read(filter: Record<string, any>, limit: number, ids?: string[]): Promise<Array<Omit<Document, 'embedding'>>>;
  protected abstract remove(ids: string[]): Promise<void>;

  async addMany(texts: string[], options: KnowledgeAddOptions = {}): Promise<string[]> {
    const now = new Date().toISOString();
    const own: Record<string, any> = { ...(options.metadata ?? {}), ...scopeOf({ ...options, filters: null }) };
    // `index()` replaces the texts of a file itself, the new ones first.
    const known = own.index_path === undefined;
    const ids = texts.map((content) => (known ? idOf(content, own) : randomUUID()));
    const held = new Map((known && ids.length > 0 ? await this.read({}, ids.length, [...new Set(ids)]) : []).map((doc) => [doc.id, doc.content]));
    const docs = new Map<string, Document>();
    texts.forEach((content, i) => {
      if (held.get(ids[i]) === content) return;
      if (held.has(ids[i])) ids[i] = randomUUID(); // the stored one was changed with `update()`
      docs.set(ids[i], { id: ids[i], content, metadata: { ...own, created_at: now, updated_at: now } });
    });
    if (docs.size > 0) await this.put([...docs.values()]);
    return ids;
  }

  async add(content: any, options: KnowledgeAddOptions = {}): Promise<AddResult> {
    const [id] = await this.addMany([String(content)], options);
    return createAddResult({ id });
  }

  async search(query: string, options: KnowledgeSearchOptions = {}): Promise<SearchResult> {
    const results = await this.find(query, options.limit ?? DEFAULT_SEARCH_LIMIT, scopeOf(options));
    return createSearchResult({ results, query, totalCount: results.length });
  }

  async get(id: string): Promise<SearchResultItem | null> {
    const [doc] = await this.read({}, 1, [id]);
    return doc ? itemOf(doc, 1.0) : null;
  }

  async getAll(options: KnowledgeGetAllOptions = {}): Promise<SearchResult> {
    const filter = scopeOf(options);
    const results = (await this.read(filter, options.limit ?? DEFAULT_GET_ALL_LIMIT)).map((doc) => itemOf(doc, 1.0));
    return createSearchResult({ results, totalCount: results.length });
  }

  async update(id: string, content: any): Promise<AddResult> {
    const [doc] = await this.read({}, 1, [id]);
    if (!doc) return createAddResult({ id, success: false, message: `Memory ${id} not found` });
    await this.put([{ id, content: String(content), metadata: { ...doc.metadata, updated_at: new Date().toISOString() } }]);
    return createAddResult({ id });
  }

  async delete(id: string): Promise<boolean> {
    if ((await this.read({}, 1, [id])).length === 0) return false;
    await this.remove([id]);
    return true;
  }

  /** The documents are deleted one by one, never the collection: it may be set up by hand. */
  async deleteAll(options: KnowledgeScope = {}): Promise<boolean> {
    const ids = (await this.read(scopeOf(options), Infinity)).map((doc) => doc.id);
    if (ids.length > 0) await this.remove(ids);
    return true;
  }
}

// ------------------------------------------------------------ vector databases

/** Keeps documents and their vectors in a vector database; every search is made there. */
export class VectorStoreAdapter extends DocumentAdapter {
  private ready?: Promise<void>;

  constructor(
    readonly vectorStore: BaseVectorStore,
    readonly collectionName: string,
    private readonly embedder: EmbeddingProvider,
  ) {
    super();
  }

  /** The collection is made by the first document, whose vector says how long vectors are. */
  private ensureIndex(dimension: number): Promise<void> {
    this.ready ??= this.openIndex(dimension).catch((error) => {
      this.ready = undefined;
      throw error;
    });
    return this.ready;
  }

  private async openIndex(dimension: number): Promise<void> {
    const indexName = this.collectionName;
    if (!(await this.vectorStore.hasIndex(indexName))) {
      try {
        await this.vectorStore.createIndex({ indexName, dimension, metric: 'cosine' });
      } catch (error) {
        if (!(await this.vectorStore.hasIndex(indexName))) throw error; // not made by another program meanwhile
      }
      return;
    }
    const existing = await this.vectorStore.describeIndex(indexName);
    if (existing.dimension && existing.dimension !== dimension) {
      throw new Error(
        `The collection "${indexName}" holds vectors of ${existing.dimension} numbers, but the embedding model gives ` +
        `${dimension}. Use the model it was filled with, or another collection_name.`,
      );
    }
  }

  protected async put(docs: Document[]): Promise<void> {
    const vectors = await this.embedder.embedBatch(docs.map((doc) => doc.content));
    if (vectors.length !== docs.length) throw new Error(`Expected ${docs.length} embeddings, received ${vectors.length}`);
    await this.ensureIndex(vectors[0].length);
    await this.vectorStore.upsert({
      indexName: this.collectionName,
      vectors: docs.map((doc, i) => ({ id: doc.id, vector: vectors[i], content: doc.content, metadata: doc.metadata })),
    });
  }

  /** Reading before anything was stored finds nothing. */
  private async exists(): Promise<boolean> {
    return this.ready !== undefined || this.vectorStore.hasIndex(this.collectionName);
  }

  protected async find(query: string, limit: number, filter: Record<string, any>): Promise<SearchResultItem[]> {
    if (!(await this.exists())) return [];
    const found = await this.vectorStore.query({
      indexName: this.collectionName, vector: await embedOnce(this.embedder, (text) => this.embedder.embed(text), query), topK: limit,
      filter: Object.keys(filter).length > 0 ? filter : undefined, includeMetadata: true,
    });
    return found.map((hit) => itemOf(hit, hit.score));
  }

  protected async read(filter: Record<string, any>, limit: number, ids?: string[]): Promise<Array<Omit<Document, 'embedding'>>> {
    if (!(await this.exists())) return [];
    const docs = await this.vectorStore.list({
      indexName: this.collectionName, ids, limit, filter: Object.keys(filter).length > 0 ? filter : undefined,
    });
    return docs.map((doc) => ({ ...doc, content: doc.content ?? '' }));
  }

  protected async remove(ids: string[]): Promise<void> {
    await this.vectorStore.delete({ indexName: this.collectionName, ids });
  }
}

// --------------------------------------------------------------------- one file

const packVector = (vector?: number[]): string | null =>
  vector ? Buffer.from(new Float32Array(vector).buffer).toString('base64') : null;

function unpackVector(text: string | null): number[] | undefined {
  if (!text) return undefined;
  const bytes = Uint8Array.from(Buffer.from(text, 'base64'));
  return Array.from(new Float32Array(bytes.buffer));
}

/**
 * Keeps documents in one SQLite file, in the table Python's adapter uses. A
 * search ranks them as an in-memory store does: by meaning with an embedding
 * provider (the vectors are saved too), by words without one.
 */
export class SqliteKnowledgeAdapter extends DocumentAdapter {
  private db?: Promise<SqliteConnection>;
  /** The documents of the file, read again after another program changed it. */
  private readonly documents: KnowledgeBase;
  private version = -1;

  constructor(readonly dbPath: string, embedder?: EmbeddingProvider) {
    super();
    this.documents = new KnowledgeBase({ embeddingProvider: embedder });
  }

  private open(): Promise<SqliteConnection> {
    this.db ??= (async () => {
      const { openWithAnyDriver } = await import('../db/sqlite-adapter');
      if (this.dbPath !== ':memory:') fs.mkdirSync(path.dirname(path.resolve(this.dbPath)), { recursive: true });
      const { connection } = await openWithAnyDriver(this.dbPath);
      connection.exec(
        'CREATE TABLE IF NOT EXISTS knowledge (id TEXT PRIMARY KEY, content TEXT NOT NULL, metadata TEXT, ' +
        'user_id TEXT, agent_id TEXT, run_id TEXT, created_at REAL)',
      );
      const columns = connection.prepare('PRAGMA table_info(knowledge)').all().map((column) => column.name);
      if (!columns.includes('embedding')) connection.exec('ALTER TABLE knowledge ADD COLUMN embedding TEXT');
      return connection;
    })().catch((error) => {
      this.db = undefined;
      throw error;
    });
    return this.db;
  }

  /** The documents as they are in the file now. */
  private async current(): Promise<KnowledgeBase> {
    const db = await this.open();
    const version = db.prepare('PRAGMA data_version').get().data_version;
    if (version !== this.version) {
      const known = this.documents['documents'];
      known.clear();
      for (const row of db.prepare('SELECT * FROM knowledge ORDER BY created_at, rowid').all()) {
        const metadata = JSON.parse(row.metadata || '{}') ?? {};
        for (const [, key] of SCOPE_KEYS) if (row[key]) metadata[key] = row[key];
        known.set(row.id, { id: row.id, content: row.content, metadata, embedding: unpackVector(row.embedding) });
      }
      this.version = version;
    }
    return this.documents;
  }

  protected async put(docs: Document[]): Promise<void> {
    const documents = await this.current();
    const provider = documents['embeddingProvider'];
    const vectors = provider ? await provider.embedBatch(docs.map((doc) => doc.content)) : [];
    if (provider && vectors.length !== docs.length) throw new Error(`Expected ${docs.length} embeddings, received ${vectors.length}`);
    const db = await this.open();
    const insert = db.prepare(
      'INSERT OR REPLACE INTO knowledge (id, content, metadata, user_id, agent_id, run_id, created_at, embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
    );
    this.together(db, () => {
      docs.forEach((doc, i) => {
        const metadata = doc.metadata ?? {};
        insert.run(
          doc.id, doc.content, JSON.stringify(metadata), metadata.user_id ?? null, metadata.agent_id ?? null,
          metadata.run_id ?? null, (Date.parse(metadata.created_at) || Date.now()) / 1000, packVector(vectors[i]),
        );
      });
    });
    docs.forEach((doc, i) => documents['documents'].set(doc.id, { ...doc, embedding: vectors[i] }));
  }

  /** All or nothing, and one write to the disk. */
  private together(db: SqliteConnection, work: () => void): void {
    db.exec('BEGIN IMMEDIATE');
    try {
      work();
      db.exec('COMMIT');
    } catch (error) {
      db.exec('ROLLBACK');
      throw error;
    }
  }

  protected async find(query: string, limit: number, filter: Record<string, any>): Promise<SearchResultItem[]> {
    const documents = await this.current();
    const found = await documents.search(query, Math.max(documents.size, 1));
    return found.filter((hit) => matches(hit.document.metadata, filter)).slice(0, limit).map((hit) => itemOf(hit.document, hit.score));
  }

  protected async read(filter: Record<string, any>, limit: number, ids?: string[]): Promise<Document[]> {
    const documents = await this.current();
    const docs = ids ? ids.map((id) => documents.get(id)).filter((doc): doc is Document => doc !== undefined) : documents.list();
    return docs.filter((doc) => matches(doc.metadata, filter)).slice(0, limit);
  }

  protected async remove(ids: string[]): Promise<void> {
    const documents = await this.current();
    const db = await this.open();
    const statement = db.prepare('DELETE FROM knowledge WHERE id = ?');
    this.together(db, () => ids.forEach((id) => { statement.run(id); }));
    ids.forEach((id) => documents.delete(id));
  }
}

// -------------------------------------------------------------------- registry

/** What a factory is given: the merged `Knowledge` config, and the embedder it names. */
export interface KnowledgeAdapterKwargs {
  /** `vector_store.config` as the caller wrote it, in snake_case or camelCase. */
  settings: Record<string, any>;
  /** The whole `Knowledge` config (Python `config`). */
  config: Record<string, any>;
  /** The configured embedder, if any. */
  embedder?: EmbeddingProvider;
  /** The configured embedder, else OpenAI's default. */
  requireEmbedder(): EmbeddingProvider;
  [key: string]: unknown;
}

/** One setting, by its Python name (`api_key`) or its JavaScript name (`apiKey`). */
function setting(settings: Record<string, any>, ...names: string[]): any {
  for (const name of names) {
    const value = settings[name] ?? settings[name.replace(/_(\w)/g, (_, letter: string) => letter.toUpperCase())];
    if (value !== undefined && value !== null && value !== '') return value;
  }
  return undefined;
}

const DEFAULT_COLLECTION = 'praisonai_knowledge';

/** A vector database behind the store interface that `Knowledge` uses. */
export function vectorStoreAdapter(store: BaseVectorStore, kwargs: KnowledgeAdapterKwargs): VectorStoreAdapter {
  const collection = setting(kwargs.settings, 'collection_name', 'index_name') ?? DEFAULT_COLLECTION;
  return new VectorStoreAdapter(store, collection, kwargs.requireEmbedder());
}

function address(settings: Record<string, any>, port: number, ...names: string[]): string | undefined {
  const url = setting(settings, ...names);
  if (url) return url;
  const host = setting(settings, 'host');
  return host && (String(host).includes('://') ? host : `${setting(settings, 'scheme') ?? 'http'}://${host}:${setting(settings, 'port') ?? port}`);
}

const env = (name: string): string | undefined => process.env[name] || undefined;

const registry = new AdapterRegistry<KnowledgeAdapter>('Knowledge');
const builtIn = (name: string, factory: (kwargs: KnowledgeAdapterKwargs) => KnowledgeAdapter) =>
  registry.registerFactory(name, factory as AdapterFactory<KnowledgeAdapter>);

builtIn('sqlite', ({ settings, embedder }) =>
  new SqliteKnowledgeAdapter(setting(settings, 'db_path', 'path') ?? 'knowledge.db', embedder));

builtIn('chroma', (kwargs) => {
  const { settings, config, embedder } = kwargs;
  const folder = setting(settings, 'path');
  const url = address(settings, 8000, 'url') ?? (/^https?:/.test(folder ?? '') ? folder : undefined);
  if (url) {
    const store = new ChromaVectorStore({
      path: url, apiKey: setting(settings, 'api_key'), tenant: setting(settings, 'tenant'), database: setting(settings, 'database'),
    });
    return vectorStoreAdapter(store, kwargs);
  }
  // Python opens the folder itself. Chroma has no such library for JavaScript, only a server.
  const file = path.join(folder ?? config.vector_store.config.path, 'knowledge.db');
  console.warn(
    `[praisonai] Knowledge: Chroma needs its server in JavaScript, so documents are saved in ${file} instead. ` +
    'For Chroma, run `chroma run` and set `host` and `port`; to stop this message, use the provider "sqlite".',
  );
  return new SqliteKnowledgeAdapter(file, embedder);
});

builtIn('qdrant', (kwargs) => vectorStoreAdapter(new QdrantVectorStore({
  url: address(kwargs.settings, 6333, 'url') ?? env('QDRANT_URL') ?? 'http://localhost:6333',
  apiKey: setting(kwargs.settings, 'api_key') ?? env('QDRANT_API_KEY'),
}), kwargs));

builtIn('pinecone', (kwargs) => {
  const { settings } = kwargs;
  const apiKey = setting(settings, 'api_key') ?? env('PINECONE_API_KEY');
  if (!apiKey) throw new Error('Pinecone needs a key: set PINECONE_API_KEY, or vector_store.config.api_key.');
  const place = setting(settings, 'serverless_config') ?? settings;
  return vectorStoreAdapter(new PineconeVectorStore({
    apiKey, namespace: setting(settings, 'namespace'), cloud: place.cloud, region: place.region,
    host: setting(settings, 'host'), controllerUrl: setting(settings, 'controller_url'),
  }), kwargs);
});

builtIn('weaviate', (kwargs) => vectorStoreAdapter(new WeaviateVectorStore({
  host: address(kwargs.settings, 8080, 'cluster_url', 'url') ?? env('WEAVIATE_URL') ?? env('WEAVIATE_HOST') ?? 'http://localhost:8080',
  apiKey: setting(kwargs.settings, 'api_key', 'auth_client_secret') ?? env('WEAVIATE_API_KEY'),
}), kwargs));

/** Other names Python accepts. */
const ALIASES: Record<string, string> = { chromadb: 'chroma', rag: 'chroma' };

/** Add a place for documents: a class (Python `register_knowledge_adapter`). */
export function registerKnowledgeAdapter(name: string, adapterClass: AdapterClass<KnowledgeAdapter>): void {
  registry.registerAdapter(name, adapterClass);
}

/** Add a place for documents: a function that makes it (Python `register_knowledge_factory`). */
export function registerKnowledgeFactory(name: string, factory: (kwargs: KnowledgeAdapterKwargs) => KnowledgeAdapter): void {
  builtIn(name, factory);
}

/** Every registered name (Python `list_knowledge_adapters`). */
export function listKnowledgeAdapters(): string[] {
  return registry.listAdapters();
}

/** The adapter for `vector_store.provider`. An unknown name throws and lists the known ones, as in Python. */
export function openKnowledgeAdapter(provider: string | BaseVectorStore, kwargs: KnowledgeAdapterKwargs): KnowledgeAdapter {
  if (typeof provider !== 'string') return vectorStoreAdapter(provider, kwargs);
  let adapter: KnowledgeAdapter | null = null;
  try {
    adapter = registry.getAdapter(ALIASES[provider] ?? provider, kwargs);
  } catch (error) {
    throw error instanceof AdapterCreationError ? error.cause : error;
  }
  if (!adapter) {
    throw new Error(
      `Unknown knowledge vector_store provider "${provider}". Use one of: memory, ${listKnowledgeAdapters().join(', ')}, ` +
      'or add your own with registerKnowledgeFactory().',
    );
  }
  return adapter;
}
