/**
 * Knowledge - scoped document store with incremental indexing.
 *
 * Port of `praisonaiagents/knowledge/knowledge.py` (`class Knowledge`,
 * knowledge.py:53). Without `vector_store` the documents are in the in-process
 * {@link KnowledgeBase} from `./rag` (optionally embedding-backed) and end with
 * the program. With it they are kept in a file or a vector database, see
 * `./adapters`. Both return the typed results from `./protocols`.
 *
 * Parameter names are the camelCase form of the Python names with the same
 * defaults. The `config` dict keeps Python's snake_case keys because it is
 * data users copy between the two runtimes.
 */

import * as fs from 'fs';
import * as path from 'path';

import { KnowledgeBase, type Document, type EmbeddingProvider } from './rag';
import { Chunking } from './chunking';
import { chunkingConfigOf } from './chunker-config';
import { newDocuments } from './new-documents';
import type { BaseReranker } from './reranker';
import type { BaseVectorStore } from '../integrations/vector/base';
import { isVectorStore, lazyEmbedder, type KnowledgeModels } from '../agent/features/knowledge-store';
import type { KnowledgeAdapter } from './adapters';
import { setHidden } from '../utils/hidden';
import { embedderOptions } from '../embeddings';
import {
  CorpusStats,
  FileTracker,
  IgnoreMatcher,
  IndexResult,
  fnmatch,
} from './indexing';
import {
  createAddResult,
  createSearchResult,
  createSearchResultItem,
  DEFAULT_GET_ALL_LIMIT,
  type AddResult,
  type KnowledgeAddOptions,
  type KnowledgeBackendOptions,
  type KnowledgeDeleteAllOptions,
  type KnowledgeGetAllOptions,
  type KnowledgeScope,
  type KnowledgeSearchOptions,
  type KnowledgeStoreProtocol,
  type SearchResult,
  type SearchResultItem,
} from './protocols';

/** Directory name for per-project state (Python `paths.DEFAULT_DIR_NAME`). */
export const DEFAULT_DIR_NAME = '.praisonai';

/** Default collection name. knowledge.py:97 */
export const DEFAULT_COLLECTION_NAME = 'praisonai_knowledge';

/**
 * File extensions `add()` accepts, grouped as in knowledge.py:500-505.
 */
export const DOCUMENT_EXTENSIONS: Readonly<Record<string, readonly string[]>> = {
  document: ['.pdf', '.ppt', '.pptx', '.doc', '.docx', '.xls', '.xlsx'],
  media: ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.mp3', '.wav', '.ogg', '.m4a'],
  text: ['.txt', '.csv', '.json', '.xml', '.md', '.html', '.htm'],
  archive: ['.zip'],
};

const ALL_EXTENSIONS: readonly string[] = Object.values(DOCUMENT_EXTENSIONS).flat();

/** Extensions `store()` treats as a file path rather than raw text. knowledge.py:363 */
const STORE_FILE_EXTENSIONS = ['.pdf', '.doc', '.docx', '.txt'];

/** Where documents are kept: a name, a store, or a name with its settings. */
export type VectorStoreSetting =
  | string | BaseVectorStore | { provider?: string | BaseVectorStore; config?: Record<string, any>; [setting: string]: any };

/**
 * Configuration accepted by {@link Knowledge}. Keys mirror the Python config
 * dict (knowledge.py:94-173) so a config written for Python works unchanged.
 * The camelCase keys are TS-only extensions for the in-process store.
 */
export interface KnowledgeStoreConfig {
  /**
   * Where the documents are kept: "sqlite" (one file, `config.db_path`), "chroma",
   * "qdrant", "pinecone", "weaviate", a name given to `registerKnowledgeFactory()`,
   * or a vector store object. Settings such as `url`, `api_key` and `collection_name`
   * go in `config` or beside `provider`. Left out, or "memory": in the memory of this program.
   */
  vector_store?: VectorStoreSetting;
  /** The same as `vector_store`. */
  vectorStore?: VectorStoreSetting;
  /** Config version (default "v1.1"). */
  version?: string;
  /** Prompt string carried through for parity (default: the Python fact prompt). */
  custom_prompt?: string;
  /**
   * Reranker settings: `default_rerank` (default false) reranks every search.
   * `config.model` picks one, such as "cohere/rerank-v3.5" or a chat model, which
   * is asked about each text; without it results are reranked by the words of the query.
   */
  reranker?: { enabled?: boolean; default_rerank?: boolean; provider?: string; config?: Record<string, any>; [key: string]: any };
  /** Embedding model: `{ provider: "openai", config: { model, api_key, base_url } }`. */
  embedder?: Record<string, any>;
  /** LLM config (recorded verbatim). */
  llm?: Record<string, any>;
  /** Graph store config (recorded verbatim). */
  graph_store?: Record<string, any>;
  /**
   * How files and web pages are split: `type` (default "recursive"), `chunk_size` (512 characters),
   * `chunk_overlap` (50, or floor(10% of sizes <= 50)), and for `semantic` an `embedding_model`
   * (default: the `embeddingProvider`; without either, text is split at headings and list items).
   */
  chunker?: {
    type?: string; chunk_size?: number; chunk_overlap?: number;
    embedding_model?: EmbeddingProvider | string; [key: string]: any;
  };
  /** TS-only: embedding provider enabling semantic search in the in-process store. */
  embeddingProvider?: EmbeddingProvider;
  /** TS-only: minimum cosine similarity for embedding search (default: none, the best results are returned). */
  similarityThreshold?: number;
  /** TS-only: reranker object used when `search({ rerank: true })` (or `reranker.default_rerank`). */
  rerankerInstance?: BaseReranker;
  /** @internal What the agent that this knowledge belongs to lends to it. */
  models?: KnowledgeModels;
  [key: string]: any;
}

/** Options for `Knowledge.store()`. knowledge.py:359 */
export interface KnowledgeStoreOptions extends KnowledgeScope {
  /** Metadata attached to the stored memory (default None). */
  metadata?: Record<string, any> | null;
  /** True when `content` is text even if it ends like a file name (Python `is_content`, default False). */
  isContent?: boolean;
}

/** Options for `Knowledge.search()`. knowledge.py:401 */
export interface KnowledgeSearchCallOptions extends KnowledgeSearchOptions {
  /** Whether to rerank. If null/undefined, uses `config.reranker.default_rerank`. */
  rerank?: boolean | null;
  /** TS-only: the lowest score of the search itself. What is below it is not reranked. */
  minScore?: number;
  /** TS-only: cancels the requests of a reranker that asks a model or a service. */
  signal?: AbortSignal;
}

/** Options for `Knowledge.index()`. knowledge.py:710-720 */
export interface KnowledgeIndexOptions extends KnowledgeScope {
  /** If true, only index changed files (default true). */
  incremental?: boolean;
  /** If true, re-index all files regardless of changes (default false). */
  force?: boolean;
  /** Glob patterns to include, e.g. ["*.py", "*.md"] (Python `include_glob`, default None). */
  includeGlob?: string[] | null;
  /** Glob patterns to exclude, e.g. ["*.log", "test_*"] (Python `exclude_glob`, default None). */
  excludeGlob?: string[] | null;
}

/** One entry returned by `history()`. */
export interface KnowledgeHistoryEntry {
  id: string;
  event: 'ADD' | 'UPDATE' | 'DELETE';
  oldMemory: string | null;
  newMemory: string | null;
  createdAt: string;
}

/** mem0-style entry listed under `AddResult.metadata.results`. knowledge.py:44-48 */
export interface KnowledgeAddEntry {
  id: string;
  memory: string;
  event: 'ADD';
}

/** A file of a directory that could not be added, listed under `AddResult.metadata.errors`. */
interface KnowledgeFileError {
  file: string;
  error: string;
}

/** Texts in one request to the embedding service. */
const STORED_AT_ONCE = 100;

/** Scope keys stored on each document's metadata. */
const SCOPE_KEYS: Array<[keyof KnowledgeScope, string]> = [
  ['userId', 'user_id'],
  ['agentId', 'agent_id'],
  ['runId', 'run_id'],
];

/**
 * Knowledge store with identifier scoping and incremental directory indexing.
 * Port of `Knowledge` (knowledge.py:53-885).
 */
export class Knowledge implements KnowledgeStoreProtocol {
  private readonly _config!: (KnowledgeStoreConfig & { vector_store?: VectorStoreBlock }) | null;
  private readonly _verbose: number;
  private _memory: KnowledgeBase | null = null;
  private _chunker: Chunking | null = null;
  private _mergedConfig!: Record<string, any> | null;
  private _saved?: Promise<KnowledgeAdapter>;
  private _reranker?: Promise<BaseReranker>;
  private _rerankFailure?: string;
  private _corpusStats: CorpusStats | null = null;
  private readonly _history = new Map<string, KnowledgeHistoryEntry[]>();

  /**
   * knowledge.py:54
   *
   * @param config - Python-shaped config dict (default None)
   * @param verbose - Verbosity level; falsy means quiet (default None -> 0)
   */
  constructor(config: KnowledgeStoreConfig | null = null, verbose: number | boolean | null = null) {
    const place = vectorStoreBlock(config?.vector_store ?? config?.vectorStore);
    setHidden(this, { _config: config && { ...config, vector_store: place }, _mergedConfig: null, _saved: undefined }); // they can hold keys
    this._verbose = typeof verbose === 'boolean' ? Number(verbose) : verbose || 0;
    // Python sets ANONYMIZED_TELEMETRY=False for chromadb (knowledge.py:57).
    process.env.ANONYMIZED_TELEMETRY = 'False';
  }

  // ---------------------------------------------------------------------
  // Lazily built collaborators (Python cached_property)
  // ---------------------------------------------------------------------

  /**
   * Merged configuration: Python defaults overlaid with the user config.
   * Port of the `config` cached_property (knowledge.py:93-173).
   */
  get config(): Record<string, any> {
    if (this._mergedConfig) {
      return this._mergedConfig;
    }
    const persistDir = path.join(process.cwd(), DEFAULT_DIR_NAME, 'knowledge', 'chroma');
    const base: Record<string, any> = {
      vector_store: {
        provider: 'chroma',
        config: {
          collection_name: DEFAULT_COLLECTION_NAME,
          path: persistDir,
          host: null,
          port: null,
        },
      },
      version: 'v1.1',
      custom_prompt: 'Return {"facts": [text]} where text is the exact input provided and json response',
      reranker: {
        enabled: false,
        default_rerank: false,
      },
    };

    const user = this._config;
    if (user) {
      if ('version' in user) base.version = user.version;
      if (user.vector_store) {
        const vs = user.vector_store;
        if (vs.provider) {
          base.vector_store.provider = vs.provider;
          if (vs.provider === 'mongodb') {
            const c = vs.config ?? {};
            base.vector_store = {
              provider: 'mongodb',
              config: {
                connection_string: c.connection_string ?? 'mongodb://localhost:27017/',
                database: c.database ?? 'praisonai',
                collection: c.collection ?? 'knowledge_base',
                use_vector_search: c.use_vector_search ?? true,
              },
            };
          }
        }
        if (vs.config && vs.provider !== 'mongodb') {
          const { client: _client, ...rest } = vs.config;
          Object.assign(base.vector_store.config, rest);
        }
      }
      if (user.embedder) base.embedder = user.embedder;
      if (user.llm) base.llm = user.llm;
      if (user.reranker) Object.assign(base.reranker, user.reranker);
      if (user.graph_store) base.graph_store = user.graph_store;
      if (user.chunker) base.chunker = user.chunker;
    }
    this._mergedConfig = base;
    return base;
  }

  /** Whether documents are kept outside this program: `vector_store` names a place other than "memory". */
  get isSaved(): boolean {
    const store = this._config?.vector_store;
    if (!store || (store.provider === undefined && !store.config)) return false;
    return store.provider !== 'memory' && store.provider !== 'in_memory';
  }

  /** Whether the settings name what ranks: a model, a provider or a reranker object. Without one, the words of the query do. */
  get hasReranker(): boolean {
    const { rerankerInstance, reranker } = this._config ?? {};
    return Boolean(rerankerInstance || reranker?.provider || reranker?.config?.model);
  }

  /** The place that `vector_store` names, opened on first use; undefined without one. */
  private saved(): Promise<KnowledgeAdapter> | undefined {
    if (!this.isSaved) return undefined;
    this._saved ??= import('./adapters').then(({ openKnowledgeAdapter }) => {
      const embedder = this.embedder();
      return openKnowledgeAdapter(this.config.vector_store.provider, {
        settings: this._config?.vector_store?.config ?? {}, config: this.config, embedder,
        requireEmbedder: () => embedder ?? this.embedderFrom({}),
      });
    });
    return this._saved;
  }

  private embedder(): EmbeddingProvider | undefined {
    return this._config?.embeddingProvider ?? (this._config?.embedder ? this.embedderFrom(this._config.embedder) : undefined);
  }

  /** The embedding provider that a Python `embedder` block names, over the settings of `setEmbeddingConfig()` and of the agent. */
  private embedderFrom(embedder: Record<string, any> | string): EmbeddingProvider {
    return lazyEmbedder(embedderOptions(embedder), this._config?.models);
  }

  /** The underlying in-process store (Python `memory` cached_property, knowledge.py:203). */
  get memory(): KnowledgeBase {
    if (this.isSaved) {
      throw new Error(
        `These documents are kept in ${this.providerName()}, which answers only asynchronously. ` +
        'Use aget(), agetAll(), adelete(), adeleteAll() and areset() with await.',
      );
    }
    if (!this._memory) {
      this._memory = new KnowledgeBase({
        embeddingProvider: this.embedder(),
        similarityThreshold: this._config?.similarityThreshold,
      });
    }
    return this._memory;
  }

  private providerName(): string {
    const { provider } = this.config.vector_store;
    return typeof provider === 'string' ? provider : provider.name;
  }

  /** Chunker built from `config.chunker` (knowledge.py:314-323). */
  get chunker(): Chunking {
    if (!this._chunker) {
      this._chunker = new Chunking(chunkingConfigOf(this.config.chunker ?? {}, this.embedder()));
    }
    return this._chunker;
  }

  /** Internal logging helper (knowledge.py:325-328). */
  private log(message: string, level: number = 2): void {
    if (this._verbose && this._verbose >= level) {
      console.log(message);
    }
  }

  // ---------------------------------------------------------------------
  // Store / retrieve
  // ---------------------------------------------------------------------

  /**
   * Store a memory. Port of `store` (knowledge.py:359-391).
   * A string ending in .pdf/.doc/.docx/.txt is treated as a file path and
   * routed through `add()`, unless `isContent` is set. Errors are swallowed and reported via
   * `success: false`, as Python returns `[]`.
   *
   * @param content - Text (or anything stringifiable) to store
   * @param options - `userId`, `agentId`, `runId`, `metadata` (all default None), `isContent`
   */
  async store(content: any, options: KnowledgeStoreOptions = {}): Promise<AddResult> {
    const { userId = null, agentId = null, runId = null, metadata = null, isContent = false } = options;
    try {
      let text: string;
      if (typeof content === 'string') {
        const lower = content.toLowerCase();
        if (!isContent && STORE_FILE_EXTENSIONS.some((ext) => lower.endsWith(ext))) {
          this.log(`Content appears to be a file path, processing file: ${content}`);
          return await this.add(content, { userId, agentId, runId, metadata });
        }
        text = content.trim();
        if (!text) {
          return createAddResult({ success: false, message: 'Empty content' });
        }
      } else if (Array.isArray(content)) {
        text = content
          .map((m) => (m && typeof m === 'object' && 'content' in m ? String(m.content) : String(m)))
          .join('\n');
      } else {
        text = String(content);
      }

      const [entry] = await this.storeTexts([text], { userId, agentId, runId }, metadata);
      this.log(`Store operation result: ${entry.id}`);
      return createAddResult({ id: entry.id, metadata: { results: [entry], relations: [] } });
    } catch (e) {
      console.error(`Error storing content: ${(e as Error).message}`);
      return createAddResult({ success: false, message: (e as Error).message });
    }
  }

  /** Store texts as they are, each as its own entry: all of them, or none when one fails, so that a file is never half there. */
  async storeTexts(
    texts: string[], scope: KnowledgeScope, metadata: Record<string, any> | null,
  ): Promise<KnowledgeAddEntry[]> {
    const saved = await this.saved();
    const now = new Date().toISOString();
    const own = Object.fromEntries(SCOPE_KEYS.map(([option, key]) => [key, scope[option] ?? null]));
    const ids: string[] = [];
    const made: string[] = []; // in memory
    try {
      for (let i = 0; i < texts.length; i += STORED_AT_ONCE) {
        const part = texts.slice(i, i + STORED_AT_ONCE);
        if (!saved) {
          const { ids: found, added } = await newDocuments(
            part, { ...(metadata ?? {}), ...own }, (wanted) => wanted.flatMap((id) => this.memory.get(id) ?? []),
          );
          await this.memory.addBatch(added);
          ids.push(...found);
          made.push(...added.map((doc) => doc.id));
        } else if (saved.addMany) {
          ids.push(...(await saved.addMany(part, { ...scope, metadata })));
        } else {
          for (const text of part) {
            const added = await saved.add(text, { ...scope, metadata });
            if (!added.success) throw new Error(added.message || 'Failed to store the text');
            ids.push(added.id);
          }
        }
      }
    } catch (error) {
      // What was there before stays.
      for (const id of made) this.memory.delete(id);
      for (const id of saved ? ids : []) {
        if (((await saved!.get(id))?.createdAt ?? now) >= now) await saved!.delete(id);
      }
      throw error;
    }
    return ids.map((id, i) => {
      this.recordHistory(id, 'ADD', null, texts[i]);
      return { id, memory: texts[i], event: 'ADD' };
    });
  }

  /**
   * Retrieve all memories, optionally scoped. Port of `get_all` (knowledge.py:393-395)
   * with the protocol's `limit` (default 100) and `filters` (metadata equality).
   */
  getAll(options: KnowledgeGetAllOptions = {}): SearchResult {
    const { limit = DEFAULT_GET_ALL_LIMIT } = options;
    const results = this.memory
      .list()
      .filter((doc) => matchesScope(doc, options) && matchesFilters(doc, options.filters))
      .slice(0, limit)
      .map((doc) => toItem(doc, 1.0));
    return createSearchResult({ results, totalCount: results.length });
  }

  /** `getAll()` for every store, also one named by `vector_store`. */
  async agetAll(options: KnowledgeGetAllOptions = {}): Promise<SearchResult> {
    const saved = await this.saved();
    return saved ? saved.getAll(options) : this.getAll(options);
  }

  /** `get()` for every store, also one named by `vector_store`. */
  async aget(memoryId: string, options: KnowledgeBackendOptions = {}): Promise<SearchResultItem | null> {
    const saved = await this.saved();
    return saved ? saved.get(memoryId, options) : this.get(memoryId, options);
  }

  /** Retrieve a specific memory by ID. Port of `get` (knowledge.py:397-399). */
  get(memoryId: string, _options: KnowledgeBackendOptions = {}): SearchResultItem | null {
    const doc = this.memory.get(memoryId);
    return doc ? toItem(doc, 1.0) : null;
  }

  /**
   * Search for memories related to a query. Port of `search` (knowledge.py:401-437).
   *
   * @param query - The search query string
   * @param options - `userId`/`agentId`/`runId` scope, `rerank` (default: config
   *   `reranker.default_rerank`), `limit` (default 10), `filters` (metadata equality)
   */
  async search(query: string, options: KnowledgeSearchCallOptions = {}): Promise<SearchResult> {
    const { limit = 10, filters = null, minScore, signal } = options;
    let { rerank = null } = options;
    if (rerank === null || rerank === undefined) {
      rerank = Boolean(this.config.reranker?.default_rerank);
    }

    const saved = await this.saved();
    let matched: SearchResultItem[];
    if (saved) {
      // The store applies the scope and the filters. Ask for more when they are reranked, as Python does.
      const lowest = this._config?.similarityThreshold ?? -Infinity;
      const found = await saved.search(query, { ...options, rerank: undefined, signal: undefined, limit: rerank ? limit * 4 : limit });
      matched = found.results.filter((item) => item.score >= lowest);
    } else {
      // Retrieve everything the store will give us, then apply scope/filters
      // (the store itself knows nothing about tenancy), then cut to `limit`.
      const raw = await this.memory.search(query, Math.max(this.memory.size, 1));
      matched = raw
        .filter((r) => matchesScope(r.document, options))
        .filter((r) => matchesFilters(r.document, filters))
        .map((r) => toItem(r.document, r.score));
    }

    if (minScore !== undefined) matched = matched.filter((item) => item.score >= minScore);
    const totalCount = matched.length;
    if (rerank && totalCount > 0) {
      matched = await this.applyRerank(query, matched.slice(0, limit * 4), signal); // a model may be asked about each
    }
    return createSearchResult({ results: matched.slice(0, limit), query, totalCount });
  }

  private async applyRerank(query: string, items: SearchResultItem[], signal?: AbortSignal): Promise<SearchResultItem[]> {
    this._reranker ??= import('./reranker').then(({ createReranker }) =>
      this._config?.rerankerInstance ?? createReranker(this._config?.reranker, this._config?.models?.ask));
    const reranker = await this._reranker;
    const byId = new Map(items.map((i) => [i.id, i]));
    let reranked: Awaited<ReturnType<BaseReranker['rerank']>>;
    try {
      reranked = await reranker.rerank(query, items.map((i) => ({ id: i.id, content: i.text, metadata: i.metadata })), signal && { signal });
      this._rerankFailure = undefined;
    } catch (error) {
      if (signal?.aborted) throw error;
      const why = (error as Error)?.message ?? String(error);
      if (why !== this._rerankFailure) console.warn(`[praisonai] Knowledge: reranking failed, so the order of the search is used: ${why}`);
      this._rerankFailure = why; // said once, not for each search
      return items;
    }
    return reranked
      .map((r) => {
        const item = byId.get(r.id);
        return item ? { ...item, score: r.score } : null;
      })
      .filter((i): i is SearchResultItem => i !== null);
  }

  /**
   * Update a memory. Port of `update` (knowledge.py:439-441).
   *
   * @param memoryId - ID to update (Python `memory_id`)
   * @param data - New content
   */
  async update(memoryId: string, data: any, _options: KnowledgeBackendOptions = {}): Promise<AddResult> {
    const saved = await this.saved();
    if (saved) {
      const before = await saved.get(memoryId);
      const result = await saved.update(memoryId, String(data));
      if (result.success) this.recordHistory(memoryId, 'UPDATE', before?.text ?? null, String(data));
      return result;
    }
    const existing = this.memory.get(memoryId);
    if (!existing) {
      return createAddResult({ id: memoryId, success: false, message: `Memory ${memoryId} not found` });
    }
    const text = String(data);
    const metadata = { ...(existing.metadata ?? {}), updated_at: new Date().toISOString() };
    // Re-add so a configured embedding provider re-embeds the new content.
    await this.memory.add({ id: memoryId, content: text, metadata });
    this.recordHistory(memoryId, 'UPDATE', existing.content, text);
    return createAddResult({ id: memoryId });
  }

  /** Get the history of changes for a memory. Port of `history` (knowledge.py:443-449). */
  history(memoryId: string): KnowledgeHistoryEntry[] {
    return [...(this._history.get(memoryId) ?? [])];
  }

  /** Delete a memory. Port of `delete` (knowledge.py:451-453); returns whether it existed. */
  delete(memoryId: string, _options: KnowledgeBackendOptions = {}): boolean {
    const existing = this.memory.get(memoryId);
    const removed = this.memory.delete(memoryId);
    if (removed) {
      this.recordHistory(memoryId, 'DELETE', existing?.content ?? null, null);
    }
    return removed;
  }

  /**
   * Delete all memories matching scope. Port of `delete_all` (knowledge.py:455-462).
   * With no scope given, everything is deleted (mem0 semantics).
   */
  deleteAll(options: KnowledgeDeleteAllOptions = {}): boolean {
    for (const doc of this.memory.list()) {
      if (matchesScope(doc, options)) {
        this.delete(doc.id);
      }
    }
    return true;
  }

  /** `delete()` for every store, also one named by `vector_store`. */
  async adelete(memoryId: string, options: KnowledgeBackendOptions = {}): Promise<boolean> {
    const saved = await this.saved();
    if (!saved) return this.delete(memoryId, options);
    const before = await saved.get(memoryId);
    const removed = await saved.delete(memoryId, options);
    if (removed) this.recordHistory(memoryId, 'DELETE', before?.text ?? null, null);
    return removed;
  }

  /** `deleteAll()` for every store, also one named by `vector_store`. */
  async adeleteAll(options: KnowledgeDeleteAllOptions = {}): Promise<boolean> {
    const saved = await this.saved();
    return saved ? saved.deleteAll(options) : this.deleteAll(options);
  }

  /** `reset()` for every store, also one named by `vector_store`. */
  async areset(): Promise<void> {
    const saved = await this.saved();
    if (!saved) return this.reset();
    await saved.deleteAll();
    this._history.clear();
    this._corpusStats = null;
  }

  /** Reset all memories. Port of `reset` (knowledge.py:464-471). */
  reset(): void {
    this.memory.clear();
    this._history.clear();
    this._corpusStats = null;
  }

  /** The text without the spaces around it and in lower case, to compare texts. `add()` stores a text as it is given. knowledge.py:473-476 */
  normalizeContent(content: string): string {
    return content.trim().toLowerCase();
  }

  // ---------------------------------------------------------------------
  // File ingestion
  // ---------------------------------------------------------------------

  /**
   * Read file content and store it. Port of `add` (knowledge.py:478-494).
   *
   * @param filePath - A local file path, a directory, a URL, or an array of those
   *   (Python `file_path`). Any other string without a supported extension is stored as text.
   *   A URL on a private or internal address is refused, as in Python, unless the
   *   environment variable `ALLOW_LOCAL_CRAWL` is `true`.
   * @param options - `userId`, `agentId`, `runId`, `metadata`
   * @returns AddResult whose `metadata.results` lists `{id, memory, event}` per stored
   *   chunk (Python's `{'results': [...], 'relations': []}`); `id` is the first stored id.
   *   `metadata.errors` lists `{file, error}` for each file of a directory that was left out.
   */
  async add(filePath: string | string[], options: KnowledgeAddOptions = {}): Promise<AddResult> {
    const { userId = null, agentId = null, runId = null, metadata = null } = options;
    const scope = { userId, agentId, runId };
    const entries: KnowledgeAddEntry[] = [];
    const errors: KnowledgeFileError[] = [];
    for (const input of Array.isArray(filePath) ? filePath : [filePath]) {
      entries.push(...(await this.processSingleInput(input, scope, metadata, errors)));
    }
    return createAddResult({
      id: entries[0]?.id ?? '',
      success: true,
      metadata: { results: entries, relations: [], errors },
    });
  }

  /** Port of `_process_single_input` (knowledge.py:496-650). */
  private async processSingleInput(
    inputPath: string,
    scope: KnowledgeScope,
    metadata: Record<string, any> | null,
    errors: KnowledgeFileError[],
  ): Promise<KnowledgeAddEntry[]> {
    const { extensionOf, listFiles, readFileText, readUrlText } = await import('./source-text');
    // URL
    if (/^https?:\/\//.test(inputPath)) {
      this.log(`Processing URL: ${inputPath}`);
      const memories = await this.split(await readUrlText(inputPath));
      return this.storeTexts(memories, scope, { ...(metadata ?? {}), source_type: 'url', source: inputPath });
    }

    // Directory: recurse over supported files, warning (not failing) per file
    if (isDirectory(inputPath)) {
      this.log(`Processing directory: ${inputPath}`);
      const all: KnowledgeAddEntry[] = [];
      const errorsBefore = errors.length;
      for (const file of await listFiles(inputPath)) {
        if (path.relative(inputPath, file).split(path.sep).includes(DEFAULT_DIR_NAME)) continue; // what index() keeps there
        if (!hasSupportedExtension(file)) continue;
        try {
          all.push(...(await this.processSingleInput(file, scope, metadata, errors)));
        } catch (e) {
          console.warn(`Failed to process file ${file}: ${(e as Error).message}`);
          errors.push({ file, error: (e as Error).message });
        }
      }
      if (all.length === 0 && errors.length === errorsBefore) {
        console.warn(`No supported files found in directory: ${inputPath}`);
      }
      return all;
    }

    if (!hasSupportedExtension(inputPath) && !isRegularFile(inputPath)) {
      // Raw text handed in instead of a path
      return this.storeTexts([inputPath.trim()], scope, metadata);
    }

    this.log(`Processing as file path: ${inputPath}`);
    if (!fs.existsSync(inputPath)) {
      throw new Error(`File not found: ${inputPath}`);
    }
    const extension = extensionOf(inputPath);
    const content = (await readFileText(inputPath)).trim();
    if (!content) {
      const isText = !DOCUMENT_EXTENSIONS.document.includes(`.${extension}`) && extension !== 'zip';
      throw new Error(isText ? `Empty text file: ${inputPath}` : `No content could be extracted from file: ${inputPath}`);
    }
    const pieces = await this.split(content);
    return this.storeTexts(pieces, scope, {
      ...(metadata ?? {}),
      ...(metadata?.index_path === undefined ? {} : { index_chunks: pieces.length }), // tells a file that is only half there
      file_type: extension,
      filename: path.basename(inputPath),
    });
  }

  private async split(content: string): Promise<string[]> {
    return (await this.chunker.chunkAsync(content)).map((chunk) => chunk.content.trim()).filter(Boolean);
  }

  // ---------------------------------------------------------------------
  // Incremental indexing
  // ---------------------------------------------------------------------

  /**
   * Index a directory or file for knowledge retrieval. Port of `index` (knowledge.py:710-871).
   *
   * Supports incremental indexing - only changed files are re-indexed. State
   * lives in `<path>/.praisonai/.index_state.json` (or beside a single file).
   * An unchanged file is indexed again when this store does not hold its text for
   * this user, agent and run, for example after a restart of a store that is kept
   * in memory. The text of a file that was deleted is removed.
   *
   * @param targetPath - Directory or file path to index (Python `path`)
   * @param options - `incremental` (default true), `force` (default false),
   *   `includeGlob`, `excludeGlob`, `userId`, `agentId`, `runId`
   * @returns IndexResult with indexing statistics
   */
  async index(targetPath: string, options: KnowledgeIndexOptions = {}): Promise<IndexResult> {
    const {
      incremental = true,
      force = false,
      includeGlob = null,
      excludeGlob = null,
      userId = null,
      agentId = null,
      runId = null,
    } = options;
    const startTime = Date.now();
    const result = new IndexResult();

    const isFile = isRegularFile(targetPath);
    const baseDir = isFile ? path.dirname(targetPath) : targetPath;

    // Initialize file tracker for incremental indexing
    const stateDir = path.join(baseDir, DEFAULT_DIR_NAME);
    fs.mkdirSync(stateDir, { recursive: true });
    const stateFile = path.join(stateDir, '.index_state.json');
    const tracker = new FileTracker(stateFile);
    if (incremental) {
      tracker.load();
    }

    // Initialize ignore matcher
    const ignoreMatcher = IgnoreMatcher.fromDirectory(baseDir);

    // Collect files to index
    const filesToIndex: string[] = [];
    if (isFile) {
      filesToIndex.push(targetPath);
    } else {
      const { listFiles } = await import('./source-text');
      for (const filepath of await listFiles(targetPath, { skipHiddenDirs: true })) {
        const filename = path.basename(filepath);
        const relPath = path.relative(targetPath, filepath);
        if (ignoreMatcher.shouldIgnore(relPath)) continue;
        if (includeGlob && !includeGlob.some((p) => fnmatch(filename, p))) continue;
        if (excludeGlob && excludeGlob.some((p) => fnmatch(filename, p) || fnmatch(relPath, p))) continue;
        filesToIndex.push(filepath);
      }
    }

    // What this store holds of these files for this user, agent and run. The state
    // file cannot tell: other stores and users share it, and a run that was killed did not write it.
    const scope = { userId, agentId, runId };
    const root = path.resolve(baseDir);
    let held = new Map<string, SearchResultItem[]>();
    if (incremental) {
      try {
        held = await this.indexedFiles(isFile ? { index_path: path.resolve(targetPath) } : { index_root: root }, scope);
      } catch (e) {
        result.errors.push(`${targetPath}: ${(e as Error).message}`);
        result.success = false;
        return result;
      }
    }

    // Index files
    let totalChunks = 0;
    for (const filepath of filesToIndex) {
      try {
        const file = path.resolve(filepath);
        const old = held.get(file) ?? [];
        const fileInfo = tracker.getFileInfo(filepath);
        const complete = old.length > 0 && old.every(({ metadata }) =>
          metadata.index_hash === fileInfo.hash && metadata.index_chunks === old.filter((item) => sameScope(item.metadata, metadata)).length);
        if (incremental && !force && (complete || (!tracker.hasChanged(filepath) && await this.holdsAll(tracker.getMemoryIds(filepath))))) {
          tracker.markIndexed(filepath, fileInfo, tracker.getMemoryIds(filepath));
          result.filesSkipped += 1;
          continue;
        }

        // The new text first: when it cannot be stored, the old one is still there.
        const addResult = await this.add(filepath, {
          ...scope, metadata: { index_root: old[0]?.metadata.index_root ?? root, index_path: file, index_hash: fileInfo.hash },
        });
        const entries = (addResult.metadata.results as KnowledgeAddEntry[]) ?? [];
        totalChunks += entries.length;

        // Then remove the previous version's chunks.
        // IDs whose deletion fails are carried forward so the next run retries.
        const undeletedIds: string[] = [];
        if (incremental) {
          for (const oldId of [...old.map((item) => item.id), ...await this.unmarked(tracker.getMemoryIds(filepath))]) {
            try {
              await this.adelete(oldId);
            } catch (e) {
              undeletedIds.push(oldId);
              console.warn(`Failed to delete stale chunk ${oldId} for ${filepath}: ${(e as Error).message}`);
            }
          }
        }

        tracker.markIndexed(filepath, fileInfo, [...undeletedIds, ...entries.map((e) => e.id)]);
        result.filesIndexed += 1;
      } catch (e) {
        result.errors.push(`${filepath}: ${(e as Error).message}`);
      }
    }

    // Forget files that are no longer there
    if (incremental && !isFile) {
      for (const [file, old] of held) {
        if (!fs.existsSync(file)) for (const { id } of old) await this.adelete(id);
      }
      for (const filepath of tracker.trackedPaths()) {
        if (fs.existsSync(filepath)) continue;
        for (const id of await this.unmarked(tracker.getMemoryIds(filepath))) await this.adelete(id);
        tracker.forget(filepath);
      }
    }

    // Save tracker state
    if (incremental) {
      tracker.save();
    }

    // Calculate stats
    result.chunksCreated = totalChunks;
    result.durationSeconds = (Date.now() - startTime) / 1000;
    result.corpusStats = new CorpusStats({
      fileCount: result.filesIndexed + result.filesSkipped,
      chunkCount: totalChunks,
      path: targetPath,
      indexedAt: new Date().toISOString(),
    });
    this._corpusStats = result.corpusStats;
    // One file that is missing from the knowledge is a loss the caller must see
    result.success = result.errors.length === 0;
    return result;
  }

  /** The chunks that `index()` stored for this user, agent and run, by the path of their file. Without a scope, for anybody. */
  private async indexedFiles(filters: Record<string, string>, scope: KnowledgeScope): Promise<Map<string, SearchResultItem[]>> {
    const files = new Map<string, SearchResultItem[]>();
    const wanted = Object.fromEntries(SCOPE_KEYS.map(([option, key]) => [key, scope[option]]));
    const anybody = SCOPE_KEYS.every(([option]) => (scope[option] ?? null) === null);
    for (const item of (await this.agetAll({ ...scope, filters, limit: Infinity })).results) {
      const { metadata } = item;
      // A store of your own may not know filters.
      if (!Object.entries(filters).every(([key, value]) => metadata[key] === value)) continue;
      if (!anybody && !sameScope(metadata, wanted)) continue;
      files.set(metadata.index_path, [...(files.get(metadata.index_path) ?? []), item]);
    }
    return files;
  }

  /** Those of `ids` that are here without a mark of `index()`: a store of your own may not keep metadata. */
  private async unmarked(ids: string[]): Promise<string[]> {
    const found: string[] = [];
    for (const id of ids) {
      const item = await this.aget(id);
      if (item && item.metadata.index_path === undefined) found.push(id);
    }
    return found;
  }

  private async holdsAll(ids: string[]): Promise<boolean> {
    return ids.length > 0 && (await this.unmarked(ids)).length === ids.length;
  }

  /**
   * Statistics about the indexed corpus. Port of `get_corpus_stats` (knowledge.py:873-885).
   * Returns empty stats if nothing has been indexed.
   */
  getCorpusStats(): CorpusStats {
    return this._corpusStats ?? new CorpusStats();
  }

  private recordHistory(
    id: string,
    event: KnowledgeHistoryEntry['event'],
    oldMemory: string | null,
    newMemory: string | null,
  ): void {
    const list = this._history.get(id) ?? [];
    list.push({ id, event, oldMemory, newMemory, createdAt: new Date().toISOString() });
    this._history.set(id, list);
  }
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

interface VectorStoreBlock {
  provider?: string | BaseVectorStore;
  config?: Record<string, any>;
}

/** Python's form of `vector_store`: every setting in `config`. */
function vectorStoreBlock(value: VectorStoreSetting | null | undefined): VectorStoreBlock | undefined {
  if (!value) return undefined;
  if (typeof value === 'string' || isVectorStore(value)) return { provider: value };
  const { provider, config, ...flat } = value;
  return { provider, config: config || Object.keys(flat).length > 0 ? { ...flat, ...config } : undefined };
}

function hasSupportedExtension(p: string): boolean {
  const lower = p.toLowerCase();
  return ALL_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

function isDirectory(p: string): boolean {
  try {
    return fs.statSync(p).isDirectory();
  } catch {
    return false;
  }
}

function isRegularFile(p: string): boolean {
  try {
    return fs.statSync(p).isFile();
  } catch {
    return false;
  }
}

function sameScope(a: Record<string, any>, b: Record<string, any>): boolean {
  return SCOPE_KEYS.every(([, key]) => (a[key] ?? null) === (b[key] ?? null));
}

/** A document matches a scope when every scope id that was supplied equals the stored one. */
function matchesScope(doc: Document, scope: KnowledgeScope): boolean {
  const metadata = doc.metadata ?? {};
  for (const [optKey, metaKey] of SCOPE_KEYS) {
    const wanted = scope[optKey];
    if (wanted !== null && wanted !== undefined && metadata[metaKey] !== wanted) {
      return false;
    }
  }
  return true;
}

function matchesFilters(doc: Document, filters: Record<string, any> | null | undefined): boolean {
  if (!filters) return true;
  const metadata = doc.metadata ?? {};
  return Object.entries(filters).every(([k, v]) => metadata[k] === v);
}

function toItem(doc: Document, score: number): SearchResultItem {
  const metadata = doc.metadata ?? {};
  return createSearchResultItem({
    id: doc.id,
    text: doc.content,
    score,
    metadata,
    source: metadata.source ?? null,
    filename: metadata.filename ?? null,
    createdAt: metadata.created_at ?? null,
    updatedAt: metadata.updated_at ?? null,
  });
}
