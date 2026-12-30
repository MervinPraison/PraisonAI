/**
 * The knowledge of an agent whose `knowledge` setting names more than files: a
 * vector database, an embedding model, reranking. `Knowledge` does the work and
 * is loaded on first use, because an agent must start fast and `praisonai/core`
 * runs where there is no file system.
 */
import type { EmbeddingProvider, KnowledgeBaseConfig } from '../../knowledge/rag';
import type { EmbeddingOptions } from '../../llm/embeddings';
import type { Knowledge, KnowledgeStoreConfig } from '../../knowledge/knowledge';
import type { SearchResultItem } from '../../knowledge/protocols';
import type { KnowledgeConfig } from '../../config';
import type { BaseVectorStore } from '../../integrations/vector/base';
import { setHidden } from '../../utils/hidden';
import { loadNodeOnly } from './node-only';
import { nodeBuiltin } from '../../utils/node-builtin';

/** What an agent lends to its knowledge, so that the texts stay with the server of the agent. */
export interface KnowledgeModels {
  /** The settings of an embedding request: `own`, then those of the agent. */
  embeddings(own: EmbeddingOptions): Promise<EmbeddingOptions>;
  /** Ask a chat model, by default that of the agent. */
  ask(prompt: string, model?: string, signal?: AbortSignal): Promise<string>;
}

/** An embedding provider that is loaded, and signs in, with the first text. */
export function lazyEmbedder(options: EmbeddingOptions, models?: KnowledgeModels): EmbeddingProvider {
  let loaded: Promise<EmbeddingProvider> | undefined;
  const provider = () => (loaded ??= Promise.all([import('../../llm/embeddings'), models ? models.embeddings(options) : options])
    .then(([llm, settings]) => llm.createEmbeddingProvider(settings)));
  return {
    embed: async (text) => (await provider()).embed(text),
    embedBatch: async (texts) => (await provider()).embedBatch(texts),
  };
}

type Settings = KnowledgeBaseConfig & KnowledgeConfig;

/** Settings that need this store. Without them an in-memory `KnowledgeBase` does. */
export const STORE_SETTINGS = ['vectorStore', 'embedder', 'embedderConfig', 'rerank', 'rerankModel', 'reranker', 'autoRetrieve'] as const;

export function needsConfiguredStore(settings: Settings): boolean {
  return settings.autoRetrieve === false || settings.config !== undefined
    || STORE_SETTINGS.some((key) => key !== 'autoRetrieve' && Boolean(settings[key]));
}

export function isVectorStore(value: unknown): value is BaseVectorStore {
  const store = value as BaseVectorStore | undefined;
  return typeof store?.upsert === 'function' && typeof store.query === 'function';
}

export class ConfiguredKnowledge {
  private settings!: Settings;
  private models?: KnowledgeModels;
  private opened?: Promise<Knowledge>;
  /** How many texts a search returns (Python `retrieval_k`, default 5). */
  readonly limit: number;
  /** False: only `agent.query()` and `agent.retrieve()` look things up, not every turn. */
  readonly autoRetrieve: boolean;

  constructor(settings: Settings, models?: KnowledgeModels) {
    this.limit = settings.retrievalK ?? settings.topK ?? settings.maxResults ?? 5;
    this.autoRetrieve = settings.autoRetrieve ?? true;
    setHidden(this, { settings, models, opened: undefined }); // they can hold keys
  }

  /** The `Knowledge` object itself, for everything an agent does not do: list, update, delete. */
  open(): Promise<Knowledge> {
    this.opened ??= loadNodeOnly<typeof import('../../knowledge/knowledge')>('knowledge/knowledge').then((m) => new m.Knowledge(this.config()));
    return this.opened;
  }

  /** The settings under the names that `Knowledge` shares with Python. */
  private config(): KnowledgeStoreConfig {
    const { vectorStore, embedder, embedderConfig, rerank, rerankModel, reranker, embeddingProvider } = this.settings;
    // Python's blocks, as `Knowledge` takes them, work here too: `reranker: { default_rerank }`, `embedder: { provider, config }`.
    const ranks = typeof reranker?.rerank === 'function';
    const config: KnowledgeStoreConfig = {
      embeddingProvider,
      similarityThreshold: this.settings.retrievalThreshold || this.settings.similarityThreshold,
      rerankerInstance: ranks ? reranker : undefined,
      reranker: { default_rerank: rerank ?? Boolean(ranks || rerankModel), config: { model: rerankModel }, ...(!ranks && reranker) },
      ...this.settings.config,
      models: this.models,
    };
    if (embedder || embedderConfig) config.embedder = typeof embedder === 'object' ? embedder : { provider: embedder, config: embedderConfig };
    if (vectorStore && (typeof vectorStore === 'string' || isVectorStore(vectorStore) || Object.keys(vectorStore).length > 0)) {
      config.vector_store = vectorStore;
    }
    return config;
  }

  async search(query: string, { signal }: { signal?: AbortSignal } = {}): Promise<SearchResultItem[]> {
    return (await (await this.open()).search(query, { limit: this.limit, ...(signal && { signal }) })).results;
  }

  /**
   * Keep the pieces of one source. They stay for the next program, so a source
   * that did not change is left alone, and a changed one replaces its old pieces.
   * `place` is where a file of a folder is, for `forgetDeleted()`.
   */
  async addSource(source: string, pieces: string[], place?: { source_folder: string; source_path: string }): Promise<void> {
    const knowledge = await this.open();
    const { createHash } = await nodeBuiltin('crypto');
    const source_hash = createHash('sha256').update(JSON.stringify(pieces)).digest('hex');
    const before = (await knowledge.agetAll({ filters: { source }, limit: 100_000 })).results
      .filter((item) => item.metadata.source === source);
    const same = before.filter((item) => item.metadata.source_hash === source_hash);
    if (before.length === pieces.length && same.length === pieces.length) return;
    await knowledge.storeTexts(pieces, {}, { source, source_hash, ...place });
    for (const item of before) await knowledge.adelete(item.id);
  }

  /** Remove what is kept of the files that are no longer in this folder. */
  async forgetDeleted(folder: string): Promise<void> {
    const knowledge = await this.open();
    const { existsSync } = await import('fs');
    const { results } = await knowledge.agetAll({ filters: { source_folder: folder }, limit: 100_000 });
    for (const { id, metadata } of results) {
      if (metadata.source_folder === folder && !existsSync(metadata.source_path)) await knowledge.adelete(id);
    }
  }
}
