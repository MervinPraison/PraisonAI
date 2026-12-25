/**
 * The knowledge of an agent whose `knowledge` setting names more than files: a
 * vector database, an embedding model, reranking. `Knowledge` does the work and
 * is loaded on first use, because an agent must start fast and `praisonai/core`
 * runs where there is no file system.
 */
import type { KnowledgeBaseConfig } from '../../knowledge/rag';
import type { Knowledge, KnowledgeStoreConfig } from '../../knowledge/knowledge';
import type { SearchResultItem } from '../../knowledge/protocols';
import type { KnowledgeConfig } from '../../config';
import type { BaseVectorStore } from '../../integrations/vector/base';
import { setHidden } from '../../utils/hidden';
import { loadNodeOnly } from './node-only';
import { nodeBuiltin } from '../../utils/node-builtin';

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
  private opened?: Promise<Knowledge>;
  /** How many texts a search returns (Python `retrieval_k`, default 5). */
  readonly limit: number;
  /** False: only `agent.query()` and `agent.retrieve()` look things up, not every turn. */
  readonly autoRetrieve: boolean;

  constructor(settings: Settings) {
    this.limit = settings.retrievalK ?? settings.topK ?? settings.maxResults ?? 5;
    this.autoRetrieve = settings.autoRetrieve ?? true;
    setHidden(this, { settings, opened: undefined }); // they can hold keys
  }

  /** The `Knowledge` object itself, for everything an agent does not do: list, update, delete. */
  open(): Promise<Knowledge> {
    this.opened ??= loadNodeOnly<typeof import('../../knowledge/knowledge')>('knowledge/knowledge').then((m) => new m.Knowledge(this.config()));
    return this.opened;
  }

  /** The settings under the names that `Knowledge` shares with Python. */
  private config(): KnowledgeStoreConfig {
    const { vectorStore, embedder, embedderConfig, rerank, rerankModel, reranker, embeddingProvider } = this.settings;
    const config: KnowledgeStoreConfig = {
      embeddingProvider,
      similarityThreshold: this.settings.retrievalThreshold || this.settings.similarityThreshold,
      rerankerInstance: reranker,
      reranker: { default_rerank: rerank ?? reranker !== undefined, config: { model: rerankModel } },
      ...this.settings.config,
    };
    if (embedder || embedderConfig) config.embedder = { provider: embedder ?? 'openai', config: embedderConfig };
    if (typeof vectorStore === 'string') {
      config.vector_store = { provider: vectorStore };
    } else if (isVectorStore(vectorStore)) {
      config.vector_store = { provider: vectorStore };
    } else if (vectorStore && Object.keys(vectorStore).length > 0) {
      const { provider, config: nested, ...flat } = vectorStore;
      config.vector_store = { provider, config: { ...flat, ...nested } };
    }
    return config;
  }

  async search(query: string): Promise<SearchResultItem[]> {
    return (await (await this.open()).search(query, { limit: this.limit })).results;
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
