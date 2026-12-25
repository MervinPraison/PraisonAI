/**
 * What `Agent({ knowledge })` may be. Loading and searching it is in `./knowledge-search`.
 *
 * A store the caller built (`Knowledge`, `KnowledgeBase`, or anything with
 * `search()`) is used as it is, like Python's shared Knowledge instance. An
 * unknown object is refused: treating it as settings gave the agent a new,
 * empty store and no error.
 */
import { KnowledgeBase, type KnowledgeBaseConfig } from '../../knowledge/rag';
import { chunkingConfigOf } from '../../knowledge/chunker-config';
import type { ChunkingConfig } from '../../knowledge/chunking';
import type { KnowledgeConfig } from '../../config';
import type { BaseVectorStore } from '../../integrations/vector/base';
import { notYetHonoured, warnUnknownFields } from '../../utils/parity-notice';
import { ConfiguredKnowledge, isVectorStore, lazyEmbedder, needsConfiguredStore, STORE_SETTINGS, type KnowledgeModels } from './knowledge-store';

/**
 * Anything an agent can look its answers up in. `search()` may return a list
 * of hits or `{ results: [...] }`; a hit is a string or an object with `text`,
 * `memory`, `content` or `document.content`.
 */
export interface AgentKnowledgeStore {
  search(query: string): unknown;
  /** False: look things up only in `agent.query()` and `agent.retrieve()`, not on every turn. */
  readonly autoRetrieve?: boolean;
}

/** Accepted by the `knowledge` option of an Agent. */
export type AgentKnowledgeInput =
  | boolean | string | string[] | KnowledgeBaseConfig | KnowledgeConfig | AgentKnowledgeStore | BaseVectorStore;

export interface ResolvedKnowledge {
  store: AgentKnowledgeStore;
  /** Files, directories, web pages and texts to load into `store` (then a KnowledgeBase or ConfiguredKnowledge) on first use. */
  sources: string[];
  /** The sources and files that are in the store. */
  loaded?: Set<string>;
  /** Why the store could not be used, as it was said last: the same is not said again with each message. */
  failure?: string;
  /** How to split the sources, when the caller said so. */
  chunking?: ChunkingConfig;
  /** The sources being loaded. Turns that run at once wait for the same load. */
  loading?: Promise<void>;
  /** When the store did not take all of them: the time to try again, and how long that was after the last try. */
  retry?: { at: number; wait: number };
}

const STORE_KEYS = ['embeddingProvider', 'similarityThreshold', 'maxResults'];
const UNUSED_KEYS = ['graphRag'];
const CHUNK_KEYS = ['chunkingStrategy', 'chunkSize', 'chunkOverlap', 'chunker'];
const CONFIG_KEYS = new Set([
  ...STORE_KEYS, ...STORE_SETTINGS, ...UNUSED_KEYS, ...CHUNK_KEYS, 'sources', 'topK', 'retrievalK', 'retrievalThreshold', 'config',
]);

/** The settings under their camelCase names. Python's names work as well: `vector_store` is `vectorStore`. */
function namedSettings(knowledge: object): KnowledgeBaseConfig & KnowledgeConfig {
  const settings: Record<string, unknown> = { ...knowledge };
  for (const [key, value] of Object.entries(settings)) {
    const name = key.replace(/_([a-z])/g, (_, letter: string) => letter.toUpperCase());
    if (name === key || !CONFIG_KEYS.has(name)) continue;
    delete settings[key];
    settings[name] ??= value;
  }
  return settings;
}

/** `chunker` wins over the single options, as in Python. Undefined when none is set. */
function chunkingOf(config: KnowledgeBaseConfig & KnowledgeConfig, models?: KnowledgeModels): ChunkingConfig | undefined {
  if (!CHUNK_KEYS.some((key) => (config as Record<string, unknown>)[key] !== undefined)) return undefined;
  const { chunkingStrategy: type, chunkSize: chunk_size, chunkOverlap: chunk_overlap, chunker } = config;
  const chunking = chunkingConfigOf({ type, chunk_size, chunk_overlap, ...chunker }, config.embeddingProvider);
  if (typeof chunking.embeddingModel === 'string') chunking.embeddingModel = lazyEmbedder({ model: chunking.embeddingModel }, models);
  return chunking;
}

function isPathList(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((entry) => typeof entry === 'string');
}

/** Sort a `knowledge` value into a store and the sources still to be loaded. */
export function resolveKnowledgeInput(knowledge: unknown, models?: KnowledgeModels): ResolvedKnowledge | undefined {
  if (knowledge === undefined || knowledge === null || knowledge === false) return undefined;
  if (knowledge === true) return { store: new KnowledgeBase(), sources: [] };
  if (typeof knowledge === 'string') return { store: new KnowledgeBase(), sources: [knowledge] };
  if (isPathList(knowledge)) return { store: new KnowledgeBase(), sources: knowledge };
  if (typeof knowledge === 'object' && !Array.isArray(knowledge)) {
    if (typeof (knowledge as AgentKnowledgeStore).search === 'function') {
      return { store: knowledge as AgentKnowledgeStore, sources: [] };
    }
    if (isVectorStore(knowledge)) return { store: new ConfiguredKnowledge({ vectorStore: knowledge }, models), sources: [] };
    const config = namedSettings(knowledge);
    const keys = Object.keys(config);
    const known = keys.length === 0
      ? Object.getPrototypeOf(knowledge) === Object.prototype
      : keys.some((key) => CONFIG_KEYS.has(key));
    if (known && (config.sources === undefined || isPathList(config.sources))) {
      warnUnknownFields('knowledge', { ...config }, [...CONFIG_KEYS]);
      const { graphRag } = config;
      if (keys.length === 1 && typeof graphRag?.search === 'function') return { store: graphRag, sources: [] };
      const unused = UNUSED_KEYS.filter((key) => (config as Record<string, unknown>)[key] !== undefined);
      if (unused.length > 0) notYetHonoured('Agent', 'knowledge', `Not used yet: ${unused.join(', ')}.`);
      if (needsConfiguredStore(config)) {
        return { store: new ConfiguredKnowledge(config, models), sources: config.sources ?? [], chunking: chunkingOf(config, models) };
      }
      return {
        store: new KnowledgeBase({
          ...config,
          maxResults: config.maxResults ?? config.retrievalK ?? config.topK,
          similarityThreshold: config.similarityThreshold ?? (config.retrievalThreshold || undefined),
        }),
        sources: config.sources ?? [],
        chunking: chunkingOf(config, models),
      };
    }
  }
  throw new TypeError(
    'Agent knowledge: unsupported value. Pass true, a file or directory path (or a list of paths), ' +
    'a KnowledgeBaseConfig ({ embeddingProvider, similarityThreshold, maxResults }), a KnowledgeConfig ' +
    '({ sources, vectorStore, topK }), or a store with search() (such as Knowledge or KnowledgeBase).'
  );
}

// For 1.13.0's deep imports. Not re-exported: that would load the search with every agent.
export const searchKnowledge: typeof import('./knowledge-search').searchKnowledge = async (...args) =>
  (await import('./knowledge-search')).searchKnowledge(...args);
export const warnOfStore: typeof import('./knowledge-search').warnOfStore = async (...args) =>
  (await import('./knowledge-search')).warnOfStore(...args);
