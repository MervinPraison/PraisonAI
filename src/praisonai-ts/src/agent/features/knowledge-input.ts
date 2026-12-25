/**
 * What `Agent({ knowledge })` may be, and how search hits become prompt text.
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
import { Logger } from '../../utils/logger';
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

/** Say in one line that the store cannot be used, also when quiet, and only once for the same reason. */
export async function warnOfStore(input: ResolvedKnowledge, message: string, error: unknown): Promise<void> {
  const reason = error instanceof Error ? error.message : String(error);
  if (input.failure === reason) return;
  input.failure = reason;
  await Logger.warnAlways(`${message}: ${reason}`);
}

function hitText(hit: any): string {
  if (typeof hit === 'string') return hit;
  const text = hit?.text ?? hit?.memory ?? hit?.content ?? hit?.excerpt ?? hit?.document?.content;
  return typeof text === 'string' ? text : '';
}

/** Search `store` and number the matching texts for the system prompt; '' when nothing matched. */
export async function searchKnowledge(store: AgentKnowledgeStore, query: string): Promise<string> {
  const found = await store.search(query);
  if (store instanceof KnowledgeBase) return store.buildContext(found as Parameters<KnowledgeBase['buildContext']>[0]);
  const hits: unknown = Array.isArray(found) ? found : (found as { results?: unknown } | null | undefined)?.results;
  if (!Array.isArray(hits)) return '';
  return hits.map(hitText).filter(Boolean).map((text, i) => `[${i + 1}] ${text}`).join('\n\n');
}
