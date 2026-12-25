/**
 * What `Agent({ knowledge })` may be, and how search hits become prompt text.
 *
 * A store the caller built (`Knowledge`, `KnowledgeBase`, or anything with
 * `search()`) is used as it is, like Python's shared Knowledge instance. An
 * unknown object is refused: treating it as settings gave the agent a new,
 * empty store and no error.
 */
import { KnowledgeBase, type KnowledgeBaseConfig } from '../../knowledge/rag';
import type { KnowledgeConfig } from '../../config';
import { notYetHonoured } from '../../utils/parity-notice';

/**
 * Anything an agent can look its answers up in. `search()` may return a list
 * of hits or `{ results: [...] }`; a hit is a string or an object with `text`,
 * `memory`, `content` or `document.content`.
 */
export interface AgentKnowledgeStore {
  search(query: string): unknown;
}

/** Accepted by the `knowledge` option of an Agent. */
export type AgentKnowledgeInput =
  | boolean | string | string[] | KnowledgeBaseConfig | KnowledgeConfig | AgentKnowledgeStore;

export interface ResolvedKnowledge {
  store: AgentKnowledgeStore;
  /** Files and directories to load into `store` (then a KnowledgeBase) on first use. */
  sources: string[];
}

const STORE_KEYS = ['embeddingProvider', 'similarityThreshold', 'maxResults'];
const UNUSED_KEYS = ['rerank', 'chunkingStrategy', 'chunkSize', 'chunkOverlap', 'vectorStore', 'graphRag'];
const CONFIG_KEYS = new Set([...STORE_KEYS, ...UNUSED_KEYS, 'sources', 'topK']);

function isPathList(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((entry) => typeof entry === 'string');
}

/** Sort a `knowledge` value into a store and the sources still to be loaded. */
export function resolveKnowledgeInput(knowledge: unknown): ResolvedKnowledge | undefined {
  if (knowledge === undefined || knowledge === null || knowledge === false) return undefined;
  if (knowledge === true) return { store: new KnowledgeBase(), sources: [] };
  if (typeof knowledge === 'string') return { store: new KnowledgeBase(), sources: [knowledge] };
  if (isPathList(knowledge)) return { store: new KnowledgeBase(), sources: knowledge };
  if (typeof knowledge === 'object' && !Array.isArray(knowledge)) {
    if (typeof (knowledge as AgentKnowledgeStore).search === 'function') {
      return { store: knowledge as AgentKnowledgeStore, sources: [] };
    }
    const config = knowledge as KnowledgeBaseConfig & KnowledgeConfig;
    const keys = Object.keys(config);
    const known = keys.length === 0
      ? Object.getPrototypeOf(config) === Object.prototype
      : keys.some((key) => CONFIG_KEYS.has(key));
    if (known && (config.sources === undefined || isPathList(config.sources))) {
      const unused = UNUSED_KEYS.filter((key) => (config as Record<string, unknown>)[key] !== undefined);
      if (unused.length > 0) notYetHonoured('Agent', 'knowledge', `Not used yet: ${unused.join(', ')}.`);
      return {
        store: new KnowledgeBase({ ...config, maxResults: config.maxResults ?? config.topK }),
        sources: config.sources ?? [],
      };
    }
  }
  throw new TypeError(
    'Agent knowledge: unsupported value. Pass true, a file or directory path (or a list of paths), ' +
    'a KnowledgeBaseConfig ({ embeddingProvider, similarityThreshold, maxResults }), a KnowledgeConfig ' +
    '({ sources, topK }), or a store with search() (such as Knowledge or KnowledgeBase).'
  );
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
