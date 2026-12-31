/** What `knowledge` does in a turn of an Agent: load the sources once, and look up the prompt. Loaded by the first turn that has some. */
import { KnowledgeBase } from '../../knowledge/rag';
import { Logger } from '../../utils/logger';
import { untilAborted } from '../cancelled';
import type { AgentKnowledgeStore, ResolvedKnowledge } from './knowledge-input';
import { ConfiguredKnowledge } from './knowledge-store';

/** Load the sources on first use. */
export function loadKnowledge(input: ResolvedKnowledge): Promise<void> | undefined {
  if (!input.sources.length) return undefined;
  if (input.retry && Date.now() >= input.retry.at) {
    input.retry.at = Infinity; // one try at a time
    input.loading = undefined;
  }
  return (input.loading ??= import('./knowledge-files').then(async ({ loadKnowledgeSources }) => {
    const stored = await loadKnowledgeSources(input);
    const wait = (input.retry?.wait ?? 15_000) * 2;
    input.retry = stored ? undefined : { at: Date.now() + wait, wait };
  }));
}

/** What the knowledge says about `prompt`; '' when it says nothing or cannot be reached. */
export async function retrieveKnowledge(input: ResolvedKnowledge, prompt: string, signal?: AbortSignal): Promise<string> {
  await loadKnowledge(input);
  try {
    const found = await untilAborted(searchKnowledge(input.store, prompt, signal), signal);
    if (!input.retry) input.failure = undefined;
    return found;
  } catch (error) {
    if (signal?.aborted) throw error;
    await warnOfStore(input, 'Knowledge retrieval failed, so replies are given without it', error);
    return '';
  }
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
export async function searchKnowledge(store: AgentKnowledgeStore, query: string, signal?: AbortSignal): Promise<string> {
  // A store of the caller may read a second argument in its own way.
  const found = await (signal && store instanceof ConfiguredKnowledge ? store.search(query, { signal }) : store.search(query));
  if (store instanceof KnowledgeBase) return store.buildContext(found as Parameters<KnowledgeBase['buildContext']>[0]);
  const hits: unknown = Array.isArray(found) ? found : (found as { results?: unknown } | null | undefined)?.results;
  if (!Array.isArray(hits)) return '';
  return hits.map(hitText).filter(Boolean).map((text, i) => `[${i + 1}] ${text}`).join('\n\n');
}
