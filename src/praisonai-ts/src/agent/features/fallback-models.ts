/**
 * Point an Agent at another model: for one turn when its own model is down
 * (`llm: { model, fallbackModels }`), or for good (`agent.switchModel()`).
 */
import { isVendor, parseModelString } from '../../llm/model-string';
import { isOpenAIHost } from '../../llm/openaiClientOptions';
import { isTransientError } from '../../llm/retry';
import { Logger } from '../../utils/logger';
import { setHidden } from '../../utils/hidden';
import type { Agent } from '../simple';

/** What belongs to the model an agent talks to. */
const MODEL_FIELDS = [
  'llm', '_llmService', 'auth', '_apiKey', '_baseURL', '_fetch', '_plainFetch', '_modelObject', '_backend', '_backendPromise',
  '_backendSource', '_useAISDKBackend', '_fetchWrapped', '_home', '_authPromise',
];

/** Where to ask a model, and who asks. */
export interface Connection { apiKey?: string; baseURL?: string; auth?: string; fetch?: typeof fetch }

/** What the caller gave the agent for one provider, kept while the agent asks another. */
export interface Home extends Connection { providers: string[] }

/** A server of the caller's own is named only by its address: a plain model name stays on it. */
export const providerOf = (model: string, baseURL?: string): string =>
  (baseURL && !model.includes('/') ? 'openai' : parseModelString(model).providerId);

/** Whether the agent talks to a server of the caller's own in OpenAI's format, as with `meta-llama/Llama-3.3-70B` and a `baseURL`. */
function isOnOwnServer(agent: Agent): boolean {
  const baseURL = agent['_baseURL'];
  return agent['_backend']?.providerId === 'openai'
    || Boolean(baseURL && !isOpenAIHost(baseURL)) && !isVendor(providerOf(agent['llm'], baseURL));
}

/**
 * `agent` now asks `model`. The key, the address and the headers are only for the provider they were
 * given for; `connection` takes their place when it is known better.
 */
export function pointAtModel(agent: Agent, model: string, connection?: Connection): void {
  if (typeof model !== 'string' || !model.trim()) throw new TypeError('The model must be a name, such as "gpt-6-luna" or "anthropic/claude-sonnet-5-5".');
  const now: Home = {
    providers: [providerOf(agent['llm'], agent['_baseURL']), ...(isOnOwnServer(agent) ? ['openai'] : [])],
    apiKey: agent['_apiKey'], baseURL: agent['_baseURL'], auth: agent.auth, fetch: agent['_plainFetch'],
  };
  const home = agent['_home'] ?? now;
  const next: Connection = connection ?? [now, home].find(({ providers, baseURL }) => providers.includes(providerOf(model, baseURL)))
    ?? {};
  setHidden(agent, { _apiKey: next.apiKey, _plainFetch: next.fetch ?? agent['_ownFetch'], _home: next === home ? undefined : home });
  agent['_baseURL'] = next.baseURL;
  (agent as { auth?: string }).auth = next.auth;
  agent['_modelObject'] = undefined;
  agent['_backendSource'] = 'legacy';
  agent['wrapFetch']();
  agent['configureModel'](model);
}

/** The model did not answer, and another one may: it is overloaded, out of reach, or gone. */
function isUnavailable(error: any): boolean {
  // Not the model: the journal of a durable run is locked, for example.
  if (error?.code === 'JOURNAL_NOT_WRITTEN') return false;
  return isTransientError(error) || (error?.status ?? error?.statusCode) === 404;
}

/**
 * `run` with the agent, and when its model is unavailable with each of `models`
 * in turn. A stand-in for the agent holds the other model, so turns that run at
 * the same time, and the next turn, still ask the agent's own.
 */
export async function runWithFallback<A extends Agent, T>(
  agent: A, models: readonly string[], run: (agent: A) => Promise<T>, mayRepeat: () => boolean
): Promise<T> {
  let current = agent;
  for (let next = 0; ; next++) {
    try {
      return await run(current);
    } catch (error) {
      if (next >= models.length || !isUnavailable(error) || !mayRepeat()) throw error;
      // What the server said. The advice in the message of the error, such as to set `fallbackModels`, has been taken.
      const { message = error, cause } = (error ?? {}) as { message?: unknown; cause?: { status?: number; message?: string } };
      Logger.warnAlways(`Agent ${current.name}: ${current['llm']} is not available (${cause?.status ? cause.message : message}). Trying ${models[next]}.`);
      current = Object.create(agent);
      pointAtModel(current, models[next]);
    } finally {
      // What the turn wrote on the stand-in belongs to the agent.
      if (current !== agent) {
        for (const [key, value] of Object.entries(current)) if (!MODEL_FIELDS.includes(key)) (agent as any)[key] = value;
      }
    }
  }
}
