/**
 * Point an Agent at another model: for one turn when its own model is down
 * (`llm: { model, fallbackModels }`), or for good (`agent.switchModel()`).
 */
import { parseModelString } from '../../llm/model-string';
import { isTransientError } from '../../llm/retry';
import { Logger } from '../../utils/logger';
import { setHidden } from '../../utils/hidden';
import type { Agent } from '../simple';

/** What belongs to the model an agent talks to. */
const MODEL_FIELDS = [
  'llm', '_llmService', 'auth', '_apiKey', '_baseURL', '_fetch', '_plainFetch', '_modelObject', '_backend', '_backendPromise',
  '_backendSource', '_useAISDKBackend', '_fetchWrapped',
];

/** A server of the caller's own is named only by its address: a plain model name stays on it. */
const providerOf = (model: string, baseURL?: string): string =>
  (baseURL && !model.includes('/') ? 'openai' : parseModelString(model).providerId);

/** `agent` now asks `model`. The key, the address and the headers stay only with the same provider. */
export function pointAtModel(agent: Agent, model: string): void {
  if (typeof model !== 'string' || !model.trim()) throw new TypeError('The model must be a name, such as "gpt-6-luna" or "anthropic/claude-sonnet-5-5".');
  const same = !agent['_modelObject'] && providerOf(agent['llm'], agent['_baseURL']) === providerOf(model, agent['_baseURL']);
  setHidden(agent, { _apiKey: same ? agent['_apiKey'] : undefined, _plainFetch: same ? agent['_plainFetch'] : agent['_ownFetch'] });
  agent['_baseURL'] = same ? agent['_baseURL'] : undefined;
  if (!same) (agent as { auth?: string }).auth = undefined;
  agent['_modelObject'] = undefined;
  agent['_backendSource'] = 'legacy';
  agent['wrapFetch']();
  agent['configureModel'](model);
}

/** The model did not answer, and another one may: it is overloaded, out of reach, or gone. */
function isUnavailable(error: any): boolean {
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
      Logger.warnAlways(`Agent ${current.name}: ${current['llm']} is not available (${(error as Error)?.message ?? error}). Trying ${models[next]}.`);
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
