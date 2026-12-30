/**
 * What an agent asks a model outside its main turn: a critique of its answer, a plan, a summary of
 * old turns, a skill review, facts to learn, an answer from its knowledge. Every such question goes
 * through {@link askAside}, so each has the key, address, `fetch`, ids, budget, hooks, trace,
 * retries and fallback models of the agent.
 */
import type { LLMProvider } from '../../llm/providers/types';
import { Logger } from '../../utils/logger';
import { pointAtModel, providerOf, type Connection } from '../features/fallback-models';
import { resolveModelInput } from '../features/model-input';
import { withTurnSeed } from '../run-scope';
import type { Agent } from '../simple';
import { untilAnswered } from './try-again';
import type { ModelReply, ModelRequest } from './types';

export interface SideRequest extends Omit<ModelRequest, 'onToken' | 'watchObject' | 'wrapUp' | 'mayBeEmpty'> {
  /** Another model than the agent's own (Python's `reflect_llm` and the `llm` of a feature), by name or as an object. */
  model?: string | LLMProvider;
  /** Where to ask `model`, when the agent's own rules are not to decide that. */
  connection?: Connection;
  /** The seed of the call that this question belongs to. */
  seed?: number;
}

/** Ask one question, not streamed. Nothing of it is printed. */
export async function askAside(agent: Agent, { model, connection, seed, ...request }: SideRequest): Promise<ModelReply> {
  // A question can come before the first turn.
  await agent['ensureAuthCredentials']();
  if (connection || (model !== undefined && model !== agent['llm'])) agent = standInFor(agent, model, connection);
  const ask = () => Logger.quietly(() => untilAnswered(agent, async (current) => {
    await current['ensureAuthCredentials']();
    return current['portToOwnModel']().ask({ ...request, temperature: request.temperature ?? current['defaultTemperature'], mayBeEmpty: true });
  }, () => !request.signal?.aborted, request.signal));
  return seed === undefined ? ask() : withTurnSeed(agent, seed, ask);
}

/** `agent` for one question to another model: what it spends and sends is still counted and marked as the agent's own. */
function standInFor(agent: Agent, model: SideRequest['model'], connection?: Connection): Agent {
  const { name = agent['llm'], provider } = resolveModelInput('llm', model, () => agent['modelObjectSettings']());
  const baseURL = agent['_baseURL'];
  // The agent's own server may be a gateway: it is asked for every model that OpenAI's protocol reaches.
  if (!connection && baseURL && providerOf(name, baseURL) === 'openai') {
    connection = { apiKey: agent['_apiKey'], baseURL, auth: agent.auth, fetch: agent['_plainFetch'] };
  }
  const other: Agent = Object.create(agent);
  // The caller chose this model, so no other one answers in its place.
  if (agent['_llmConfig']) other['_llmConfig'] = { ...agent['_llmConfig'], fallbackModels: undefined };
  pointAtModel(other, name, connection);
  if (provider) {
    other['_modelObject'] = provider;
    other['configureModel'](name);
  }
  return other;
}
