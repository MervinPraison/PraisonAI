/**
 * Which of an agent's credentials its planner may use (Python parity:
 * `Agent._planning_model_options`): all of them for a model of the same
 * provider, none for another provider's model.
 */
import { parseModelString } from '../../llm/backend-resolver';

export interface ModelCredentials {
  apiKey?: string;
  baseURL?: string;
  fetch?: typeof fetch;
}

export function plannerCredentials(
  agentModel: string,
  plannerModel: unknown,
  credentials: ModelCredentials,
  planner: ModelCredentials = {}
): ModelCredentials {
  // A model object signs in by itself, and a planner given its own credentials keeps them.
  if (typeof plannerModel !== 'string' || planner.apiKey || planner.baseURL) return {};
  // A bare model name goes to the agent's own server when it has one, as the agent's does.
  const providerOf = (model: string) =>
    credentials.baseURL && !model.includes('/') ? 'openai' : parseModelString(model).providerId;
  return providerOf(plannerModel) === providerOf(agentModel) ? credentials : {};
}
