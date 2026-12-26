/**
 * Which of an agent's credentials its planner may use (Python parity:
 * `Agent._planning_model_options`): all of them for a model of the same
 * provider, none for another provider's model.
 */
import { parseModelString } from '../../llm/model-string';
import { connectionOf } from '../../llm/openaiClientOptions';
import type { PlanningAgentConfig } from '../../planning';
import { notYetHonoured } from '../../utils/parity-notice';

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
  const own = connectionOf(planner);
  if (typeof plannerModel !== 'string' || own.apiKey || own.baseURL) return {};
  // A bare model name goes to the agent's own server when it has one, as the agent's does.
  const providerOf = (model: string) =>
    credentials.baseURL && !model.includes('/') ? 'openai' : parseModelString(model).providerId;
  return providerOf(plannerModel) === providerOf(agentModel) ? credentials : {};
}

/** Python `PLANNING_PRESETS`. None of them changes how one agent plans and runs its steps, in Python neither. */
const PRESETS: ReadonlySet<string> = new Set(['reasoning', 'read_only', 'auto']);

/** The settings of `planning`, and the planner model when it is given as a string. */
export function planningSettings(planning: boolean | string | PlanningAgentConfig): [PlanningAgentConfig, string | undefined] {
  if (typeof planning === 'string') {
    if (!PRESETS.has(planning)) return [{}, planning];
    if (planning !== 'auto') notYetHonoured('Agent', 'planning', `Preset "${planning}" plans like planning: true.`);
    return [{}, undefined];
  }
  if (typeof planning !== 'object' || planning === null) return [{}, undefined];
  for (const name of ['tools', 'reasoning', 'readOnly']) {
    if ((planning as Record<string, unknown>)[name]) notYetHonoured('Agent', `planning.${name}`);
  }
  return [planning, undefined];
}
