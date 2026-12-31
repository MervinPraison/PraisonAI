/**
 * The model that coordinates a team: the hierarchical manager and the planner.
 *
 * They are no member of the team, so they have no key of their own. They sign in
 * the way the members do, under the rule of `plannerCredentials`: a key only ever
 * goes to the provider it belongs to.
 */
import { getEnv } from '../llm/openaiClientOptions';
import { parseModelString } from '../llm/model-string';
import { resolveDefaultModel } from '../llm/default-model';
import type { Agent, SimpleAgentConfig } from './simple';
import type { AgentModelInput } from './features/model-input';
import { plannerCredentials, type ModelCredentials } from './features/planner-credentials';

/** The part of an Agent's options that says which model it asks, and how it signs in. */
export type CoordinatorModel = Pick<SimpleAgentConfig, 'llm' | 'apiKey' | 'baseURL' | 'fetch' | 'auth'>;

interface Member {
  llm: string;
  own?: SimpleAgentConfig['llm'];
  credentials: ModelCredentials;
  auth?: string;
}

function memberOf(agent: Agent): Member {
  return {
    llm: agent['llm'], auth: agent.auth, own: agent['_modelObject'],
    credentials: { apiKey: agent['_apiKey'], baseURL: agent['_baseURL'], fetch: agent['_plainFetch'] },
  };
}

/**
 * @param asked - the model the caller named. Without one it is `OPENAI_MODEL_NAME`, then the
 *   default model; when no member could sign in there, it is the first member's own model.
 */
export function coordinatorModel(agents: readonly Agent[], asked: AgentModelInput | undefined): CoordinatorModel {
  const members = agents.map(memberOf).filter((member) => typeof member.llm === 'string');
  const wanted = asked ?? (getEnv('OPENAI_MODEL_NAME')?.trim() || undefined);
  const model = wanted ?? resolveDefaultModel();

  if (wanted === undefined && members.length > 0) {
    const { providerId } = parseModelString(model as string);
    const reachesDefault = ({ llm, own, auth, credentials: { apiKey, baseURL } }: Member): boolean =>
      !own && !auth && !baseURL && (!apiKey || parseModelString(llm).providerId === providerId);
    if (!members.some(reachesDefault)) {
      const [{ llm, own, auth, credentials }] = members;
      return own ? { llm: own } : { llm, auth, ...credentials };
    }
  }

  // Settings without a key, such as `{ model, temperature }`, use the members' too.
  const settings = typeof model === 'object' ? model as { model?: unknown } & ModelCredentials : {};
  const name = typeof model === 'string' ? model : settings.model;
  const candidates = members.filter(({ own, auth }) => !own && !auth);
  const ordered = [
    ...candidates.filter(({ llm }) => llm === name),
    ...candidates.filter(({ credentials }) => !credentials.baseURL),
    ...candidates,
  ];
  for (const { llm, credentials } of ordered) {
    // The same object comes back when the member's provider is the one asked for.
    if (plannerCredentials(llm, name, credentials, settings) === credentials) return { llm: model, ...credentials };
  }
  return { llm: model };
}
