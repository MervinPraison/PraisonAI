/** The plan of an agent with `planning`, asked for as a question of the agent itself (as in Python). */
import { connectionOf } from '../../llm/openaiClientOptions';
import { PlanningAgent, type Plan } from '../../planning';
import { Logger } from '../../utils/logger';
import { stopReasonFor } from '../finish-reason';
import { askAside } from '../loop/side-requests';
import { writeTokenToStdout, type Agent } from '../simple';
import { plannerCredentials, planningSettings } from './planner-credentials';

/**
 * `print`: whether this run prints. With `verbose` in the settings of `planning`, the plan is printed also when it does not.
 * `call`: what was set for this call. It holds for the plan too, so that the same seed gives the same plan.
 */
export async function draftPlan(agent: Agent, prompt: string, signal: AbortSignal | undefined, print: boolean | 'never', call: { temperature?: number; seed?: number } = {}): Promise<Plan> {
  const [settings, named] = planningSettings(agent.planning);
  const model = named ?? settings.llm;
  const llm = model ?? agent['_modelObject'] ?? agent['llm'];
  const { apiKey, baseURL } = connectionOf(settings);
  const { fetch } = settings;
  const elsewhere = apiKey || baseURL || fetch || (model !== undefined && model !== agent['llm']);
  const connection = elsewhere && typeof llm === 'string' ? {
    ...plannerCredentials(agent['llm'], llm, { apiKey: agent['_apiKey'], baseURL: agent['_baseURL'], fetch: agent['_plainFetch'] }, settings),
    ...(apiKey && { apiKey }), ...(baseURL && { baseURL }), ...(fetch && { fetch }),
  } : undefined;

  const planner = new PlanningAgent({ ...settings, llm });
  return planner.createPlan(prompt, signal, async (messages) => {
    const { text, finishReason } = await askAside(agent, { messages, model, connection, signal, temperature: call.temperature, seed: call.seed });
    // Throws when there is no plan because the model refused, or met its token limit.
    if (stopReasonFor(finishReason, text) === 'length_truncated') {
      await Logger.warn(`Agent ${agent.name}: the plan was cut at the token limit. Raise maxTokens to get all of its steps.`);
    }
    if (print !== 'never' && (settings.verbose ?? print)) writeTokenToStdout(`${text}\n`);
    return text;
  });
}
