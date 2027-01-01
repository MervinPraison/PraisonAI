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
  const a: any = agent, model = named ?? settings.llm, llm = model ?? a._modelObject ?? a.llm;
  const { apiKey, baseURL } = connectionOf(settings), { fetch } = settings;
  const creds = () => (typeof llm === 'string' ? {
    ...plannerCredentials(a.llm, llm, { apiKey: a._apiKey, baseURL: a._baseURL, fetch: a._plainFetch }, settings),
    ...(apiKey && { apiKey }), ...(baseURL && { baseURL }), ...(fetch && { fetch }),
  } : undefined);

  if (Array.isArray(settings.tools) && settings.tools.length > 0) {
    await a.ensureAuthCredentials();
    const planner = new PlanningAgent({ ...settings, llm, ...creds(), verbose: print !== 'never' && Boolean(settings.verbose ?? print) });
    // Share the owning agent's budget so planner tool-loop tokens, USD cost, DB run usage, and maxBudget are metered together.
    (planner as any)._sharedBudget = a._budget;
    return planner.createPlan(prompt, signal, undefined, { temperature: call.temperature, seed: call.seed });
  }

  const connection = apiKey || baseURL || fetch || (model !== undefined && model !== a.llm) ? creds() : undefined;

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
