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
  const elsewhere = apiKey || baseURL || fetch || (model !== undefined && model !== a.llm);
  const connection = elsewhere && typeof llm === 'string' ? {
    ...plannerCredentials(a.llm, llm, { apiKey: a._apiKey, baseURL: a._baseURL, fetch: a._plainFetch }, settings),
    ...(apiKey && { apiKey }), ...(baseURL && { baseURL }), ...(fetch && { fetch }),
  } : undefined;
  const planner = new PlanningAgent({ ...settings, llm });
  const show = (text: string) => (print !== 'never' && (settings.verbose ?? print) && writeTokenToStdout(`${text}\n`), text);
  const { temperature, seed } = call;
  if (Array.isArray(settings.tools) ? settings.tools.length : settings.tools) {
    // Python's "Planning Research Agent": it looks things up with these tools, and its answer is the plan.
    await a.ensureAuthCredentials();
    const { Agent } = await import('../simple');
    const own = connection ?? { apiKey: a._apiKey, baseURL: a._baseURL, fetch: a._plainFetch, auth: a.auth };
    const r = new Agent({
      ...own, name: 'Planning Research Agent', llm, tools: settings.tools,
      instructions: 'Research information and create detailed implementation plans.', rules: false, verbose: false, stream: false,
    } as any);
    // What it spends counts for the agent, and the agent's approval rules hold for its tools.
    r['_budget'] = a._budget;
    r['approvalManager'] = a.approvalManager;
    r['configureModel'](r['llm']);
    return planner.createPlan(prompt, signal, async (ms) => show(await r.chat(ms.map((m) => m.content).join('\n\n'), undefined, signal, { temperature, seed } as any)));
  }
  return planner.createPlan(prompt, signal, async (messages) => {
    const { text, finishReason } = await askAside(agent, { messages, model, connection, signal, temperature, seed });
    // Throws when there is no plan because the model refused, or met its token limit.
    if (stopReasonFor(finishReason, text) === 'length_truncated') {
      await Logger.warn(`Agent ${agent.name}: the plan was cut at the token limit. Raise maxTokens to get all of its steps.`);
    }
    return show(text);
  });
}
