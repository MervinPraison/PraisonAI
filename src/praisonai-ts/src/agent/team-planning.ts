/**
 * Planning mode for AgentTeam: `AgentTeam({ planning: true })`.
 *
 * Python parity: `AgentTeam._run_with_planning`. The team's task descriptions
 * are joined into one request, a planner that knows the members turns that into a
 * Plan, the plan is approved (or the run is abandoned), a TodoList tracks it, and
 * the plan's steps -- not the original tasks -- are what actually run.
 */

import { Plan, PlanStep, TodoItem, TodoList } from '../planning';
import { notYetHonoured } from '../utils/parity-notice';
import type { AgentModelInput } from './features/model-input';
import type { AgentUsageDetails } from './features/budget';
import type { Agent, SimpleAgentConfig } from './simple';
import type { Task, TaskConfig } from './types';
import type { CoordinatorTurn } from './team-manager';
import type { CoordinatorModel } from './team-model';
import type { TeamTaskStatus } from './team-options';

/** Python parity: MultiAgentPlanningConfig. */
export interface TeamPlanningSettings {
  /** Whether planning mode is on at all. */
  enabled: boolean;
  /** Model the planner runs on. Python parity: planning_llm (default gpt-6-luna). */
  llm: AgentModelInput;
  /** False while `llm` is only the default. */
  llmNamed?: boolean;
  /** Tools the planner may use to look things up first. Python parity: tools. */
  tools?: SimpleAgentConfig['tools'];
  /** Python parity: auto_approve_plan. */
  autoApprove: boolean;
  /** Custom approval. Python parity: ApprovalCallback(approve_fn=...). */
  approveFn?: (plan: Plan) => boolean | Promise<boolean>;
  /** Called when a plan is rejected. Python parity: ApprovalCallback(on_reject=...). */
  onReject?: (plan: Plan) => void;
}

/** The value `AgentTeam({ planning })` accepts. */
export type TeamPlanningInput =
  | boolean
  | string
  | Partial<Omit<TeamPlanningSettings, 'enabled' | 'llmNamed'>>
  | [string, Partial<Omit<TeamPlanningSettings, 'enabled' | 'llmNamed'>>];

const DEFAULT_PLANNING_LLM = 'gpt-6-luna';

/** Resolve `planning` into planner settings. A string is the planner's model. */
export function resolveTeamPlanning(value: unknown): TeamPlanningSettings {
  const off: TeamPlanningSettings = { enabled: false, llm: DEFAULT_PLANNING_LLM, autoApprove: false };
  if (value === undefined || value === null || value === false) return off;
  if (value === true) return { ...off, enabled: true };
  if (typeof value === 'string') return { ...off, enabled: true, llm: value, llmNamed: true };

  // Collected as the value is read so the notice has one call site, at the end.
  let unusable: string | undefined;
  let settings: TeamPlanningSettings = { ...off, enabled: true };

  const merge = (source: Record<string, unknown>): void => {
    const llm = source.llm ?? source.model;
    if (typeof llm === 'string' || (typeof llm === 'object' && llm !== null)) Object.assign(settings, { llm, llmNamed: true });
    const autoApprove = source.autoApprove ?? source.auto_approve;
    if (typeof autoApprove === 'boolean') settings.autoApprove = autoApprove;
    const approveFn = source.approveFn ?? source.approve_fn;
    if (typeof approveFn === 'function') settings.approveFn = approveFn as TeamPlanningSettings['approveFn'];
    const onReject = source.onReject ?? source.on_reject;
    if (typeof onReject === 'function') settings.onReject = onReject as TeamPlanningSettings['onReject'];
    if (source.tools) settings.tools = source.tools as TeamPlanningSettings['tools'];
    // Python stores reasoning= on its planner and never reads it.
    if (source.reasoning !== undefined) {
      unusable = 'planning.reasoning does nothing in Python either; the rest of the planning config is applied.';
    }
  };

  if (Array.isArray(value)) {
    const [preset, overrides] = value as [unknown, unknown];
    if (typeof preset === 'string') Object.assign(settings, { llm: preset, llmNamed: true });
    if (overrides && typeof overrides === 'object') merge(overrides as Record<string, unknown>);
  } else if (typeof value === 'object') {
    merge(value as Record<string, unknown>);
  } else {
    settings = off;
    unusable = `A ${typeof value} is not a planning config; pass true, a planner model name, or an object with llm / autoApprove / approveFn.`;
  }

  if (unusable) notYetHonoured('AgentTeam', 'planning', unusable);
  return settings;
}

/** What the planner is told about the work. */
export interface PlanRequest {
  /** The task descriptions, as one request. */
  request: string;
  /** What `start(content)` was given. */
  content?: string;
  members: readonly Agent[];
}

function planPrompt({ request, content, members }: PlanRequest): string {
  const agents = members.map((agent) => {
    const about = agent.getInstructions?.().replace(/\s+/g, ' ').trim() ?? '';
    return `- ${agent.name}: ${about.length > 300 ? `${about.slice(0, 297)}...` : about}`;
  });
  return `Create a step-by-step plan for: ${request}
${content ? `\nContext: ${content}\n` : ''}
Agents that can do the work:
${agents.join('\n')}

Give every step to the agent that fits it best. Return ONLY a JSON object:
{"steps": [{"description": "What to do", "agent": "Name of the agent", "dependencies": ["step_0"]}]}
"dependencies" names the steps whose results the step needs, counted from step_0. Leave it empty when it needs none.`;
}

/** The JSON plan that was asked for, or a numbered list, which smaller models answer with. */
function parsePlan(name: string, reply: string): Plan {
  const plan = new Plan({ name });
  const steps = jsonSteps(reply)
    ?? reply.split('\n').flatMap((line) => line.trim().match(/^\d+[.)]\s*(.+)/)?.[1].trim() ?? []);
  const read = steps.flatMap((step): Array<{ step: PlanStep; needs: unknown }> => {
    const { description, agent, dependencies } = typeof step === 'string'
      ? { description: step, agent: undefined, dependencies: undefined }
      : (step ?? {}) as Record<string, unknown>;
    if (typeof description !== 'string' || !description.trim()) return [];
    return [{ step: new PlanStep({ description: description.trim(), metadata: typeof agent === 'string' ? { agent } : {} }), needs: dependencies }];
  });
  read.forEach(({ step, needs }, index) => {
    // A step can only wait for one before it.
    step.dependencies = read.slice(0, index).filter((_, i) => Array.isArray(needs) && needs.includes(`step_${i}`)).map((other) => other.step.id);
    plan.addStep(step);
  });
  return plan;
}

function jsonSteps(reply: string): unknown[] | undefined {
  try {
    const parsed = JSON.parse(reply.slice(reply.indexOf('{'), reply.lastIndexOf('}') + 1));
    return Array.isArray(parsed?.steps) ? parsed.steps : undefined;
  } catch {
    return undefined;
  }
}

/**
 * Ask the planner for a plan. Returns null when it produced no steps, which
 * Python treats as "planning failed, fall back to normal execution".
 */
export async function createTeamPlan(
  settings: TeamPlanningSettings, model: CoordinatorModel, asked: PlanRequest, verbose: boolean, signal?: AbortSignal,
  onUsage?: (name: string, usage: AgentUsageDetails) => void, coordinate: CoordinatorTurn = (_agent, _prompt, ask) => ask(),
): Promise<Plan | null> {
  const { Agent } = await import('./simple');
  const planner = new Agent({
    name: 'PlanningAgent',
    instructions: 'You are an expert planning specialist. You break a request down into clear steps and give each one to the right agent.',
    ...model,
    tools: settings.tools,
    verbose,
    markdown: false,
    stream: false,
  });
  const prompt = planPrompt(asked);
  const reply = await coordinate(planner, prompt, (options) => planner.chat(prompt, undefined, signal, options)).finally(() => onUsage?.(planner.name, planner.usageDetails));
  const plan = parsePlan(asked.request, reply);
  return plan.steps.length > 0 ? plan : null;
}

/** One of the team's own tasks, and the agent it belongs to. */
export interface PlannedFrom {
  task?: Task;
  agent?: Agent;
}

/**
 * The tasks that carry out `plan`.
 *
 * Python parity: `_build_plan_tasks` -- a step runs on the agent the planner named (else the
 * first member) and keeps the settings of that agent's own task. A person's review and the output
 * file are kept too: a team that plans must not skip a sign-off or lose a file.
 */
export function planTasks(
  plan: Plan, members: readonly Agent[], originals: readonly PlannedFrom[], create: (config: TaskConfig) => Task,
): Task[] {
  const named = (name: unknown): Agent | undefined => {
    const wanted = String(name ?? '').trim().toLowerCase();
    return members.find((agent) => agent.name.toLowerCase() === wanted);
  };
  const agents = plan.steps.map((step) => named(step.metadata.agent) ?? members[0]);
  const configs = plan.steps.map((step, index): TaskConfig => {
    const task = originals.find(({ agent, task: own }) => own && agent?.name === agents[index]?.name)?.task;
    return {
      name: `Plan Step ${index + 1}`,
      description: step.description,
      expected_output: '',
      agent: agents[index],
      ...(task && {
        tools: task.tools,
        memory: task.memory,
        onTaskComplete: task.onTaskComplete ?? task.callback,
        guardrails: task.guardrail,
        humanInput: task.humanInput,
        humanReviewPrompt: task.humanReviewPrompt,
        maxRetries: task.hasOwnRetryLimit ? task.maxRetries : undefined,
        retryDelay: task.retryDelay,
        maxRetryDelay: task.maxRetryDelay,
        outputJson: task.outputJson,
        outputPydantic: task.outputPydantic,
        config: task.config,
        variables: task.variables,
      }),
    };
  });
  // A file gets the last answer of the agent whose task named it.
  for (const { task, agent } of originals) {
    if (!task?.outputFile && !task?.humanInput) continue;
    const last = agent ? agents.map((one) => one?.name).lastIndexOf(agent.name) : -1;
    const config = configs[last >= 0 ? last : configs.length - 1];
    if (task.outputFile) Object.assign(config, { outputFile: task.outputFile, createDirectory: task.createDirectory });
    if (task.humanInput && last < 0) Object.assign(config, { humanInput: true, humanReviewPrompt: task.humanReviewPrompt });
  }

  const tasks: Task[] = [];
  configs.forEach((config, index) => {
    const needed = plan.steps[index].dependencies.map((id) => tasks[plan.steps.findIndex((step) => step.id === id)]);
    tasks.push(create({ ...config, dependencies: needed }));
  });
  return tasks;
}

/** Bring the plan and its todo list up to date with the tasks that carried it out. */
export function recordPlanProgress(plan: Plan, todos: TodoList | undefined, tasks: ReadonlyArray<{ status: TeamTaskStatus }>): void {
  tasks.forEach(({ status }, index) => {
    const step = plan.steps[index];
    if (status === 'completed') { step?.complete(); todos?.items[index]?.complete(); }
    else if (status === 'failed') step?.fail();
    else if (status === 'cancelled') step?.cancel();
  });
  if (plan.steps.every((step) => step.status === 'completed')) plan.complete();
}

/**
 * Decide whether the plan may run.
 *
 * Python parity: `ApprovalCallback.__call__` -- auto_approve wins, then a
 * custom approve_fn, then the interactivity rule: a non-interactive process
 * (CI, a script, a test) approves, and an interactive one needs a yes. Python
 * refuses there without asking; here the terminal asks.
 */
export async function approveTeamPlan(settings: TeamPlanningSettings, plan: Plan, signal?: AbortSignal): Promise<boolean> {
  if (settings.autoApprove) return true;
  const interactive = typeof process !== 'undefined' && !!(process.stdin as { isTTY?: boolean } | undefined)?.isTTY;
  if (!settings.approveFn && !interactive) return true;
  const approved = (settings.approveFn ? await settings.approveFn(plan) : await askOnTerminal(plan, signal)) === true;
  if (!approved && settings.onReject) settings.onReject(plan);
  return approved;
}

async function askOnTerminal(plan: Plan, signal?: AbortSignal): Promise<boolean> {
  const { createCLIApprovalPrompt } = await import('../ai/tool-approval');
  const steps = plan.steps.map(({ description, metadata }, i) => `  ${i + 1}. ${description}${metadata.agent ? ` (${metadata.agent})` : ''}`);
  const ask = createCLIApprovalPrompt({ promptMessage: () => `\nThe team plans to do this:\n${steps.join('\n')}\n\nRun this plan? (y/n): ` });
  return ask({ requestId: plan.id, toolInvocationId: plan.id, toolName: 'team_plan', input: undefined, timestamp: Date.now() }, { signal });
}

/** The todo list Python builds from a plan so progress is trackable. */
export function todoListFromPlan(plan: Plan): TodoList {
  const todos = new TodoList(plan.name);
  for (const step of plan.steps) {
    todos.add(new TodoItem({ content: step.description, metadata: { stepId: step.id } }));
  }
  return todos;
}
