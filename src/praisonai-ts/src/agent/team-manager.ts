/**
 * The hierarchical manager loop: `AgentTeam({ process: 'hierarchical', managerLlm })`.
 *
 * Python parity: `praisonaiagents/process/process.py::Process.hierarchical`. A
 * synthetic "Manager" agent, running on `manager_llm`, is shown the status of
 * every real task and answers with `{task_id, agent_name, action}`. The team
 * executes what it names, re-prompts on an invalid pick, and stops on
 * `action: "stop"`, on max iterations, or when every task is accounted for.
 *
 * The bounds are Python's, and they exist because each one was a hang: a task
 * that ends "failed" is a valid id that never becomes "completed", so without
 * the per-task re-selection cap the manager can re-delegate it forever.
 */

import { jsonIn } from '../schema/json-in-text';
import { Logger } from '../utils/logger';
import type { CoordinatorModel } from './team-model';
import type { Agent, AgentChatOptions } from './simple';
import type { TeamTaskStatus } from './team-options';
import type { AgentUsageDetails } from './features/budget';

/** MAX invalid selections before the loop gives up (Python: MAX_INVALID_SELECTIONS). */
const MAX_INVALID_SELECTIONS = 3;
/** MAX times one failed task may be re-delegated (Python: MAX_TASK_RESELECTIONS). */
const MAX_TASK_RESELECTIONS = 3;

/** What the manager is told about one task. */
export interface ManagerTaskView {
  task_id: number;
  name: string;
  description: string;
  status: TeamTaskStatus;
  agent: string;
}

/** The manager's answer. Python parity: ManagerInstructions. */
export interface ManagerInstructions {
  task_id: number;
  agent_name: string;
  action: string;
}

/** JSON schema pinned on the manager's reply. Python parity: output_pydantic=ManagerInstructions. */
export const MANAGER_INSTRUCTIONS_SCHEMA = {
  type: 'object',
  properties: {
    task_id: { type: 'integer' },
    agent_name: { type: 'string' },
    action: { type: 'string', enum: ['execute', 'stop'] },
  },
  required: ['task_id', 'agent_name', 'action'],
  additionalProperties: false,
} as const;

/** Asks the manager or the planner of a team, or gives what it said before the run was cut off. */
export type CoordinatorTurn = (agent: Agent, prompt: string, ask: (options?: AgentChatOptions) => Promise<string>) => Promise<string>;

/** Everything the loop needs from the team, so this module never touches team state directly. */
export interface HierarchicalOptions {
  /** Model the Manager agent runs on, and how it signs in. Python parity: manager_llm. */
  manager: CoordinatorModel;
  /** Iteration ceiling. Python parity: max_iter. */
  maxIter: number;
  verbose: boolean;
  /** Cancels the manager's own model calls. */
  signal?: AbortSignal;
  /** A fresh view of every delegable task, read once per iteration. */
  snapshot: () => ManagerTaskView[];
  /** Names of the agents the manager may delegate to. */
  agentNames: string[];
  /** Point a task at a different agent, by the name the manager chose. */
  assignAgent: (taskId: number, agentName: string) => void;
  /** Run one task and leave its status updated. */
  runTask: (taskId: number) => Promise<void>;
  /**
   * Ask the manager. Defaults to a "Manager" Agent on `manager`; injectable
   * so a caller (or a test) can supply the decision without a model.
   */
  ask?: (prompt: string) => Promise<string>;
  /** Told what the Manager agent has used, when the run ends. */
  onManagerUsage?: (name: string, usage: AgentUsageDetails) => void;
  /** Set with `durable`: what the manager said is written down. */
  coordinate?: CoordinatorTurn;
  /** Set with `durable`: the last answer of the manager cannot be used, so it is asked again when the run goes on. */
  unusable?: () => Promise<void>;
}

/** Why the loop stopped. Useful to callers and to tests. */
export type HierarchicalOutcome = 'completed' | 'stopped' | 'max-iterations';

/** A manager that cannot do its job ends the run: tasks nobody handed out must not look like empty answers. */
function managerFailed(reason: string, cause?: unknown): Error {
  return Object.assign(new Error(`The manager of the team failed: ${reason}`), cause !== undefined && { cause });
}

/** Build the Manager agent Python creates for a hierarchical run. */
async function createManagerAsk(
  { manager: model, verbose, signal, coordinate = (_agent, _prompt, ask) => ask() }: HierarchicalOptions,
): Promise<{ ask: (prompt: string) => Promise<string>; manager: Agent }> {
  const { Agent } = await import('./simple');
  const manager = new Agent({
    name: 'Manager',
    role: 'Project manager',
    goal: 'Manage the entire flow of tasks and delegate them to the right agent',
    backstory: 'Expert project manager to coordinate tasks among agents',
    instructions: 'Decide the order of tasks and which agent executes them',
    ...model,
    verbose,
    markdown: true,
    stream: false,
  });
  const ask = (prompt: string) => coordinate(manager, prompt, (options) =>
    manager.chat(prompt, undefined, signal, { ...options, outputJson: MANAGER_INSTRUCTIONS_SCHEMA as unknown as Record<string, any> })
      // parseManagerInstructions() also reads a reply that only comes close to the schema.
      .catch((error) => { if (error?.code === 'INVALID_OUTPUT') return error.partialText; throw error; }));
  return { ask, manager };
}

/** Pull the manager's JSON out of a reply that may be fenced or padded with prose. */
export function parseManagerInstructions(reply: string): ManagerInstructions | null {
  const parsed = jsonIn(reply)?.value;
  if (!parsed || typeof parsed !== 'object') return null;
  const taskId = Number(parsed.task_id ?? parsed.taskId);
  const action = String(parsed.action ?? 'execute');
  if (!Number.isFinite(taskId) && action.toLowerCase() !== 'stop') return null;
  return { task_id: taskId, agent_name: String(parsed.agent_name ?? parsed.agentName ?? ''), action };
}

/**
 * Run the tasks under manager supervision. Returns why the loop ended; task
 * results are left on the team through the `runTask` callback.
 *
 * @throws when the manager's model call fails, or it keeps giving answers that cannot be used.
 */
export async function runHierarchical(options: HierarchicalOptions): Promise<HierarchicalOutcome> {
  if (options.ask) return superviseTasks(options, options.ask);
  const { ask, manager } = await createManagerAsk(options);
  try {
    return await superviseTasks(options, ask);
  } finally {
    options.onManagerUsage?.(manager.name, manager.usageDetails);
  }
}

async function superviseTasks(options: HierarchicalOptions, ask: (prompt: string) => Promise<string>): Promise<HierarchicalOutcome> {
  const excluded = new Set<number>();
  const counted = new Set<number>();
  const failedReselects = new Map<number, number>();
  const initial = options.snapshot();
  const total = initial.length;
  for (const view of initial) if (view.status === 'completed') counted.add(view.task_id);

  let invalidSelections = 0;
  let errorContext = '';
  let iteration = 0;

  while (counted.size < total) {
    iteration += 1;
    if (iteration > options.maxIter) {
      await Logger.debug(`Max iteration limit ${options.maxIter} reached, ending hierarchical process.`);
      return 'max-iterations';
    }

    const summary = options.snapshot().filter((view) => !excluded.has(view.task_id));
    const prompt = `
Here is the current status of all tasks except yours (manager_task):
${JSON.stringify(summary, null, 2)}

Provide a JSON with the structure:
{
   "task_id": <int>,
   "agent_name": "<string>",
   "action": "<execute or stop>"
}
` + errorContext;

    let reply: string;
    try {
      reply = await ask(prompt);
    } catch (error) {
      if (options.signal?.aborted || (error as Error | undefined)?.name === 'BudgetExceededError') throw error;
      throw managerFailed((error as Error | undefined)?.message ?? String(error), error);
    }
    const instructions = parseManagerInstructions(reply);
    if (!instructions) {
      await options.unusable?.();
      throw managerFailed('its reply was not the requested JSON.');
    }

    if (instructions.action.toLowerCase() === 'stop') {
      await Logger.debug('Manager decided to stop task execution');
      return 'stopped';
    }

    const selected = instructions.task_id;
    const known = summary.some((view) => view.task_id === selected);
    if (!known) {
      invalidSelections += 1;
      if (invalidSelections > MAX_INVALID_SELECTIONS) {
        await options.unusable?.();
        throw managerFailed(`it chose a task that does not exist ${invalidSelections} times in a row.`);
      }
      const validIds = summary.map((view) => view.task_id);
      errorContext =
        `\n\n[ERROR] Your previous selection of task_id=${selected} was invalid. ` +
        `Valid task IDs are: ${JSON.stringify(validIds)}. Never select manager_task. ` +
        `Please select again from the valid options.`;
      continue;
    }

    invalidSelections = 0;
    errorContext = '';

    if (instructions.agent_name && options.agentNames.includes(instructions.agent_name)) {
      options.assignAgent(selected, instructions.agent_name);
    }

    const before = summary.find((view) => view.task_id === selected)!;
    if (before.status === 'failed') {
      const seen = (failedReselects.get(selected) ?? 0) + 1;
      failedReselects.set(selected, seen);
      if (seen > MAX_TASK_RESELECTIONS) {
        await Logger.error(`Task ${selected} failed ${seen} times; excluding from further delegation.`);
        excluded.add(selected);
        counted.add(selected);
        continue;
      }
    }

    if (before.status === 'completed') {
      await Logger.warn(`Manager re-selected already-completed task ${selected}; ignoring re-selection.`);
      counted.add(selected);
      continue;
    }

    await options.runTask(selected);
    const after = options.snapshot().find((view) => view.task_id === selected);
    if (after?.status === 'completed') counted.add(selected);
  }

  return 'completed';
}
