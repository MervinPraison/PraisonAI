/**
 * Keeping concurrent iterations and branches apart.
 *
 * Each one runs on its own copy of the workflow context, so a step reads its own
 * item and its own earlier steps. What they wrote goes back to the shared
 * context when all are done, in item order (Python: `_isolate_scope`).
 */

import { supportsRunScope, withRunScope } from '../agent/run-scope';
import { DEFAULT_MAX_PARALLEL_WORKERS } from './patterns';
import type { WorkflowContext } from './index';

/** The conversations agents have inside one iteration or branch. */
interface Fork {
  histories: Map<object, any[]>;
  /** The variables it wrote with `ctx.set()`. */
  written: Set<string>;
  /** The agents that siblings use too. The others carry on with the conversation outside this fork. Default: every agent. */
  shared?: ReadonlySet<object>;
  parent?: Fork;
}

/** Keyed by the fork's context, or by the options that hand a fork to a nested flow. */
const forks = new WeakMap<object, Fork>();
const agentsOfTasks = new WeakMap<object, object>();

/**
 * One agent turn of a step. An agent that several items or branches use at the
 * same time continues its fork's conversation, so they do not read each other
 * (Python: `Agent._fork_history`). The turn is still saved with the agent's session.
 */
export async function chatInScope(agent: any, prompt: string, context?: WorkflowContext): Promise<any> {
  let fork = context && forks.get(context);
  while (fork?.shared && !fork.shared.has(agent)) fork = fork.parent;
  if (!fork || !supportsRunScope(agent)) return agent.chat(prompt);

  let history = fork.histories.get(agent);
  if (!history) {
    let outer = fork.parent;
    while (outer && !outer.histories.has(agent)) outer = outer.parent;
    if (!outer) await agent.initDbSession();
    history = [...(outer?.histories.get(agent) ?? agent.getHistory())];
    fork.histories.set(agent, history);
  }
  const toolRounds: any[] = [];
  const response = await agent.chat(prompt, undefined, undefined, withRunScope(undefined, { history: [...history], branch: true, toolRounds }));
  history.push({ role: 'user', content: prompt }, ...toolRounds, { role: 'assistant', content: response });
  return response;
}

/** Note which agent a step made by `AgentFlow.agent()` runs, for {@link sharedAgents}. */
export function noteStepAgent(step: object, agent: object): void {
  agentsOfTasks.set(step, agent);
}

/** The agent that is this step, or that `AgentFlow.agent()` made it for. */
export function agentOfStep(step: any): object | undefined {
  return typeof step?.chat === 'function' ? step : agentsOfTasks.get(step);
}

/** Every agent a step runs on, including inside nested patterns (Python: `_step_agents`). */
function stepAgents(step: any, found = new Set<object>(), seen = new Set<object>()): Set<object> {
  if (!step || typeof step !== 'object' || seen.has(step)) return found;
  seen.add(step);
  const agent = agentOfStep(step);
  if (agent) return found.add(agent);
  const children = Array.isArray(step) ? step : [
    step.step, step.steps, step.thenSteps, step.elseSteps, step.default, step.workflow, ...Object.values(step.routes ?? {}),
  ];
  for (const child of children) stepAgents(child, found, seen);
  return found;
}

/** The agents that more than one of `branches` runs on. */
export function sharedAgents(branches: readonly unknown[]): Set<object> {
  const used = new Set<object>();
  const shared = new Set<object>();
  for (const branch of branches) {
    const agents = stepAgents(branch);
    for (const agent of agents) if (used.has(agent)) shared.add(agent);
    for (const agent of agents) used.add(agent);
  }
  return shared;
}

/** Let an included flow, run on `to`, continue the conversations of `from`. What it writes is its own until {@link mergeIncluded}. */
export function shareFork(from: object, to: object): void {
  const fork = forks.get(from);
  if (fork) forks.set(to, { ...fork, written: new Set() });
}

/** Note that `ctx.set()` wrote `key`. Only counts inside an iteration or branch. */
export function noteWrite(context: WorkflowContext, key: string): void {
  forks.get(context)?.written.add(key);
}

/** Write the variables of an included flow that finished back to the context that included it. */
export function mergeIncluded(context: WorkflowContext, included: WorkflowContext | undefined): void {
  if (!included) return;
  Object.assign(context.metadata, included.metadata);
  for (const key of forks.get(included)?.written ?? []) noteWrite(context, key);
}

/**
 * A context of its own for one iteration or branch. The copy is one level deep:
 * an object or list stored in the context stays the same object in every copy.
 *
 * @param shared - the agents that need a conversation of their own in here. Default: every agent.
 */
export function forkContext(parent: WorkflowContext, shared?: ReadonlySet<object>): WorkflowContext {
  const stepResults = new Map(parent.stepResults);
  const metadata = { ...parent.metadata };
  const written = new Set<string>();
  const fork: WorkflowContext = {
    ...parent,
    stepResults,
    metadata,
    get: <T = any>(stepName: string) => stepResults.get(stepName)?.output as T | undefined,
    set: (key: string, value: any) => { metadata[key] = value; written.add(key); },
  };
  forks.set(fork, { histories: new Map(), written, shared, parent: forks.get(parent) });
  return fork;
}

/**
 * Write what each fork changed or deleted back to `parent`, in order, so the last item wins
 * whatever finished last. `ctx.set()` counts as a change even when it writes the
 * value the variable had before; `ctx.metadata` only when the value differs.
 *
 * @param own - names that belong to one iteration only, such as the current item.
 */
export function mergeForks(
  parent: WorkflowContext,
  scopes: ReadonlyArray<WorkflowContext | undefined>,
  own: readonly string[] = [],
): void {
  const metadata = { ...parent.metadata };
  const stepResults = new Map(parent.stepResults);
  const outer = forks.get(parent);
  for (const fork of scopes) {
    if (!fork) continue;
    const written = forks.get(fork)?.written;
    for (const [key, value] of Object.entries(fork.metadata)) {
      if (own.includes(key) || (key in metadata && value === metadata[key] && !written?.has(key))) continue;
      parent.metadata[key] = value;
      outer?.written.add(key);
    }
    for (const key of Object.keys(metadata)) {
      if (!own.includes(key) && !Object.prototype.hasOwnProperty.call(fork.metadata, key)) delete parent.metadata[key];
    }
    for (const [name, result] of fork.stepResults) {
      if (result !== stepResults.get(name)) parent.stepResults.set(name, result);
    }
    for (const name of stepResults.keys()) {
      if (!fork.stepResults.has(name)) parent.stepResults.delete(name);
    }
  }
}

/** Python: _effective_workers — clamp by item count and the default cap. */
export function effectiveWorkers(userMax: number | null | undefined, count: number): number {
  if (count <= 0) return 1;
  if (userMax !== null && userMax !== undefined && userMax > 0) {
    return Math.max(1, Math.min(userMax, count));
  }
  return Math.max(1, Math.min(DEFAULT_MAX_PARALLEL_WORKERS, count));
}

/** Run `run(0..count-1)` with at most `workers` at a time; `stopped` ends the hand-out of new ones. */
export async function runPool(
  count: number,
  workers: number,
  run: (index: number) => Promise<void>,
  stopped: () => boolean,
): Promise<void> {
  let next = 0;
  const worker = async (): Promise<void> => {
    while (next < count && !stopped()) await run(next++);
  };
  await Promise.all(Array.from({ length: workers }, () => worker()));
}
