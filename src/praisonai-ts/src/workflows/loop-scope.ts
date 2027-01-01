/**
 * Keeping concurrent iterations and branches apart.
 *
 * Each one runs on its own copy of the workflow context, so a step reads its own
 * item and its own earlier steps. What they wrote goes back to the shared
 * context when all are done, in item order (Python: `_isolate_scope`).
 */

import { runScopeOf, supportsRunScope, withRunScope, withRunStep } from '../agent/run-scope';
import type { Agent } from '../agent/simple';
import { startMember } from '../agent/team-run';
import type { Task as TeamTask } from '../agent/types';
import { linkAbortSignal } from '../utils/abort-link';
import { DEFAULT_MAX_PARALLEL_WORKERS } from './patterns';
import type { FlowEvent, FlowWatch, WatchedStep } from './flow-run';
import type { StepResult, WorkflowContext } from './index';

/** The conversations agents have inside one iteration or branch. */
interface Fork {
  histories: Map<object, any[]>;
  /** The variables it wrote with `ctx.set()`. */
  written: Set<string>;
  /** The agents that siblings use too. The others carry on with the conversation outside this fork. Default: every agent. */
  shared?: ReadonlySet<object>;
  /** The run belongs to one of many callers: see {@link separateRun}. */
  separate?: boolean;
  /** The variables outside: an object in them is the same one in every iteration or branch. */
  outside?: Record<string, any>;
  parent?: Fork;
}

/** Keyed by the fork's context, or by the options that hand a fork to a nested flow. */
const forks = new WeakMap<object, Fork>();
const agentsOfTasks = new WeakMap<object, object>();

/** The agent whose name a step without one goes by, for a step that has a number behind it (`writer_3`), and for its result. */
const namesakes = new WeakMap<object, string>();

/** What watches the run of a context, and the step at work in it. One context works on one step at a time. */
const watched = new WeakMap<object, { watch: FlowWatch; step?: WatchedStep }>();

export function watchOf(context: object): FlowWatch | undefined {
  return watched.get(context)?.watch;
}

export function setWatch(context: object, watch: FlowWatch | undefined): void {
  if (watch) watched.set(context, { watch });
}

/** `context` for one attempt at a step, which stops on `signal` instead. */
export function withStepSignal(context: WorkflowContext, signal: AbortSignal): WorkflowContext {
  const attempt = { ...context, signal };
  const entry = watched.get(context);
  const fork = forks.get(context);
  if (entry) watched.set(attempt, entry);
  if (fork) forks.set(attempt, fork);
  return attempt;
}

/** Run a step and report it to whoever watches the run. */
export async function watchedStep(
  context: WorkflowContext, step: Omit<WatchedStep, 'source' | 'context'>, name: string, agent: object | undefined,
  run: () => Promise<StepResult>,
): Promise<StepResult> {
  const entry = watched.get(context);
  if (!entry) return run();
  const agentName = (agent as { name?: string } | undefined)?.name;
  const source = { step: name, stepId: entry.watch.steps.count++, ...(agentName && { agent: agentName }) };
  const seen: WatchedStep = { ...step, source, context };
  for (const observer of entry.watch.observers) await observer.start?.(seen);
  entry.step = seen;
  const result = await run();
  entry.step = undefined;
  for (const observer of entry.watch.observers) await observer.finish(seen, result);
  return result;
}

/** The step at work in `context` is about to run again. */
export function noteRetry(context: WorkflowContext, attempt: number, reason: string): void {
  const entry = watched.get(context);
  if (entry?.step) for (const observer of entry.watch.observers) observer.retry?.(entry.step, attempt, reason);
}

/** How the step at work in `context` reports what is said in it, when somebody reads the run. */
export function reporterOf(context: WorkflowContext): ((event: object) => void) | undefined {
  const entry = watched.get(context);
  const { emit } = entry?.watch ?? {};
  const source = entry?.step?.source;
  return emit && source && ((event) => { if (!context.signal?.aborted) emit({ ...event, ...source } as FlowEvent); });
}

/** One turn of `agent`: it stops with the run, and what it says goes to the reader of the run. */
async function ask(agent: any, prompt: string, context: WorkflowContext | undefined, options?: object): Promise<any> {
  const entry = context && watched.get(context);
  const signal = context?.signal;
  if (entry?.watch.emit && entry.step) {
    const run = { tasks: [], signal, emit: entry.watch.emit as (event: any) => void };
    // `start()` may take several turns. A step takes one, as `chat()` does without a reader.
    const turn = runScopeOf(options) ? options : withRunStep(options, { toolRounds: [] });
    return startMember(agent, run, entry.step.source as any, prompt, undefined, turn);
  }
  if (!signal) return options ? agent.chat(prompt, undefined, undefined, options) : agent.chat(prompt);
  const link = linkAbortSignal(signal, agent.signal);
  try {
    return await agent.chat(prompt, undefined, link.signal, options);
  } finally {
    link.unlink();
  }
}

/**
 * One agent turn of a step. An agent that several items or branches use at the
 * same time continues its fork's conversation, so they do not read each other
 * (Python: `Agent._fork_history`). The turn is saved with the agent's session as a
 * record of the branch, and is not part of the agent's own chat after a restart.
 *
 * @param options - per-call options, for an `Agent`.
 */
export async function chatInScope(agent: any, prompt: string, context?: WorkflowContext, options?: object): Promise<any> {
  if (!supportsRunScope(agent)) return agent.chat(prompt);
  const forked = await forkedHistory(agent, context);
  if (!forked) return ask(agent, prompt, context, options);
  const { history, separate } = forked;
  const toolRounds: any[] = [];
  const response = await ask(agent, prompt, context, withRunScope(options, { history, branch: !separate, toolRounds }));
  history.push({ role: 'user', content: prompt }, ...toolRounds, { role: 'assistant', content: response });
  return response;
}

/** The conversation of `agent` that belongs to an iteration or branch, or to one caller; `undefined` when it goes on with its own. */
async function forkedHistory(agent: any, context?: WorkflowContext): Promise<{ history: any[]; separate?: boolean } | undefined> {
  let fork = context && forks.get(context);
  while (fork?.shared && !fork.shared.has(agent)) fork = fork.parent;
  if (!fork) return undefined;
  let root = fork;
  while (root.parent) root = root.parent;
  const { separate } = root;

  let history = fork.histories.get(agent);
  if (!history) {
    let outer = fork.parent;
    while (outer && !outer.histories.has(agent)) outer = outer.parent;
    if (!outer && !separate) await (agent as Agent)['initDbSession']();
    history = [...(outer?.histories.get(agent) ?? (separate ? [] : agent.getHistory()))];
    fork.histories.set(agent, history);
  }
  return { history, separate };
}

/** Reads the messages that the next turn of `agent` in `context` goes on with. The list is the one it uses: what is added to it was said. */
export async function conversationOf(agent: unknown, context?: WorkflowContext): Promise<(() => any[]) | undefined> {
  if (!supportsRunScope(agent)) return undefined;
  const forked = await forkedHistory(agent, context);
  if (forked) return () => forked.history;
  await (agent as Agent)['initDbSession']();
  return () => (agent as Agent)['messages'];
}

/**
 * All that was saved of the conversation that `agent` goes on with in `context`. In memory it
 * has only the last messages of a long one (`historyLimit`).
 */
export async function savedConversation(agent: unknown, context?: WorkflowContext): Promise<any[]> {
  const { dbAdapter, autoRestore, sessionId } = agent as any;
  if (!dbAdapter || !autoRestore || (await forkedHistory(agent, context))?.separate) return [];
  return dbAdapter.getMessages(sessionId);
}

/** Note which agent a step made by `AgentFlow.agent()` runs, for {@link sharedAgents}. */
export function noteStepAgent(step: object, agent: object): void {
  agentsOfTasks.set(step, agent);
}

/** The agent that is this step, that `AgentFlow.agent()` made it for, or that a `Task({ description, agent })` names. */
export function agentOfStep(step: any): object | undefined {
  return typeof step?.chat === 'function' ? step
    : agentsOfTasks.get(step) ?? (typeof step?.agent?.chat === 'function' ? step.agent : undefined);
}

/** What a function that this package made for a step works with. Its text does not say so: all functions of one maker have the same. */
export interface StepContents {
  agent?: object;
  [name: string]: unknown;
}
const contents = new WeakMap<Function, StepContents>();

export function noteContents<F extends Function>(run: F, holds: StepContents): F {
  contents.set(run, holds);
  return run;
}

export const contentsOf = (run: Function): StepContents | undefined => contents.get(run);

/** A `Task({ description, agent })`, which an `AgentTeam` runs too. */
export function isTeamTask(candidate: unknown): candidate is TeamTask {
  const task = candidate as TeamTask | null;
  return typeof task?.needsRun === 'function' && Boolean(task.agent || task.handler);
}

/** Every agent a step runs on, including inside nested patterns (Python: `_step_agents`). */
function stepAgents(step: any, found = new Set<object>(), seen = new Set<object>()): Set<object> {
  if (!step || typeof step !== 'object' || seen.has(step)) return found;
  seen.add(step);
  const agent = agentOfStep(step);
  if (agent) return found.add(agent);
  for (const child of childSteps(step)) stepAgents(child, found, seen);
  return found;
}

/** Every `Task({ description, agent })` in `step`, including inside nested patterns, in the order they are written. */
export function teamTasksIn(step: unknown, found = new Set<TeamTask>(), seen = new Set<unknown>()): Set<TeamTask> {
  if (!step || typeof step !== 'object' || seen.has(step)) return found;
  seen.add(step);
  if (isTeamTask(step)) found.add(step);
  else if (!agentOfStep(step)) for (const child of childSteps(step)) teamTasksIn(child, found, seen);
  return found;
}

/** What a list, a pattern or an included flow is made of. */
export const childSteps = (step: any): any[] => (Array.isArray(step) ? step : [
  step.step, step.steps, step.thenSteps, step.elseSteps, step.default, step.workflow, ...Object.values(step.routes ?? {}),
]);

/** Whether `step` or something inside it is one of `kinds`. */
export function holds(step: any, kinds: ReadonlyArray<new (...args: any[]) => unknown>, seen = new Set<unknown>()): boolean {
  if (!step || typeof step !== 'object' || seen.has(step)) return false;
  seen.add(step);
  return kinds.some((kind) => step instanceof kind) || (!agentOfStep(step) && childSteps(step).some((child) => holds(child, kinds, seen)));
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

/** Let an included flow, run on `to`, continue the conversations of `from` and report to the same reader. What it writes is its own until {@link mergeIncluded}. */
export function shareFork(from: object, to: object): void {
  setWatch(to, watchOf(from));
  const fork = forks.get(from);
  if (fork) forks.set(to, { ...fork, written: new Set() });
}

/**
 * Mark the options of a flow run as one caller's own: its agents start without
 * an earlier conversation, and what is said stays out of theirs. For servers,
 * where one flow answers many callers.
 */
export function separateRun<T extends object>(options: T): T {
  forks.set(options, { histories: new Map(), written: new Set(), separate: true });
  return options;
}

/** Note that `ctx.set()` wrote `key`. Only counts inside an iteration or branch. */
export function noteWrite(context: WorkflowContext, key: string): void {
  forks.get(context)?.written.add(key);
}

/** The names that {@link noteWrite} noted so far. */
export const writtenIn = (context: WorkflowContext): ReadonlySet<string> | undefined => forks.get(context)?.written;

/** Whether other iterations or branches work on the same object as this one when they use the variable `name`. */
export function sharedVariable(context: WorkflowContext, name: string): boolean {
  const value = context.metadata[name];
  return typeof value === 'object' && value !== null && forks.get(context)?.outside?.[name] === value;
}

/** Write the variables of an included flow that finished back to the context that included it. */
export function mergeIncluded(context: WorkflowContext, included: WorkflowContext | undefined): void {
  if (!included) return;
  Object.assign(context.metadata, included.metadata);
  for (const key of forks.get(included)?.written ?? []) noteWrite(context, key);
}

/** `step` is a later step of the agent `name`, so its answer is also found under that name. */
export function noteNamesake(step: object, name: string): void {
  namesakes.set(step, name);
}

export const namesakeOf = (result: StepResult): string | undefined => namesakes.get(result);

/** Keep the result of `step` as the latest one. */
export function keepResult(context: WorkflowContext, step: object, result: StepResult): void {
  const name = namesakes.get(step);
  if (name !== undefined) namesakes.set(result, name);
  context.stepResults.delete(result.stepName);
  context.stepResults.set(result.stepName, result);
}

/** `context.get(name)`: the output of the step with that name, or of the last step of the agent with that name, else the variable. */
export function valueOf<T>(context: Pick<WorkflowContext, 'stepResults' | 'metadata'>, name: string): T | undefined {
  let step: StepResult | undefined;
  for (const [key, result] of context.stepResults) {
    if (key === name || (result.output !== undefined && namesakes.get(result) === name)) step = result.output === undefined && step ? step : result;
  }
  return (step ? step.output : context.metadata[name]) as T | undefined;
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
    get: <T = any>(name: string) => valueOf<T>(fork, name),
    set: (key: string, value: any) => { metadata[key] = value; written.add(key); },
  };
  setWatch(fork, watchOf(parent));
  forks.set(fork, { histories: new Map(), written, shared, outside: parent.metadata, parent: forks.get(parent) });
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
