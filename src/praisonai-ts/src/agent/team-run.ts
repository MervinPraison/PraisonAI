/**
 * One run of an {@link AgentTeam}: what it reports while it works, what it hands
 * back when it ends, and how it is stopped.
 */

import type { Agent, AgentChatOptions, AgentEvent } from './simple';
import type { Task } from './types';
import type { DurableTeam } from './team-durable';
import type { TeamTaskStatus } from './team-options';
import type { AgentCostSummary } from './features/budget';
import { answerOf } from './engine/task-output';
import { linkAbortSignal } from '../utils/abort-link';

/** The agent and task an event belongs to. */
export interface TeamEventSource {
  /** Name of the agent that works on the task. */
  agent?: string;
  /** Name of the task: its `name`, else `task_<n>`. */
  task: string;
  /** Position of the task in the results, from 0. Unlike the names, always unique. */
  taskId: number;
}

/**
 * What {@link AgentTeam.streamEvents} reports. Everything an agent reports
 * (text, tool calls and tool results) carries the agent and task it belongs to,
 * so parallel tasks can be told apart. New types may be added: ignore the ones
 * you do not know.
 *
 * The last event is always `finish` or `error`, and carries the {@link TeamResult}.
 */
export type TeamEvent =
  /** The task starts. */
  | ({ type: 'task_start' } & TeamEventSource)
  /** What the agent says or does while it works on the task. */
  | (Exclude<AgentEvent, { type: 'partial' | 'finish' | 'error' }> & TeamEventSource)
  /** The answer so far was not accepted and is written again: drop the text of this task. */
  | ({ type: 'task_retry'; attempt: number; reason: string } & TeamEventSource)
  /** The task has ended. `text` is its whole answer, and `value` the checked one of a task with a schema. */
  | ({ type: 'task_finish'; status: TeamTaskStatus; text: string; value?: any; error?: string } & TeamEventSource)
  /** The run has ended. `text` is the last answer. A task may still have failed: see `result`. */
  | { type: 'finish'; text: string; result: TeamResult }
  /** The run was ended by an error, or cancelled. `result` holds what was finished before that. */
  | { type: 'error'; error: Error; result: TeamResult };

/** How one task of a run ended. */
export interface TeamTaskResult {
  /** Position of the task, from 0. */
  id: number;
  name: string;
  /** Name of the agent that had the task, once it had one. */
  agent?: string;
  /** `not started` when the run ended before its turn, `cancelled` when it was stopped halfway. */
  status: TeamTaskStatus;
  /** The answer, or '' without one. */
  result: string;
  /** The checked answer of a task with a schema. `task.valueIn(result)` gives it with its type. */
  value?: any;
  /** Why the task failed. */
  error?: string;
  /** What went wrong without failing the task, such as an `outputFile` that could not be saved. */
  warnings?: string[];
}

/** How a run of a team ended, task by task. Plain data, so it can be sent as JSON (each `value` as far as its schema gives JSON). */
export interface TeamResult {
  /** `completed` when no task failed and nothing ended the run early. */
  status: 'completed' | 'failed' | 'cancelled';
  /** The answer of the last task that has one. */
  text: string;
  tasks: TeamTaskResult[];
  /** What ended the run before every task had its turn. */
  error?: string;
  /** What the model calls of the run used and cost (USD), when the team has a limit: `execution: { maxBudget }`. */
  usage?: AgentCostSummary;
}

/** What {@link AgentTeam.start} throws: the original error, with the answers that were finished. */
export type TeamRunError = Error & { teamResult: TeamResult };

/** What {@link teamResultOf} reads of a team's task. */
interface TaskState {
  name: string;
  status: TeamTaskStatus;
  result?: string;
  value?: unknown;
  error?: string;
  ranOn?: string;
  task?: Task;
  source?: Task;
}

/** State that belongs to one run. */
export interface TeamRun<Entry> {
  /** The tasks this run works on: the team's own, or the steps of its plan. */
  tasks: Entry[];
  /** Aborts when the caller cancels the run. */
  signal?: AbortSignal;
  /** Set when somebody reads the run's events. */
  emit?: (event: TeamEvent) => void;
  /** Why the run ended early without an error to throw. */
  problem?: string;
  /** What it has used, when the team has a limit. */
  usage?: AgentCostSummary;
  /** A task has its last answer, and it was rejected: to go on with the run would not change that. */
  rejected?: boolean;
  /** Writes the run down, with `durable`. */
  durable?: DurableTeam;
}

export const messageOf = (error: unknown): string => (error as Error | undefined)?.message || String(error);

export function teamResultOf(run: TeamRun<TaskState>, error?: string): TeamResult {
  const tasks = run.tasks.map((task, id) => answerOf<TeamTaskResult>(task.source ?? task.task, {
    id,
    name: task.name,
    ...(task.ranOn !== undefined && { agent: task.ranOn }),
    status: task.status,
    result: task.result ?? '',
    ...((task.value !== undefined || 'value' in Object(task.task?.result)) && { value: task.value }),
    ...(task.error !== undefined && { error: task.error }),
    ...(task.task?.nonFatalErrors.length && { warnings: [...task.task.nonFatalErrors] }),
  }));
  const reason = error ?? run.problem;
  const answered = tasks.filter((task) => task.status === 'completed' && task.result);
  return {
    status: run.signal?.aborted && error !== undefined ? 'cancelled'
      : reason !== undefined || tasks.some((task) => task.status === 'failed') ? 'failed' : 'completed',
    text: answered.length > 0 ? answered[answered.length - 1].result : '',
    tasks,
    ...(reason !== undefined && { error: reason }),
    ...(run.usage && { usage: { ...run.usage } }),
  };
}

/** `error` itself, so that it is recognised as before, carrying the results of the run it ended. */
export function withTeamResult(error: unknown, teamResult: TeamResult): unknown {
  if (typeof error === 'object' && error !== null && Object.isExtensible(error)) Object.assign(error, { teamResult });
  return error;
}

// ------------------------------------------------------------------ cancelling

/** A timer for `Task.waitBeforeRetry` that does not outlast a cancelled run. */
export function abortableTimer(signal: AbortSignal | undefined): ((wake: () => void, ms: number) => void) | undefined {
  return signal && ((wake, ms) => {
    const timer = setTimeout(wake, ms);
    signal.addEventListener('abort', () => { clearTimeout(timer); wake(); }, { once: true });
  });
}

/** Wait until every task has ended, then throw the first error in task order. One failure must not cost the others. */
export async function settleAll<T>(work: ReadonlyArray<Promise<T>>): Promise<T[]> {
  const settled = await Promise.allSettled(work);
  return settled.map((outcome) => {
    if (outcome.status === 'rejected') throw outcome.reason;
    return outcome.value;
  });
}

// --------------------------------------------------------------------- members

/** Whether the turns of this agent print their answer. A backend or a runtime gives it back without printing. */
export function showsItsAnswer(agent: Agent): boolean {
  const { print, report } = agent['_output'] ?? {};
  return Boolean(report || (print && !agent['_managedBackend'] && !agent['_runtime']));
}

/** One turn of a member: it stops with the run or on its own signal, and what it reports is tagged with `source`. */
export async function startMember(
  agent: Agent,
  run: TeamRun<unknown>,
  source: TeamEventSource,
  prompt: string,
  previousResult: string | undefined,
  options: AgentChatOptions | undefined,
): Promise<string> {
  const own = agent['signal'];
  const link = run.signal && own ? linkAbortSignal(run.signal, own) : undefined;
  const emit = run.emit && ((event: TeamEvent) => { if (!run.signal?.aborted) run.emit!(event); });
  // The same mark as in `Agent.streamEvents`: a `retry` may still withdraw this text.
  const mark = emit && agent['answersMayChange']?.() ? { provisional: true as const } : undefined;
  try {
    return await agent.start(
      prompt,
      previousResult,
      emit && ((delta) => emit({ type: 'text', delta, ...mark, ...source })),
      link?.signal ?? run.signal,
      emit && ((event) => { if (event.type !== 'partial' && event.type !== 'finish' && event.type !== 'error') emit({ ...event, ...source }); }),
      options,
    );
  } finally {
    link?.unlink();
  }
}

// ---------------------------------------------------------------- Task objects

/** How many runs work on a Task object now, over all teams. */
const holders = new WeakMap<Task, number>();

export function tasksInUse(entries: ReadonlyArray<{ task?: Task }>): boolean {
  return entries.some(({ task }) => task && (holders.get(task) ?? 0) > 0);
}

/** Mark the Tasks as in use, until the returned function is called. */
export function holdTasks(entries: ReadonlyArray<{ task?: Task }>): () => void {
  const change = (by: number) => {
    for (const { task } of entries) if (task) holders.set(task, (holders.get(task) ?? 0) + by);
  };
  change(1);
  return () => change(-1);
}
