/**
 * What an {@link AgentTeam} is given as `tasks`, turned into the Tasks it runs.
 *
 * A team accepts prompt strings, `Task` objects and plain objects with the same
 * fields (`{ description, agent, dependsOn, ... }`). Plain objects may point at
 * each other the way Tasks do, so references are followed here and every one
 * ends up as the Task that actually runs: a task that `loopOver` or `inputFile`
 * fans out stands for all of its children.
 *
 * Type-only imports on purpose: `types.ts` reads files, and this module sits on
 * the graph a webview loads (see ./team-runner).
 */
import type { Agent } from './simple';
import type { Task, TaskConfig } from './types';
import { expandTask, type RunnerEntry } from './team-runner';

/** A task given to a team as a plain object: the Task options, without `new Task(...)`. */
export interface AgentTeamTaskConfig extends Omit<TaskConfig, 'agent' | 'dependencies' | 'context' | 'dependsOn'> {
  /** The agent that runs it: an Agent, or the name of a member of the team. */
  agent?: Agent | string | null;
  /** Tasks this one waits for, and whose results it is given. */
  dependencies?: (Task | AgentTeamTaskConfig)[];
  /** The input this task is given: results of these tasks, and literal text. */
  context?: (string | Task | AgentTeamTaskConfig)[];
  /** Alias of `context`, and wins over it. */
  dependsOn?: (string | Task | AgentTeamTaskConfig)[];
}

/** One entry of `AgentTeam({ tasks })`. */
export type AgentTeamTaskInput = string | Task | AgentTeamTaskConfig;

/** One task ready to run, and the Task it came from (its template, when it was fanned out). */
export interface PreparedTask {
  task: string | Task;
  source?: Task;
}

export type TaskClass = new (config: TaskConfig) => Task;
let taskClass: TaskClass | undefined;

/** `types.ts` hands its class over when it loads, so a team never has to load it for plain objects. */
export function registerTaskClass(cls: TaskClass): void {
  taskClass = cls;
}

/** A Task, whichever copy of the class made it (the ESM and CommonJS builds each have one). */
export function isTeamTask(value: unknown): value is Task {
  return typeof value === 'object' && value !== null
    && typeof (value as Task).needsRun === 'function' && Array.isArray((value as Task).nextTasks);
}

const unique = <T>(items: T[]): T[] => Array.from(new Set(items));

/** Turns a team's `tasks` into Tasks, and answers which Tasks another one refers to. */
export class TeamTaskList {
  private readonly converted = new Map<object, Task>();
  private readonly children = new Map<Task, Task[]>();

  /** @param loadTaskClass - used only when nothing has loaded `types.ts` yet. */
  constructor(private readonly agents: readonly Agent[], private readonly loadTaskClass: () => TaskClass) {}

  /** The Task for one entry. Python parity: anything else is a TypeError naming the entry. */
  toTask(value: unknown, where: string): Task {
    if (isTeamTask(value)) return value;
    if (typeof value !== 'object' || value === null || Array.isArray(value)) {
      throw new TypeError(`${where} must be a string, a Task or a task object, got ${value === null ? 'null' : Array.isArray(value) ? 'an array' : typeof value}.`);
    }
    const known = this.converted.get(value);
    if (known) return known;

    const { dependencies, context, dependsOn, agent, status, ...config } = value as AgentTeamTaskConfig;
    if (config.description === undefined && config.action === undefined && config.handler === undefined) {
      throw new TypeError(typeof (value as { execute?: unknown }).execute === 'function'
        ? `${where} is a workflow step (it has \`execute\`). Run it with AgentFlow, or give the team a task with a \`description\`.`
        : `${where} needs a \`description\`, an \`action\` or a \`handler\`.`);
    }
    taskClass ??= this.loadTaskClass();
    const task = new taskClass({
      ...config,
      // A BaseTask that has not run is 'pending', which is no status of a team's task.
      status: status === 'pending' ? undefined : status,
      agent: typeof agent === 'string' ? this.memberNamed(agent, where) : agent,
    });
    this.converted.set(value, task);

    // The same precedence as the Task constructor: `dependsOn` wins over
    // `context`, and `dependencies` alone are the context too.
    const refer = (item: unknown): Task => this.toTask(item, `${where}: a task it depends on`);
    const chosen = (dependsOn ?? context ?? []).map((item) => (typeof item === 'string' ? item : refer(item)));
    task.dependencies = unique([...(dependencies ?? []).map(refer), ...chosen.filter(isTeamTask)]);
    task.context = chosen.length > 0 ? chosen : [...task.dependencies];
    return task;
  }

  private memberNamed(name: string, where: string): Agent {
    const member = this.agents.find((agent) => agent.name === name);
    if (!member) {
      throw new Error(`${where} names the agent ${JSON.stringify(name)}, which is not on this team (${this.agents.map((a) => a.name).join(', ') || 'no agents'}).`);
    }
    return member;
  }

  /** Apply the plan-time fan-out (`inputFile`, `loopOver`) to every Task. */
  prepare(tasks: readonly AgentTeamTaskInput[], variables: Record<string, unknown>): PreparedTask[] {
    const list = tasks.map((task, i) => (typeof task === 'string' ? task : this.toTask(task, `tasks[${i}]`)));
    return list.flatMap((task): PreparedTask[] => {
      if (typeof task === 'string') return [{ task }];
      const runs = expandTask(task, variables);
      if (runs[0] !== task) this.children.set(task, runs);
      return runs.map((run) => ({ task: run, source: task }));
    });
  }

  /** The Tasks that run for one reference. */
  private runsOf(reference: unknown): Task[] {
    const task = this.toTask(reference, 'A task named in `context` or `dependencies`');
    return this.children.get(task) ?? [task];
  }

  /**
   * Fill in what each entry waits for and which input it asked for. Read from
   * the Tasks at the start of every run, so a change made between runs counts.
   */
  link(entries: readonly RunnerEntry[]): void {
    for (const entry of entries) {
      const source = entry.source ?? entry.task;
      if (!source) continue;
      const chosen = source.context.flatMap((item): unknown[] =>
        (typeof item === 'string' || Array.isArray(item) ? [item] : this.runsOf(item)));
      entry.chosen = chosen.length > 0 ? chosen : undefined;
      entry.dependencies = unique([
        ...source.dependencies.flatMap((item) => this.runsOf(item)),
        ...chosen.filter(isTeamTask),
      ]).filter((task) => task !== entry.task);
    }
  }
}

/** The agents to use when a team was given tasks but no `agents`: the ones its tasks name. */
export function agentsOfTasks(tasks: readonly unknown[]): Agent[] {
  return unique(tasks
    .map((task) => (task as { agent?: unknown } | null)?.agent)
    .filter((agent): agent is Agent => typeof (agent as Agent | undefined)?.start === 'function'));
}

/**
 * The input a task chose with `context`, `dependsOn` or `dependencies`: the
 * results of exactly those tasks, in order, and its literal strings.
 * `undefined` when it chose nothing, which is when the previous result is used.
 *
 * Python parity: `process_task_context` -- a task without a result adds nothing,
 * and the same text is added once.
 */
export function chosenInput(entry: RunnerEntry): string | undefined {
  if (!entry.chosen) return undefined;
  const texts = entry.chosen.map((item) => {
    if (typeof item === 'string') return item;
    if (Array.isArray(item)) return item.map(String).join(' ');
    const task = item as Task;
    if (task === entry.task || task.status === 'failed' || !task.result) return '';
    return typeof task.result === 'string' ? task.result : task.result.raw ?? '';
  });
  return unique(texts.filter((text) => text.trim().length > 0)).join('\n\n');
}
