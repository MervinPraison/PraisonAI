/**
 * What an {@link AgentTeam} remembers beside its answers: values its tasks
 * share, checkpoints it can go on from, and what its agents have used.
 *
 * Python parity: the `*_state`, `*_session_state`, `get_task_*` and
 * `*token_*` methods of `AgentTeam` (praisonaiagents/agents/agents.py).
 */

import type { Agent } from './simple';
import type { Task, TaskOutput } from './types';
import type { TeamTaskStatus } from './team-options';
import type { SavedTask, SavedTeam } from './team-session';
import type { AgentCostSummary, AgentUsageDetails } from './features/budget';
import type { ContextManager } from '../context/manager';
import { checkedTaskOutput } from './engine/task-output';
import { UsageTotals, renderTeamUsage, reportTeamUsage, summariseTeamUsage, type TeamUsageReport, type TeamUsageSummary } from './team-usage';
import { Logger } from '../utils/logger';
import { plainCopy } from '../utils/plain-copy';

/** One task of the team, as far as a checkpoint is concerned. */
interface TaskEntry {
  name: string;
  prompt: string;
  agent?: Agent;
  assignedAgent?: Agent;
  task?: Task;
  status: TeamTaskStatus;
  result?: string;
  value?: unknown;
  error?: string;
  ranOn?: string;
}

/** A task of a checkpoint, with its answer as the Task's schema gives it. */
interface RestoredTask extends SavedTask {
  output?: TaskOutput;
  problems?: string[];
}

/** The fields of {@link AgentTeam} that are read and restored here. */
interface TeamFields {
  name?: string;
  process: string;
  userId: string;
  agents: Agent[];
  tasks: TaskEntry[];
  givenTasks: TaskEntry[];
  runVariables: Record<string, unknown>;
  runContent?: string;
  contextManager?: ContextManager;
  _hasRun: boolean;
  _active: number;
  _run: { usage?: AgentCostSummary };
}

export abstract class TeamState {
  /** Python parity: _state. */
  private readonly _state = new Map<string, unknown>();
  /** The checkpoint the next run goes on from. */
  private _resume?: SavedTeam & { tasks: RestoredTask[] };
  /** Tokens of the managers and planners of runs, which are not members. */
  private readonly _coordinatorUsage = new UsageTotals();
  /** Checkpoints are written one after the other, so the newest stays. */
  private _saving: Promise<unknown> = Promise.resolve();

  private get team(): TeamFields {
    return this as unknown as TeamFields;
  }

  // ---------------------------------------------------------------- state

  /** Keep a value for the tasks, tools and hooks of this team. It is saved by {@link saveSessionState}. */
  setState(key: string, value: unknown): void {
    this._state.set(key, value);
  }

  /** The value of `key`, or `fallback` when there is none. */
  getState<T = any>(key: string): T | undefined;
  getState<T>(key: string, fallback: T): T;
  getState(key: string, fallback?: unknown): unknown {
    return this._state.has(key) ? this._state.get(key) : fallback;
  }

  hasState(key: string): boolean {
    return this._state.has(key);
  }

  /** A copy of all values. */
  getAllState(): Record<string, any> {
    return Object.fromEntries(this._state);
  }

  /** Set several values at once. */
  updateState(updates: Record<string, unknown>): void {
    for (const [key, value] of Object.entries(updates)) this._state.set(key, value);
  }

  /** Returns whether there was such a value. */
  deleteState(key: string): boolean {
    return this._state.delete(key);
  }

  clearState(): void {
    this._state.clear();
  }

  /** Add to a number, starting from `initial`. Returns the new number. */
  incrementState(key: string, amount = 1, initial = 0): number {
    const current = this.getState<unknown>(key, initial);
    if (typeof current !== 'number') {
      throw new TypeError(`Cannot increment the state ${JSON.stringify(key)}: it is a ${current === null ? 'null' : typeof current}, not a number.`);
    }
    this._state.set(key, current + amount);
    return current + amount;
  }

  /**
   * Add to a list, which is started when there is none; a single value becomes
   * the first item. With `maxLength` only the newest items are kept.
   */
  appendToState<T = any>(key: string, value: T, maxLength?: number): T[] {
    const current = this.getState<unknown>(key);
    const list = Array.isArray(current) ? current : this._state.has(key) ? [current] : [];
    list.push(value);
    if (maxLength && list.length > maxLength) list.splice(0, list.length - maxLength);
    this._state.set(key, list);
    return list;
  }

  // ---------------------------------------------------------------- tasks

  /** Status of the task at this position, from 0; `undefined` when there is none. */
  getTaskStatus(taskId: number): TeamTaskStatus | undefined {
    return this.team.tasks[taskId]?.status;
  }

  /** Status of every task, by position. */
  getAllTasksStatus(): Record<number, TeamTaskStatus> {
    return Object.fromEntries(this.team.tasks.map((entry, id) => [id, entry.status]));
  }

  /** The answer of the task at this position, once it has one. */
  getTaskResult(taskId: number): TaskOutput | undefined {
    const entry = this.team.tasks[taskId];
    if (entry?.status !== 'completed') return undefined;
    const kept = entry.task?.result;
    if (kept && typeof kept === 'object') return kept;
    const raw = entry.result ?? '';
    return { description: entry.task?.description ?? entry.prompt, raw, agent: entry.ranOn ?? 'Agent', outputFormat: 'RAW' };
  }

  // ------------------------------------------------------------- sessions

  /**
   * Save the state values and every finished task under `sessionId`, in the
   * `team-sessions` folder of the PraisonAI data folder (`~/.praisonai`, or
   * `PRAISONAI_HOME`). Call it in the `onTaskComplete` hook to have a checkpoint
   * after each task.
   *
   * @returns whether it was saved. A failure is a warning, not an error, so that
   *   it does not end the run it was made in.
   */
  async saveSessionState(sessionId: string): Promise<boolean> {
    const { team } = this;
    try {
      const saved = plainCopy({
        sessionId,
        userId: team.userId,
        process: team.process,
        state: this.getAllState(),
        // Restored, and not started yet: the input and the cost are still those of the saved run.
        ...(this._resume
          ? { content: this._resume.content, variables: this._resume.variables, usage: this._resume.usage }
          : { content: team.runContent, variables: team.runVariables, usage: team._run.usage }),
        tasks: team.givenTasks.map((entry): SavedTask => ({ name: entry.name, ...this.answerIn(entry) })),
      });
      const definition = this.definition();
      const write = this._saving.then(async () => (await import('./team-session')).writeTeamSession(saved, definition));
      this._saving = write.catch(() => undefined);
      await write;
      return true;
    } catch (error) {
      await Logger.warnAlways(`The team session ${JSON.stringify(sessionId)} was not saved: ${(error as Error)?.message ?? String(error)}`);
      return false;
    }
  }

  /**
   * Load what {@link saveSessionState} saved into this team, which has to be made
   * with the same tasks. The next `start()` keeps the finished answers and runs
   * the rest, with the input of the saved run unless you give one. When the tasks
   * or the input have changed, only the state values are used and every task runs.
   *
   * @returns whether there was something to load.
   */
  async restoreSessionState(sessionId: string): Promise<boolean> {
    const { team } = this;
    await this._saving;
    const { readTeamSession, fingerprintOf } = await import('./team-session');
    let saved: SavedTeam | undefined;
    try {
      saved = await readTeamSession(sessionId);
    } catch (error) {
      await Logger.warnAlways(`The team session ${JSON.stringify(sessionId)} was not restored: ${(error as Error)?.message ?? String(error)}`);
    }
    if (!saved) return false;
    const free = () => {
      if (team._active > 0) throw new Error('restoreSessionState() cannot be used while the team is running.');
    };
    free();
    const known = saved.fingerprint === await fingerprintOf(this.definition());
    const { agents } = team;
    const misfits: string[] = [];
    // A generated name is another one in this process.
    const tasks = !known ? [] : await Promise.all(saved.tasks.map(async (task, i): Promise<RestoredTask> => {
      const agent = agents.find(({ name }) => name === task.agent) ?? agents[Math.min(i, agents.length - 1)];
      const { misfit, ...answer } = await this.readAnswer(task, agent, team.givenTasks[i].task);
      if (!misfit) return answer;
      misfits.push(`The restored answer of task ${JSON.stringify(task.name)} was given for another schema, so the task runs again. ${misfit}`);
      return { ...task, status: 'not started', result: undefined };
    }));
    // A run may have started meanwhile, and the tasks are its own now. From here on nothing waits.
    free();
    this.updateState(saved.state);
    if (!known) {
      this._resume = undefined;
      await Logger.warnAlways(`The team session ${JSON.stringify(sessionId)} was saved with other tasks: its state is restored, and every task will run.`);
      return true;
    }
    this._resume = { ...saved, tasks };
    this.applyTasks(tasks);
    // The next run clears the tasks like any later run, and then takes up `_resume`.
    team._hasRun = true;
    for (const misfit of misfits) await Logger.warnAlways(misfit);
    return true;
  }

  /**
   * Take up a restored checkpoint, right after a run has cleared its tasks.
   * Returns the input of the run.
   */
  protected resumeRun(content: string | undefined, rerun = false): string | undefined {
    const saved = this._resume;
    this._resume = undefined;
    if (!saved) return content;
    const { usage } = this.team._run;
    // The same run goes on, so what it has cost before counts toward its limit.
    if (usage && !rerun && (content === undefined || content === saved.content)) {
      for (const key of ['tokensIn', 'tokensOut', 'cost', 'llmCalls'] as const) usage[key] = Number(saved.usage?.[key]) || 0;
    }
    const finished = saved.tasks.map((task) => (task.status === 'completed' ? task : undefined));
    if (rerun || !finished.some(Boolean)) return content ?? saved.content;
    if (content !== undefined && content !== saved.content) {
      void Logger.warnAlways('The team is started with another input than the restored session had, so every task runs again.');
      return content;
    }
    this.applyTasks(finished);
    this.team.runVariables = { ...saved.variables };
    // With `context`, the remaining tasks read the earlier answers from here.
    for (const { status, prompt, result, name, ranOn } of this.team.givenTasks) {
      if (status !== 'completed') continue;
      this.team.contextManager?.add(prompt, 'user', { metadata: { task: name } });
      if (result) this.team.contextManager?.add(result, 'assistant', { metadata: { task: name, agent: ranOn } });
    }
    return saved.content;
  }

  /** `misfit`: the answer fitted and does not any more, because the task has another schema by now. */
  protected async readAnswer(saved: SavedTask, agent: Agent | undefined, task?: Task): Promise<RestoredTask & { misfit?: string }> {
    if (!task || saved.status !== 'completed') return saved;
    const before = task.nonFatalErrors.length;
    const output = await checkedTaskOutput(task, saved.result ?? '', saved.agent, task.agent ?? agent);
    const problems = task.nonFatalErrors.splice(before);
    return { ...saved, output, problems, ...(saved.fitted && problems.length > 0 && { misfit: problems.join('; ') }) };
  }

  private applyTasks(saved: readonly (RestoredTask | undefined)[]): void {
    this.team.givenTasks.forEach((entry, i) => {
      const from = saved[i];
      if (from) this.applyTask(entry, from);
    });
  }

  protected applyTask(entry: TaskEntry, from: RestoredTask): void {
    const { task } = entry;
    entry.status = from.status;
    entry.result = from.result;
    entry.value = from.output?.value;
    entry.error = from.error;
    entry.ranOn = from.agent;
    if (!task) return;
    task.status = from.status;
    task.retryCount = from.retryCount ?? 0;
    task.result = from.output ?? null;
    task.nonFatalErrors.push(...from.problems ?? []);
  }

  /** How a task ended, as it is saved. */
  protected answerIn(entry: TaskEntry): Omit<SavedTask, 'name'> {
    return {
      status: entry.status,
      result: entry.result,
      ...(entry.value !== undefined && { fitted: true }),
      error: entry.error,
      agent: entry.ranOn,
      retryCount: entry.task?.retryCount,
    };
  }

  /** What makes the tasks of this team what they are. Generated agent names differ in every process, and are left out. */
  protected definition(): string[][] {
    const { agents, givenTasks } = this.team;
    return givenTasks.map((entry, i) => {
      const agent = entry.agent ?? agents[Math.min(i, agents.length - 1)];
      return [entry.name, entry.prompt, agent?.name === agent?.['_generatedName'] ? '' : agent?.name ?? ''];
    });
  }

  // ---------------------------------------------------------------- usage

  /** A run reports the tokens of its manager or planner here. */
  protected countCoordinator(name: string, usage: AgentUsageDetails): void {
    this._coordinatorUsage.add(name, usage);
  }

  private usage(): UsageTotals {
    const totals = new UsageTotals(this._coordinatorUsage);
    const agents = [...this.team.agents, ...this.team.tasks.flatMap(({ agent, assignedAgent, task }) => [agent, assignedAgent, task?.agent])];
    const counted = new Set<Partial<Agent> | undefined>(agents);
    for (const agent of counted) {
      if (agent?.usageDetails) totals.add(agent.name ?? 'Agent', agent.usageDetails);
      // The loop goes on to what is added here.
      agent?.handoffs?.forEach(({ targetAgent }) => counted.add(targetAgent as Partial<Agent>));
    }
    return totals;
  }

  /**
   * Tokens, model calls and cost of the agents of this team, and of those they can hand
   * off to, so far: in total, by model and by agent. An agent's work outside this team is included.
   */
  getTokenUsageSummary(): TeamUsageSummary {
    return summariseTeamUsage(this.usage());
  }

  /** The summary, the last 20 model calls, and the cost of input and output. */
  getDetailedTokenReport(): TeamUsageReport {
    return reportTeamUsage(this.usage());
  }

  /** Print the summary. */
  displayTokenUsage(): void {
    console.log(renderTeamUsage(this.getTokenUsageSummary()));
  }
}
