/**
 * A run of an {@link AgentTeam} with `durable`, written down in the journal as one run, with the
 * turns of its members in it, so that a new process goes on where a killed one was.
 *
 * The run is done again from the start, and what was done before is taken from the journal: a task that
 * has ended gives its answer, and one that was at work goes on inside the turn of its agent
 * (loop/durable.ts). The way through the tasks, such as a route or a loop, follows from their answers, and
 * what the manager and the planner said is written down as well. So this file knows no process.
 *
 * Rows, all with the id of the team's run. Each step (a task that has its turn, or a question to the
 * manager or the planner) has a block of numbers for itself:
 *
 *   first number        `tool_call`    the step begins; written again for each attempt, and with its answer
 *   the numbers after   the rows of the member's turn, as an agent writes them
 *   first number        `tool_result`  the step has ended, also its callbacks
 *   0                   `iteration`    how many steps have ended, and the shared context after them
 *
 * Loaded by the first run of a team with `durable`. Python's teams write no journal.
 */
import { isDeepStrictEqual } from 'util';
import type { ContextItem, ContextManager } from '../context/manager';
import type { JournalEvent, RunJournal, RunMeta } from '../runtime/journal';
import { Logger } from '../utils/logger';
import { DurableRun, inside } from './loop/durable';
import type { AgentChatOptions } from './options';
import { withRunMark } from './run-scope';
import type { Agent } from './simple';
import type { SavedTask } from './team-session';

export { isInside } from './loop/durable';

/** Numbers for one step: more than the tool calls of any task. */
const BLOCK = 1_000_000;

/** What makes a team the one that a run was started with. */
export interface TeamDefinition {
  process: string;
  planning: boolean;
  /** Name, prompt and agent of each task. */
  tasks: string[][];
}

/** How a task ended, and what it left for those after it. */
export interface EndedTask extends Omit<SavedTask, 'name'> {
  /** What it published for prompts and conditions. */
  variables?: Record<string, unknown>;
  /** The names of those that it set to `undefined`, which JSON leaves out. */
  unset?: string[];
  /** Its handler ended the run. */
  stop?: boolean;
  /** Its failure ended the run. */
  failedStop?: boolean;
}

/** What the run reads and restores of its team. */
export interface DurableTeamHost {
  name: string;
  journalPath?: string;
  lastDurableRunId?: string;
  getState(): Record<string, unknown>;
  updateState(state: Record<string, unknown>): void;
  deleteState(key: string): unknown;
  /** The shared context, and how many answers it had before this run. */
  context(): { manager?: ContextManager; earlier: number };
}

/** One attempt at a step: a turn of its agent. */
interface Attempt {
  attempt: number;
  /** How often the task had been sent back by then. */
  retries: number;
  /** What the agent was asked, until it has answered: with `context` that holds the answers before it, so it grows with each task. */
  text?: string;
  /** The first number of its rows. */
  from: number;
  answer?: string;
}

type Rows = readonly JournalEvent[];

export class DurableTeam extends DurableRun {
  readonly canWait = false;
  private opening?: Promise<unknown>;
  /** The steps of the run before it was cut off, by what they were for, in their order. */
  private readonly stepsBefore = new Map<string, Step[]>();
  private readonly visits = new Map<string, number>();
  private blocks = 1;
  private stepsEnded = 0;
  /** The steps at work. */
  private readonly working = new Set<Step>();
  /** The latest question to the manager or the planner. */
  private asked?: Step;
  private stateNumber = 0;
  private stateWritten = '[{},[]]';
  /** Every value that the state has had: one of them that is gone was deleted. */
  private readonly stateKeys: Set<string>;
  private readonly warned = new Set<string>();

  constructor(private readonly host: DurableTeamHost, input: string, private readonly definition: TeamDefinition) {
    super(host, input);
    this.who = `AgentTeam ${host.name}`;
    this.metadata = { ...this.metadata, team: definition };
    this.stateKeys = new Set(Object.keys(host.getState()));
  }

  /** Begin the run, or go on with `resumeRunId`. Throws before a model is asked when that cannot be. */
  openOrResume(resumeRunId: string | undefined, signal?: AbortSignal): Promise<unknown> {
    return (this.opening = (resumeRunId === undefined ? Promise.resolve() : this.resume(resumeRunId)).then(() => this.begin(signal)));
  }

  /** Do the work of the run. */
  work<T>(run: () => Promise<T>): Promise<T> {
    return inside(this, run);
  }

  async close(...how: Parameters<DurableRun['close']>): Promise<void> {
    for (const step of this.working) step.stop();
    // Cancelled meanwhile: only then is there a lock to give back.
    await this.opening?.catch(() => undefined);
    await super.close(...how);
  }

  protected fits({ runId, metadata }: RunMeta): void {
    const team = metadata.team as TeamDefinition | undefined;
    const cannot = (why: string) => new Error(`Cannot resume durable run '${runId}' with this team: ${why}`);
    if (!team) throw cannot('it is the run of an agent. Resume it with agent.start()');
    const { process, planning, tasks } = this.definition;
    if (team.process !== process) throw cannot(`it ran with process '${team.process}', not '${process}'`);
    if (team.planning !== planning) throw cannot(`it ran ${team.planning ? 'with' : 'without'} planning`);
    const longer = team.tasks.length > tasks.length ? team.tasks : tasks;
    const changed = longer.findIndex((_, i) => !isDeepStrictEqual(team.tasks[i], tasks[i]));
    if (changed >= 0) throw cannot(`tasks[${changed}] is not the one it was started with (its name, prompt or agent)`);
  }

  protected goOn(events: Rows): void {
    super.goOn([]);
    let state: { number: number; values: Record<string, unknown>; deleted?: string[] } | undefined;
    const steps = new Map<number, Step>();
    for (const { seq, kind, payload } of events) {
      const latest = payload.state as typeof state;
      if (latest && latest.number > (state?.number ?? 0)) state = latest;
      const block = Math.floor(seq / BLOCK);
      if (block === 0) {
        this.stepsEnded = Number(payload.index);
        for (const { content, role, ...more } of (payload.context ?? []) as ContextItem[]) this.host.context().manager?.add(content, role, more);
      } else if (seq % BLOCK > 0) {
        steps.get(block)?.rows.push({ runId: '', seq, kind, payload });
      } else if (kind === 'tool_call') {
        const step = new Step(this, seq, payload);
        steps.set(block, step);
        this.stepsBefore.set(step.key, [...this.stepsBefore.get(step.key) ?? [], step]);
      } else {
        const step = steps.get(block);
        if (step) step.end = payload;
      }
      this.blocks = Math.max(this.blocks, block + 1);
    }
    if (!state) return;
    this.stateNumber = state.number;
    const { values, deleted = [] } = state;
    this.stateWritten = JSON.stringify([values, deleted]);
    this.host.updateState(values);
    // The program may have set it again before it went on with the run.
    for (const key of deleted) this.host.deleteState(key);
    for (const key of [...Object.keys(values), ...deleted]) this.stateKeys.add(key);
  }

  /** The next time that this task, or the manager or planner of that name, has its turn: one from before, or a new one. */
  async step(name: string, prompt: string, task?: number): Promise<Step> {
    const key = keyOf({ name, task });
    const visit = this.visits.get(key) ?? 0;
    this.visits.set(key, visit + 1);
    let step = this.stepsBefore.get(key)?.[visit];
    if (!step) {
      step = new Step(this, BLOCK * this.blocks++, { name, task, args: { prompt } });
      await step.write(`so the task "${name}" was not run`);
    }
    if (!step.end) this.working.add(step);
    return step;
  }

  /** What `work` gave, before the run was cut off or now. */
  async once<T>(name: string, work: () => Promise<T>): Promise<T> {
    const step = await this.step(name, '');
    if (!step.end) await step.finish({ result: await work() });
    return step.end!.result as T;
  }

  /** One question to the manager or the planner, which is not asked again for what it said before. */
  coordinate = async (agent: Agent, prompt: string, ask: (options?: AgentChatOptions) => Promise<string>): Promise<string> => {
    const step = this.asked = await this.step(agent.name, prompt);
    const before = step.now?.answer;
    if (before === undefined) return step.turn(agent, prompt, 0, 0, undefined, (_, options) => ask(options));
    // The next question goes on from here.
    agent['messages'].push({ role: 'user', content: prompt }, { role: 'assistant', content: before });
    return before;
  };

  /** The last answer to {@link coordinate} ended the run. Kept, it would do so each time that the run goes on. */
  unusable = async (): Promise<void> => {
    await this.asked?.forget();
  };

  // ------------------------------------------------------------------ for a step

  put(consequence: string, events: Rows): Promise<void> {
    // What still works after a cancelled run is not part of it.
    return this.over ? Promise.resolve() : this.write(consequence, () => this.journal.append(events));
  }

  hasEnded(step: Step): JournalEvent[] {
    this.working.delete(step);
    this.stepsEnded++;
    const { manager, earlier } = this.host.context();
    if (!manager) return [];
    // Not by their names: two tasks can have the same.
    const open = new Set([...this.working].map(({ task }) => task));
    const items = manager.getAll();
    const answers = manager.getByRole('assistant');
    const context = items.slice(earlier > 0 ? items.indexOf(answers[earlier - 1]) + 1 : 0)
      .filter(({ role, metadata }) => role !== 'system' && (metadata?.taskId === undefined || !open.has(metadata.taskId)))
      .map(({ role, content, priority, metadata }) => ({ role, content, priority, metadata }));
    return [this.event(0, 'iteration', { index: this.stepsEnded, context })];
  }

  /** The values of the team's state, when they have changed: a tool that does not run again may have set them. */
  changedState(): { state?: unknown } {
    const values: Record<string, unknown> = {};
    const state = this.host.getState();
    for (const [key, value] of Object.entries(state)) {
      this.stateKeys.add(key);
      if (survives(value)) values[key] = value;
      else this.warn(`the state ${JSON.stringify(key)} holds what JSON cannot, so it is not there after a crash`);
    }
    const deleted = [...this.stateKeys].filter((key) => state[key] === undefined);
    const text = JSON.stringify([values, deleted]);
    if (text === this.stateWritten) return {};
    this.stateWritten = text;
    return { state: { number: ++this.stateNumber, values: JSON.parse(text)[0], ...(deleted.length > 0 && { deleted }) } };
  }

  warn(what: string): void {
    if (this.warned.has(what)) return;
    this.warned.add(what);
    void Logger.warnAlways(`${this.who}: ${what}.`);
  }
}

const numbersIn = (rows: Rows, last: number): number => rows.reduce((max, { seq }) => Math.max(max, seq), last);

const keyOf = ({ name, task }: { name?: unknown; task?: unknown }): string => String(task ?? name);

/** Whether `value` is the same after its way through JSON. */
function survives(value: unknown): boolean {
  try {
    return value === undefined || isDeepStrictEqual(JSON.parse(JSON.stringify(value)), value);
  } catch {
    return false;
  }
}

/** One time that a task had its turn, or one question to the manager or the planner. */
export class Step {
  /** The rows of its turns, from before the run was cut off. */
  readonly rows: JournalEvent[] = [];
  /** The last number that is taken. */
  private last?: number;
  end?: Record<string, unknown>;
  /** The latest attempt. */
  now?: Attempt;
  private turnNow?: MemberTurn;
  private handled = false;
  private resumed = false;

  constructor(private readonly run: DurableTeam, private readonly seq: number, private readonly about: Record<string, unknown>) {
    this.now = about.turn as Attempt | undefined;
  }

  get name(): string {
    return String(this.about.name);
  }

  /** The number of the task. None for a question to the manager or the planner. */
  get task(): number | undefined {
    return this.about.task as number | undefined;
  }

  get key(): string {
    return keyOf(this.about);
  }

  /** The prompt of the task, before anything was added for its agent. */
  get prompt(): string {
    return (this.about.args as { prompt: string }).prompt;
  }

  write(consequence: string): Promise<void> {
    return this.run.put(consequence, [this.run.event(this.seq, 'tool_call', { ...this.about, turn: this.now })]);
  }

  /** The `handler` of the task begins its work. Returns whether it had begun before the run was cut off. */
  async handlerBegins(): Promise<boolean> {
    if (this.handled) return this.resumed;
    this.handled = true;
    this.resumed = this.about.handled === true;
    if (!this.resumed) {
      this.about.handled = true;
      await this.write(`so the handler of the task "${this.name}" was not run`);
    }
    return this.resumed;
  }

  /**
   * Attempt number `attempt`. When it is the one that the run was cut off in, the agent goes on
   * inside it, or gives the answer that it had given.
   *
   * @param ask - `agent` does a turn with these options
   */
  async turn(
    agent: Agent, text: string, attempt: number, retries: number, options: AgentChatOptions | undefined,
    ask: (text: string, options: AgentChatOptions) => Promise<string>,
  ): Promise<string> {
    const { run, rows, name } = this;
    if (this.now?.attempt !== attempt) {
      this.now = { attempt, retries, text, from: (this.last ??= numbersIn(rows, this.seq)) + 1 };
      await this.write(`so the task "${name}" was not run`);
    }
    const { now } = this;
    if (now.answer !== undefined) return now.answer;
    const asked = now.text!;
    const turn = this.turnNow = new MemberTurn(agent, asked, run.runId, now.from, rows.filter(({ seq }) => seq >= now.from), {
      path: run.journal.path,
      append: async (given, added) => {
        const events = [given].flat() as JournalEvent[];
        this.last = numbersIn(events, this.last ?? numbersIn(rows, this.seq));
        const result = events.find(({ kind }) => kind === 'tool_result');
        if (result) Object.assign(result.payload, run.changedState());
        await run.journal.append(events, added);
      },
    });
    try {
      now.answer = await ask(asked, withRunMark(options, { durable: turn }));
    } finally {
      this.stop();
    }
    now.text = undefined;
    await this.write(`so the run ends here: the answer of the task "${name}" is not on the disk`);
    return now.answer;
  }

  /** The next process asks again. */
  forget(): Promise<void> {
    this.now = undefined;
    return this.write(`so "${this.name}" is not asked again when the run goes on`);
  }

  /** Nothing of the turn is written any more. */
  stop(): void {
    if (this.turnNow) this.turnNow.over = true;
  }

  /** The step is done, with everything that belongs to it. */
  async finish(end: EndedTask | { result: unknown }): Promise<void> {
    const { variables = {} } = end as EndedTask;
    const lost = Object.keys(variables).filter((key) => !survives(variables[key]));
    if (lost.length > 0) {
      this.run.warn(`the task "${this.name}" published ${lost.map((key) => JSON.stringify(key)).join(', ')}, which JSON cannot hold, so it runs again after a crash`);
      return;
    }
    const unset = Object.keys(variables).filter((key) => variables[key] === undefined);
    this.end = { ...end, ...(unset.length > 0 && { unset }) };
    await this.run.put(`so the run ends here: the end of the task "${this.name}" is not on the disk`,
      [this.run.event(this.seq, 'tool_result', { ...this.end, ...this.run.changedState() }), ...this.run.hasEnded(this)]);
  }
}

/** A turn of a member, whose rows are a part of those of the team's run. */
class MemberTurn extends DurableRun {
  constructor(agent: Agent, text: string, runId: string, first: number, before: Rows, journal: Pick<RunJournal, 'path' | 'append'>) {
    super(agent, text);
    // The team opens and closes the run.
    this.journal = journal as RunJournal;
    this.runId = runId;
    this.first = first;
    this.goOn(before);
  }
}
