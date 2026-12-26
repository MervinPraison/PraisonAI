/**
 * A durable run: each step is on the disk before it is acted on, so that a program that was
 * killed leaves a record of which tools ran. Loaded by the first run of an agent with `durable`.
 *
 * Python parity: `praisonaiagents/agent/durable.py`. What is written, in this order:
 *
 *   1. `model_decision`  the calls of a reply, before the first of them is looked at
 *   2. `tool_call`       this tool begins now
 *   3. `tool_result`     what the model reads, before anybody else hears of it
 *   4. `iteration`       with the last result of the round
 *
 * Each call has a number `seq` of its own, counted over the whole run.
 *
 * A run that was cut off goes on with {@link DurableRun.resume}: the rounds that were done are
 * put back into the conversation, and the calls of the last one that have no result are looked
 * at again (loop/tool-calls.ts), without asking the model what it wanted.
 *
 * With `onApproval: 'suspend'` a run also ends at a question for a person (loop/suspend.ts).
 */
import { AsyncLocalStorage } from 'async_hooks';
import { randomUUID } from 'crypto';
import { RunJournal, type JournalEvent, type JournalKind } from '../../runtime/journal';
import { Logger } from '../../utils/logger';
import type { DbAdapter } from '../../db/types';
import { isReadOnlyToolName, ToolNotRestartSafeError } from '../../tools/decorator';
import type { AgentChatOptions } from '../options';
import { createAsyncStore, withRunMark } from '../run-scope';
import { isSuspended, RunSuspendedError, type PendingApproval } from '../run-suspended';
import type { Agent } from '../simple';
import { withOwnIds } from './run-loop';
import type { ApprovalRow, Decision, Question } from './suspend';
import { agentBehind, toolObjects } from './tool-objects';
import type { LoopMessage, LoopToolCall, ModelReply, RunToolCall } from './types';

/** What a tool is told about the call that it runs for. */
export interface DurableCall {
  runId: string;
  /** The same for every attempt at the call. */
  idempotencyKey: string;
  /** The call had begun when the run was cut off, and is made again. */
  resumed?: true;
}

/** A call of a run that was cut off, and how far it came. */
interface EarlierCall {
  seq: number;
  call: LoopToolCall;
  /** Its `tool_call` row: the tool began. */
  begun?: Record<string, unknown>;
  /** Its `approval` row: a person was asked about it. */
  asked?: ApprovalRow;
  /** What the model reads. */
  result?: string;
  ok: boolean;
}

interface EarlierRound {
  round: unknown;
  text: unknown;
  calls: EarlierCall[];
}

/** Names that begin like that of a reader. Not `query_` or `fetch_`: those can be given an UPDATE or a POST. */
const READER = /^(get|read|list|search)(?=_|[A-Z]|$)/;

/** The run that a piece of work belongs to. */
const around = createAsyncStore<DurableRun>(AsyncLocalStorage);
/** A call that hands work to another agent, which may wait for a person in a run of its own. */
interface Handed {
  /** Who gets the work. An agent that runs beside it, for a hook for example, has nothing to do with the call. */
  agent?: object;
  /** That run, when it is there from before. */
  runId?: string;
  /** Notes in the outer run which one it is. */
  began?(runId: string, journalPath: string): Promise<unknown>;
}
const handed = createAsyncStore<Handed>(AsyncLocalStorage);

/**
 * `run`, written down in the journal of `agent`. An agent that a tool or a handoff of a durable
 * run calls does not write a run of its own, as in Python: it is part of that tool call. One that
 * may wait for a person does, so that it can go on.
 *
 * @param task - the prompt as the caller gave it, before hooks and templates
 */
export async function runDurably(
  agent: Agent, task: string, options: AgentChatOptions | undefined, run: (options?: AgentChatOptions) => Promise<string>,
): Promise<string> {
  const outer = around.getStore();
  const isPart = outer && !outer.over && options?.resumeRunId === undefined;
  const given = isPart ? handed.getStore() : undefined;
  const call = given?.agent === agent ? given : undefined;
  const resumeRunId = isPart ? call?.runId : options?.resumeRunId;
  if (isPart && agent.onApproval !== 'suspend' && resumeRunId === undefined) return run(options);
  const durable = new DurableRun(agent, task, isPart ? { outer: outer.runId, began: call?.began } : undefined);
  try {
    if (resumeRunId !== undefined) await durable.resume(resumeRunId);
    const answer = await around.run(durable, () => handed.run({}, () => run(withRunMark(options, { durable }))));
    await durable.close('succeeded');
    return answer;
  } catch (error) {
    await durable.close(durable.outcomeOf(error));
    throw error;
  }
}

export class DurableRun {
  runId: string = randomUUID();
  /** Nothing is written any more: what a tool still does after a cancelled run is not part of it. */
  over = false;
  private readonly journal: RunJournal;
  private signal?: AbortSignal;
  private beginning?: Promise<void>;
  private release?: (over: boolean) => void;
  /** The calls of this round that have no result yet, with their numbers. */
  private readonly open = new Map<string, number>();
  private seq = 0;
  private round = 0;
  /** Set when the run goes on: what it did before. The last round may have calls without a result. */
  private earlier?: EarlierRound[];
  /** The calls of that last round. */
  private readonly cutOff = new Map<string, EarlierCall>();
  private unanswered?: LoopToolCall[];
  /** The calls that have their result from before, for who reports the steps of the run. */
  readonly restored: RunToolCall[] = [];

  /** @param partOf - the run of the agent that this one works for */
  constructor(private readonly agent: Agent, private readonly task: string, private readonly partOf?: { outer: string; began?: Handed['began'] }) {
    this.journal = new RunJournal(agent.journalPath);
  }

  /** The turn is ready, and no model was asked yet. */
  async begin(signal?: AbortSignal): Promise<this> {
    this.signal = signal;
    this.agent.lastDurableRunId = this.runId;
    if (this.earlier) return this;
    await (this.beginning = this.write('so the run did not begin', async () => {
      this.release = await this.journal.claim(this.runId);
      const metadata = { version: 1, explicit_resume: false, ...(this.partOf && { part_of: this.partOf.outer }) };
      await this.journal.openRun(this.runId, { agent: this.agent.name, task: this.task, metadata });
    }));
    await this.partOf?.began?.(this.runId, this.journal.path);
    return this;
  }

  /** Go on with a run that was cut off. Throws before a model is asked when that cannot be. */
  async resume(runId: string): Promise<void> {
    const { journal } = this;
    const read = <T>(work: () => Promise<T>) => this.write('so the run was not resumed', work);
    const check = async () => {
      const meta = await read(() => journal.runMeta(runId));
      if (!meta) throw new Error(`Cannot resume unknown durable run '${runId}'`);
      if (meta.status !== 'running') throw Object.assign(new Error(`Cannot resume terminal durable run '${runId}' (status='${meta.status}')`), { code: 'RUN_ENDED' });
      // The run of a tool call is known by the call. Its prompt may differ, when a hook adds the time to it for example.
      if (!this.partOf && meta.task !== this.task) {
        throw new Error(`Resume prompt does not match the prompt recorded for durable run '${runId}'; resume with (await journal.runMeta('${runId}')).task`);
      }
    };
    await check();
    this.release = await read(() => journal.claim(runId));
    if (!this.release) {
      throw Object.assign(new Error(`Cannot resume durable run '${runId}': another program, or another call of this one, is working on it`), { code: 'RUN_IN_USE' });
    }
    // It may have ended before this program had it.
    await check();
    const events = await read(() => journal.events(runId));
    this.round = ((await read(() => journal.lastIteration(runId))) ?? -1) + 1;
    this.seq = events.reduce((last, { seq }) => Math.max(last, seq), -1) + 1;
    this.earlier = roundsOf(events);
    this.agent.lastDurableRunId = this.runId = runId;
    await read(() => journal.openRun(runId));
  }

  /** The run goes on. */
  get resumed(): boolean {
    return this.earlier !== undefined;
  }

  /**
   * Add what the run did before to `messages`, once. Returns the number of model calls in it.
   *
   * @param replies - gets those calls too, when somebody wants to know every reply of the model
   */
  restore(messages: LoopMessage[], replies?: ModelReply[]): number {
    const rounds = this.earlier?.splice(0) ?? [];
    for (const { text, calls } of rounds) {
      const toolCalls = calls.map(({ call }) => call);
      messages.push({ role: 'assistant', content: text as string, tool_calls: toolCalls });
      replies?.push({ text: String(text ?? ''), toolCalls, finishReason: 'tool_calls' });
      const done = calls.flatMap((one) => doneOf(one) ?? []);
      this.restored.push(...done);
      if (done.length === calls.length) {
        messages.push(...done.map(({ callId, name, output }) => ({ role: 'tool', tool_call_id: callId, name, content: output })));
        continue;
      }
      // The last one: `roundsOf` sees to it.
      this.unanswered = toolCalls;
      for (const one of calls) {
        this.cutOff.set(one.call.id, one);
        if (!isAnswered(one)) this.open.set(one.call.id, one.seq);
      }
    }
    return rounds.length;
  }

  /** The calls at the end of the restored conversation that still need an answer. Given once. */
  takeUnanswered(): LoopToolCall[] | undefined {
    const calls = this.unanswered;
    this.unanswered = undefined;
    return calls;
  }

  /** A call of the round that the run was cut off in, when it has its result. */
  resultBefore(id: string): RunToolCall | undefined {
    const earlier = this.cutOff.get(id);
    return earlier && doneOf(earlier);
  }

  /**
   * What the model reads when the tool was at work as the run was cut off, and must not run again: it may have
   * done its work. It runs again when it says that it can, or says nothing and has the name of one that only
   * reads. (`isReadOnlyToolName` alone, which Python asks here, says yes to `pay`.) An agent behind a tool or a
   * handoff has tools of its own, so its name says nothing.
   *
   * @param run - the function of the tool, when the agent still has it
   */
  refusal(id: string, name: string, run: Function | undefined): string | undefined {
    const { begun, asked } = this.cutOff.get(id) ?? {};
    // The agent behind it has a run of its own, which knows what was done.
    if (!begun || (asked?.run && agentBehind(run)?.durable)) return undefined;
    const tool = run && toolObjects.get(run) as { restartSafe?: unknown } | undefined;
    const safe = tool?.restartSafe ?? (!agentBehind(run) && READER.test(name) && isReadOnlyToolName(name));
    if (safe === true) return undefined;
    const { message, errorType } = new ToolNotRestartSafeError(name);
    return JSON.stringify({
      error: `${message} It may have done its work: do not call it again before you know that it did not.`,
      error_type: errorType, not_safely_resumable: true, restart_safe: false,
    });
  }

  /** What was asked about a call before the run went on. It runs with these arguments, if at all. */
  askedBefore(id: string): ApprovalRow | undefined {
    return this.cutOff.get(id)?.asked;
  }

  /** Whether a call may run, or the question that stays open. */
  async approval(question: Omit<Question, 'before' | 'change'>): Promise<Decision> {
    const { id, name } = question.call;
    const { decideOrAsk } = await import('./suspend');
    return decideOrAsk({ ...question, before: this.askedBefore(id), change: (next) => this.changeRow(id, name, next) });
  }

  /** Run a call that hands work to another agent. The run of that one goes on with this one. */
  handing<T>({ id, name, args }: Question['call'], agent: object, work: () => Promise<T>): Promise<T> {
    let runId = this.askedBefore(id)?.run?.id;
    return handed.run({
      agent,
      runId,
      began: (its, journal) => {
        runId = its;
        return this.changeRow(id, name, (row) => ({ ...(row ?? { tool_call_id: id, name, args }), run: { id: its, journal } }));
      },
    }, work).catch((error) => {
      // This run cannot wait for an agent that ran beside it: it does not know that one's questions.
      throw isSuspended(error) && error.runId !== runId ? new Error(error.message) : error;
    });
  }

  /** What the run throws when somebody has to answer first. */
  suspended(pendingApprovals: readonly PendingApproval[]): RunSuspendedError {
    return new RunSuspendedError({ runId: this.runId, agentName: this.agent.name, journalPath: this.journal.path, pendingApprovals });
  }

  private changeRow(id: string, name: string, next: (row: ApprovalRow | undefined) => ApprovalRow): Promise<ApprovalRow> {
    return this.write(`so nobody can be asked about the tool "${name}"`, () => this.journal.change(
      this.runId, this.open.get(id)!, 'approval', (row) => next(row as ApprovalRow | undefined))) as Promise<ApprovalRow>;
  }

  /** The answer, when the run was cut off after its turn was saved in the `db` of the agent. */
  async savedAnswer(db: DbAdapter, sessionId: string): Promise<string | undefined> {
    if (!this.resumed) return undefined;
    const rows = await db.getMessages(sessionId).catch(() => []);
    const last = rows.filter(({ id }) => String(id).startsWith(this.rowId(''))).pop();
    return last?.role === 'assistant' && !(last.toolCalls as unknown[] | undefined)?.length ? last.content ?? undefined : undefined;
  }

  /** The id of a message of this run in the `db`, the same after a resume, so that it is not kept twice. */
  rowId(at: number | ''): string {
    return `durable:${this.runId}:${at}`;
  }

  /** The model wants these tools. Written before the first of them is looked at. */
  async decided(text: unknown, calls: readonly LoopToolCall[]): Promise<void> {
    // The round that the run was cut off in.
    if (this.open.size) return;
    this.cutOff.clear();
    const { round } = this;
    const events = calls.map((call, at) => {
      this.open.set(call.id, this.seq + at);
      // One call in each message, as Python writes it. The whole call: some providers add fields that they want back.
      return this.event(this.seq + at, 'model_decision', { message: { role: 'assistant', content: at === 0 ? text ?? '' : '', tool_calls: [call] }, round });
    });
    this.seq += calls.length;
    const names = calls.map((call) => `"${call.function.name}"`).join(', ');
    await this.write(`so ${calls.length === 1 ? 'the tool' : 'the tools'} ${names} ${calls.length === 1 ? 'was' : 'were'} not run`,
      () => this.journal.append(events, true));
  }

  /** The tool begins now. */
  async begins({ id, name, args }: { id: string; name: string; args: unknown }): Promise<DurableCall> {
    const late = () => { if (this.over) throw new Error(`The run was over before the tool "${name}" began.`); };
    late();
    const seq = this.open.get(id)!;
    const begun = this.cutOff.get(id)?.begun;
    const idempotencyKey = String(begun?.idempotency_key ?? `${this.runId}:${seq}:${name}`);
    await this.write(`so the tool "${name}" was not run`,
      () => this.journal.append(this.event(seq, 'tool_call', { name, args, tool_call_id: id, idempotency_key: idempotencyKey }), !begun));
    late();
    return { runId: this.runId, idempotencyKey, ...(begun && { resumed: true }) };
  }

  /** The call has its result, also when it was refused or failed: `result` is the text that the model reads. */
  async ended(id: string, result: string, ok: boolean): Promise<void> {
    if (this.over) return;
    const seq = this.open.get(id)!;
    this.open.delete(id);
    const events = [this.event(seq, 'tool_result', { tool_call_id: id, result, ok })];
    if (this.open.size === 0) {
      events.push(this.event(this.round, 'iteration', { index: this.round }));
      this.round++;
    }
    await this.write('so the run ends here: a tool has ended whose result is not on the disk', () => this.journal.append(events, true));
  }

  /** How a run that threw `error` ended. Undefined: it did not, and can go on later, when a server is back for example. */
  outcomeOf(error: unknown): 'cancelled' | 'failed' | undefined {
    if (isSuspended(error)) return undefined;
    if (this.signal?.aborted) return this.signal.reason?.code === 'RUN_GOES_ON_LATER' ? undefined : 'cancelled';
    const { name, isRetryable } = (error ?? {}) as { name?: string; isRetryable?: boolean };
    return name === 'ToolExecutionError' && isRetryable === false ? 'failed' : undefined;
  }

  /** Never throws: the answer is there, or a better error is on its way. */
  async close(outcome: 'succeeded' | 'failed' | 'cancelled' | undefined): Promise<void> {
    if (this.over) return;
    this.over = true;
    // Cancelled while the journal was being opened: nobody else would close it.
    await this.beginning?.catch(() => undefined);
    try {
      if (outcome && this.release) await this.journal.closeRun(this.runId, outcome);
    } catch (error) {
      outcome = undefined;
      await Logger.warnAlways(`Agent ${this.agent.name}: the end of the run ${this.runId} could not be written to ${this.journal.path}, so it stays open there:`, error);
    }
    this.release?.(outcome !== undefined);
    await this.journal.close().catch(() => undefined);
  }

  private event(seq: number, kind: JournalKind, payload: Record<string, unknown>): JournalEvent {
    return { runId: this.runId, seq, kind, payload };
  }

  /** `work`, or an error that ends the run, because the next step must not be taken. */
  private async write<T>(consequence: string, work: () => Promise<T>): Promise<T> {
    try {
      return await work();
    } catch (error) {
      const message = String((error as Error)?.message ?? error);
      // Python does not know the lock of a run.
      const why = /UNIQUE constraint/i.test(message) ? 'another program is writing this run' : message;
      throw Object.assign(new Error(`Agent ${this.agent.name}: the journal ${this.journal.path} could not be written, ${consequence}. ${why}`), {
        code: 'JOURNAL_NOT_WRITTEN', runId: this.runId, cause: error,
      });
    }
  }
}

const isAnswered = ({ result }: EarlierCall): boolean => result !== undefined;

function doneOf({ call, begun, result, ok }: EarlierCall): RunToolCall | undefined {
  if (result === undefined) return undefined;
  // Of a call through the tool search, `begun` has the tool inside it.
  return { callId: call.id, name: String(begun?.name ?? call.function.name), args: (begun?.args ?? {}) as RunToolCall['args'], ok, output: result };
}

/**
 * The rounds of a run, from its rows. Only the last one has calls without a result. Python notes
 * no round, so there each call is one of its own; those without a result are put together.
 */
function roundsOf(events: readonly JournalEvent[]): EarlierRound[] {
  const rowOf = (kind: JournalKind) => new Map(events.filter((event) => event.kind === kind).map(({ seq, payload }) => [seq, payload]));
  const [begun, asked, results] = [rowOf('tool_call'), rowOf('approval'), rowOf('tool_result')];
  const rounds: EarlierRound[] = [];
  for (const [seq, { message, round }] of rowOf('model_decision')) {
    const { content: text, tool_calls: [call] = [] } = (message ?? {}) as LoopMessage;
    if (!call?.function) continue;
    const answered = results.get(seq);
    const one: EarlierCall = {
      seq, call, begun: begun.get(seq), asked: asked.get(seq) as ApprovalRow | undefined, ok: answered?.ok !== false,
      ...(answered && { result: typeof answered.result === 'string' ? answered.result : JSON.stringify(answered.result ?? null) }),
    };
    const last = rounds[rounds.length - 1];
    if (last && round !== undefined && last.round === round) last.calls.push(one);
    else rounds.push({ round, text, calls: [one] });
  }
  const done = rounds.filter(({ calls }) => calls.every(isAnswered));
  const open = rounds.filter((round) => !done.includes(round));
  if (open.length < 2) return [...done, ...open];
  const calls = open.flatMap((round) => round.calls);
  const own = withOwnIds(calls.map(({ call }) => call));
  return [...done, { ...open[0], calls: calls.map((one, at) => ({ ...one, call: own[at] })) }];
}
