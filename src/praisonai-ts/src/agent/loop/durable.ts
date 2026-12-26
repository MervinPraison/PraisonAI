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
 */
import { AsyncLocalStorage } from 'async_hooks';
import { randomUUID } from 'crypto';
import { RunJournal, type JournalEvent, type JournalKind } from '../../runtime/journal';
import { Logger } from '../../utils/logger';
import type { AgentChatOptions } from '../options';
import { createAsyncStore, withRunMark } from '../run-scope';
import type { Agent } from '../simple';
import type { LoopToolCall } from './types';

/** What a tool is told about the call that it runs for. */
export interface DurableCall {
  runId: string;
  /** The same for every attempt at the call. */
  idempotencyKey: string;
}

/** The run that a piece of work belongs to. */
const around = createAsyncStore<DurableRun>(AsyncLocalStorage);

/**
 * `run`, written down in the journal of `agent`. An agent that a tool or a handoff of a durable
 * run calls does not write a run of its own, as in Python: it is part of that tool call.
 *
 * @param task - the prompt as the caller gave it, before hooks and templates
 */
export async function runDurably(
  agent: Agent, task: string, options: AgentChatOptions | undefined, run: (options?: AgentChatOptions) => Promise<string>,
): Promise<string> {
  const outer = around.getStore();
  if (outer && !outer.over) return run(options);
  const durable = new DurableRun(agent, task);
  try {
    const answer = await around.run(durable, () => run(withRunMark(options, { durable })));
    await durable.close('succeeded');
    return answer;
  } catch (error) {
    await durable.close(durable.outcomeOf(error));
    throw error;
  }
}

export class DurableRun {
  readonly runId: string = randomUUID();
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

  constructor(private readonly agent: Agent, private readonly task: string) {
    this.journal = new RunJournal(agent.journalPath);
  }

  /** The turn is ready, and no model was asked yet. */
  async begin(signal?: AbortSignal): Promise<this> {
    this.signal = signal;
    this.agent.lastDurableRunId = this.runId;
    await (this.beginning = this.write('so the run did not begin', async () => {
      this.release = await this.journal.claim(this.runId);
      await this.journal.openRun(this.runId, { agent: this.agent.name, task: this.task, metadata: { version: 1, explicit_resume: false } });
    }));
    return this;
  }

  /** The model wants these tools. Written before the first of them is looked at. */
  async decided(text: unknown, calls: readonly LoopToolCall[]): Promise<void> {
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
    const seq = this.open.get(id)!;
    const idempotencyKey = `${this.runId}:${seq}:${name}`;
    await this.write(`so the tool "${name}" was not run`,
      () => this.journal.append(this.event(seq, 'tool_call', { name, args, tool_call_id: id, idempotency_key: idempotencyKey }), true));
    if (this.over) throw new Error(`The run was over before the tool "${name}" began.`);
    return { runId: this.runId, idempotencyKey };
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
    if (this.signal?.aborted) return 'cancelled';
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
  private async write(consequence: string, work: () => Promise<void>): Promise<void> {
    try {
      await work();
    } catch (error) {
      const message = String((error as Error)?.message ?? error);
      // Python does not know the lock of a run.
      const why = /UNIQUE constraint/i.test(message) ? 'another program is writing this run' : message;
      throw Object.assign(new Error(`Agent ${this.agent.name}: the journal ${this.journal.path} could not be written, ${consequence}. ${why}`), {
        code: 'JOURNAL_NOT_WRITTEN', cause: error,
      });
    }
  }
}
