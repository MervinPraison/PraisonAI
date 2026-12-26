/**
 * Fills the `runs` and `tool_calls` of a database while an agent works.
 *
 * Python parity: `Agent._start_run` / `_end_run` (praisonaiagents
 * `agent/memory_mixin.py`), which record each turn with its status and metrics.
 * Traces and spans are filled by `./trace-adapter.ts`, on request.
 *
 * Recording must never disturb a turn: it is not waited for while the model
 * works, and a database that fails is reported once.
 */
import type { AgentEvent } from '../agent/simple';
import { isSuspended } from '../agent/run-suspended';
import type { AgentCostSummary } from '../agent/features/budget';
import { redact, redactText } from '../observability/redact';
import { Logger } from '../utils/logger';
import { randomUUID } from '../utils/uuid';
import type { DbAdapter, DbRun, DbToolCall } from './types';

export interface RecordedRun {
  /** The agent, whose runs share the counts of `usage()`. */
  agent: object;
  /** Id of the run: the `runId` of its messages. */
  id: string;
  /** The id was given to the agent, so its turns, and a later program, go on with one run. */
  given?: boolean;
  sessionId: string;
  agentName: string;
  model?: string;
  /** What the agent has used so far. */
  usage(): AgentCostSummary;
}

const reported = new WeakSet<DbAdapter>();
/** The runs in progress of each agent. */
const running = new WeakMap<object, Set<RunRecorder>>();

export class RunRecorder {
  private readonly before: AgentCostSummary;
  private readonly calls = new Map<string, DbToolCall>();
  private queue: Promise<void> = Promise.resolve();
  /** Another run of the same agent went on at the same time. */
  private overlapped = false;

  private constructor(private readonly db: DbAdapter, private readonly run: RecordedRun) {
    this.before = run.usage();
  }

  /** Start to record a run, or `undefined` when the adapter only keeps messages. */
  static start(db: DbAdapter, run: RecordedRun): RunRecorder | undefined {
    if (typeof db.createRun !== 'function' || typeof db.updateRun !== 'function') return undefined;
    const recorder = new RunRecorder(db, run);
    const others = running.get(run.agent) ?? new Set<RunRecorder>();
    running.set(run.agent, others);
    for (const other of others) other.overlapped = recorder.overlapped = true;
    others.add(recorder);
    const startedAt = Date.now();
    recorder.add(async () => {
      if (typeof db.getSession === 'function' && typeof db.createSession === 'function' && !(await db.getSession(run.sessionId))) {
        await db.createSession({ id: run.sessionId, createdAt: startedAt, updatedAt: startedAt, metadata: { agentName: run.agentName } });
      }
      if (await recorder.known()) return db.updateRun(run.id, { status: 'running' });
      await db.createRun({ id: run.id, sessionId: run.sessionId, agentName: run.agentName, status: 'running', startedAt });
    });
    return recorder;
  }

  /** What is recorded under a given id already. */
  private async known(): Promise<DbRun | null | undefined> {
    return this.run.given && typeof this.db.getRun === 'function' ? this.db.getRun(this.run.id) : undefined;
  }

  /** The event sink to use in place of `onEvent`. */
  watch(onEvent?: (event: AgentEvent) => void): (event: AgentEvent) => void {
    return (event) => {
      if (event.type === 'tool_call') this.toolStarted(event);
      else if (event.type === 'tool_result') this.toolEnded(event);
      onEvent?.(event);
    };
  }

  /** The run is over: with an answer, or with `failure`. Resolves once everything is written. */
  async end(failure?: { error: unknown }): Promise<void> {
    running.get(this.run.agent)?.delete(this);
    const completedAt = Date.now();
    // It goes on once a person has answered.
    const waits = isSuspended(failure?.error);
    // A tool that was still at work when the run ended.
    if (!waits) for (const call of this.calls.values()) this.save({ ...call, status: 'failed', completedAt, error: 'The run ended before the tool did.' });
    const { tokensIn, tokensOut, cost, llmCalls } = this.run.usage();
    const promptTokens = tokensIn - this.before.tokensIn;
    const completionTokens = tokensOut - this.before.tokensOut;
    const known = !this.overlapped && promptTokens + completionTokens > 0;
    this.add(async () => {
      // Its earlier turns count as well.
      const { tokenUsage, metadata } = (await this.known()) ?? {};
      await this.db.updateRun(this.run.id, {
        status: waits ? 'pending' : failure ? 'failed' : 'completed',
        ...(!waits && { completedAt }),
        ...(failure && !waits ? { error: redactText(String((failure.error as Error)?.message ?? failure.error)) } : {}),
        ...(known ? {
          tokenUsage: {
            promptTokens: promptTokens + (tokenUsage?.promptTokens ?? 0),
            completionTokens: completionTokens + (tokenUsage?.completionTokens ?? 0),
            totalTokens: promptTokens + completionTokens + (tokenUsage?.totalTokens ?? 0),
          },
        } : {}),
        metadata: {
          ...metadata,
          ...(this.run.model ? { model: this.run.model } : {}),
          ...(known ? { cost: cost - this.before.cost + (metadata?.cost ?? 0), llmCalls: llmCalls - this.before.llmCalls + (metadata?.llmCalls ?? 0) } : {}),
        },
      });
      await this.db.updateSession?.(this.run.sessionId, { updatedAt: completedAt });
    });
    await this.queue;
  }

  private toolStarted({ callId, name, args }: Extract<AgentEvent, { type: 'tool_call' }>): void {
    this.calls.set(callId, {
      // Not the provider's id: some count from zero in every run.
      id: randomUUID(), runId: this.run.id, name, arguments: JSON.stringify(redact(args) ?? {}), status: 'pending', startedAt: Date.now(),
    });
  }

  private toolEnded({ callId, ok, output }: Extract<AgentEvent, { type: 'tool_result' }>): void {
    const call = this.calls.get(callId);
    if (!call) return;
    this.calls.delete(callId);
    const text = redactText(String(output));
    this.save({ ...call, completedAt: Date.now(), ...(ok ? { status: 'completed', result: text } : { status: 'failed', error: text }) });
  }

  private save(call: DbToolCall): void {
    if (typeof this.db.saveToolCall === 'function') this.add(() => this.db.saveToolCall(call));
  }

  /** Writes go one after the other, behind the turn. */
  private add(write: () => Promise<void>): void {
    this.queue = this.queue.then(write).catch(async (error) => {
      if (reported.has(this.db)) return;
      reported.add(this.db);
      await Logger.warnAlways(`Agent ${this.run.agentName}: a run of chat ${this.run.sessionId} could not be recorded:`, error);
    });
  }
}
