/**
 * What one run did, and how it ended, for `returnOutcome`. Loaded by the first
 * run that asks for it; no other run pays for it.
 */
import { onModelUsage, type AgentCostSummary } from '../features/budget';
import type { TurnTranscript } from '../features/turn-transcript';
import { PROVIDER_BLOCK_REASONS, RunOutcome, type EndedRun, type TerminalReason } from '../run-outcome';
import { openAsyncStore, type AsyncStore } from '../run-scope';
import { isSuspended } from '../run-suspended';
import type { AgentEvent, AgentMessage, StopReason } from '../simple';
import type { ModelReply, RunStep, RunToolCall } from './types';

/** What the agent notes about a turn while it runs. */
export interface TurnNotes {
  turn?: {
    transcript: TurnTranscript; stopReason: StopReason | null; replies?: ModelReply[]; restMissing?: boolean; durable?: { restored: RunToolCall[] };
  };
  /** The answer that was given. */
  answer?: string;
  /** Set once the turn is over. */
  stopReason?: StopReason;
}

interface TurnLog extends TurnNotes {
  prompt: string;
  calls: RunToolCall[];
  /** Answered from the cache: no model was asked. */
  cached?: boolean;
}

/** The turns of one run: one, or several with `planning` or an iterative `autonomy`. */
function newRunLog(meter: Meter) {
  const turns: TurnLog[] = [];
  return {
    meter,
    turns,
    /** A turn begins, and `notes` are kept about it. Returns the event sink to use in place of `onEvent`. */
    begin(notes: TurnNotes, prompt: string, onEvent?: (event: AgentEvent) => void): (event: AgentEvent) => void {
      const calls: RunToolCall[] = [];
      const answered = new Set<RunToolCall>();
      turns.push(Object.assign(notes, { prompt, calls }));
      return (event) => {
        if (event.type === 'tool_call') {
          calls.push({ callId: event.callId, name: event.name, args: event.args, ok: false, output: '' });
        } else if (event.type === 'tool_result') {
          // Some servers count their ids from zero in every round, or give two calls of one round the same.
          const call = calls.find((one) => one.callId === event.callId && !answered.has(one));
          if (call) answered.add(Object.assign(call, { ok: event.ok, output: event.output }));
        }
        onEvent?.(event);
      };
    },
  };
}
export type RunLog = ReturnType<typeof newRunLog>;

// -------------------------------------------------------------- steps, messages

function argumentsOf(text: unknown): Record<string, unknown> {
  try {
    const args = JSON.parse(String(text));
    return args && typeof args === 'object' && !Array.isArray(args) ? args : {};
  } catch {
    return {};
  }
}

/** The model calls of a turn. */
function stepsOf({ turn, answer, calls, cached }: TurnLog): Array<Omit<RunStep, 'step'>> {
  if (cached) return [];
  if (!turn) {
    // A runtime or a backend that keeps its own loop: its model calls are not seen here.
    return answer !== undefined || calls.length ? [{ text: answer ?? '', toolCalls: calls }] : [];
  }
  // Of a run that goes on after a crash, the calls from before are not told again.
  const left = [...(turn.durable?.restored ?? []), ...calls];
  return (turn.replies ?? []).map(({ text, toolCalls = [], finishReason }) => ({
    text,
    toolCalls: toolCalls.map(({ id, function: asked }): RunToolCall => {
      const at = left.findIndex(({ callId }) => callId === id);
      // Not begun: the run ended first.
      return at >= 0 ? left.splice(at, 1)[0] : { callId: id, name: asked.name, args: argumentsOf(asked.arguments), ok: false, output: '' };
    }),
    ...(finishReason && { finishReason }),
  }));
}

/** The messages of a turn, as the conversation of the agent keeps them. */
function messagesOf({ prompt, turn, answer }: TurnLog): AgentMessage[] {
  const messages: any[] = [
    { role: 'user', content: prompt },
    ...(turn?.transcript.toolRounds() ?? []),
    ...(answer === undefined ? [] : [{ role: 'assistant', content: answer }]),
  ];
  // Copies: the agent goes on with its own.
  return messages.map((message) => ({
    ...message,
    ...(message.tool_calls && { tool_calls: message.tool_calls.map((call: any) => ({ ...call, function: { ...call.function } })) }),
  }));
}

// ------------------------------------------------------------------------ usage

export interface Meter extends AgentCostSummary {
  budget: object;
  /** Count only the calls of the agent itself. */
  ownOnly?: boolean;
  /** The meter that this one is within: of a run whose tool runs an agent, or of the outcome of the same run. */
  parent?: Meter;
}

let current: AsyncStore<Meter> | null | undefined;
let opening: Promise<void> | undefined;
/** The runs in progress, where the runtime cannot say to which of them a call belongs. */
const open = new Set<Meter>();

/** A meter for the model calls of one run. */
export const newMeter = (budget: object, ownOnly?: boolean, parent?: Meter): Meter => ({ budget, ownOnly, parent, tokensIn: 0, tokensOut: 0, cost: 0, llmCalls: 0 });

function count(meter: Meter, tokensIn: number, tokensOut: number, cost: number): void {
  meter.tokensIn += tokensIn;
  meter.tokensOut += tokensOut;
  meter.cost += cost;
  meter.llmCalls++;
}

/** `run`, and in `meter` what its model calls use, also those of the agents it hands work to. */
export async function metered<T>(meter: Meter, run: () => Promise<T>): Promise<T> {
  if (current === undefined) await (opening ??= openAsyncStore<Meter>().then((store) => {
    current = store;
    onModelUsage((budget, ...used) => {
      if (current) {
        for (let one = current.getStore(); one; one = one.parent) if (!one.ownOnly || one.budget === budget) count(one, ...used);
        return;
      }
      const own = [...open].filter((one) => one.budget === budget);
      // Not known is better than wrong, when there is more than one run.
      const known = own.filter((one) => !one.parent).length === 1;
      for (const one of own) count(one, ...(known ? used : [NaN, NaN, NaN] as const));
    });
  }));
  if (current) {
    meter.parent = current.getStore();
    return current.run(meter, run);
  }
  open.add(meter);
  try {
    return await run();
  } finally {
    open.delete(meter);
  }
}

// ---------------------------------------------------------------------- outcome

/** `stopped`, when it says that the provider ended the answer. */
const cutBy = (stopped: StopReason | undefined) => PROVIDER_BLOCK_REASONS.find((reason) => reason === stopped);

/** Why a run that threw `error` ended. `stopped` is what its last turn said. */
function reasonOf(error: unknown, stopped: StopReason | undefined): [TerminalReason, StopReason] {
  const { reason } = RunOutcome.fromException(error);
  if (reason === 'suspended') return [reason, reason];
  if (stopped === 'timeout' || reason === 'hard_timeout') return ['hard_timeout', 'timeout'];
  if (reason === 'aborted') return ['aborted', 'cancelled'];
  if (stopped === 'cancelled' || reason === 'cancelled') return ['cancelled', 'cancelled'];
  const { code } = (error ?? {}) as { code?: unknown };
  // The provider ended the answer: before there was any text, or so that what there was did not pass a check.
  const cut = code === 'REFUSED' ? 'refused' : code === 'TOKEN_LIMIT' ? 'length_truncated' : cutBy(stopped) ?? 'failed';
  return [cut, stopped === undefined || stopped === 'completed' ? 'error' : stopped];
}

/** `run`, and what it did and how it ended in place of its answer or its error. */
export async function recordRun<T>(budget: object, run: (log: RunLog) => Promise<T>): Promise<EndedRun<T>> {
  const meter = newMeter(budget);
  const log = newRunLog(meter);
  const began = Date.now();
  let ended: { output: T } | { error: unknown };
  try {
    ended = { output: await metered(meter, () => run(log)) };
  } catch (error) {
    ended = { error };
  }
  const last: TurnLog | undefined = log.turns[log.turns.length - 1];
  const { tokensIn, tokensOut, cost, llmCalls } = meter;
  const did = {
    steps: log.turns.flatMap(stepsOf).map((step, i) => ({ step: i + 1, ...step })),
    messages: log.turns.flatMap(messagesOf),
    usage: { tokensIn, tokensOut, cost, llmCalls },
    durationMs: Date.now() - began,
  };

  if ('error' in ended) {
    const { error } = ended;
    const [reason, stopReason] = reasonOf(error, last?.stopReason);
    const { partialText, message } = (error ?? {}) as { partialText?: unknown; message?: unknown };
    return new RunOutcome<T>({
      ...did, reason, stopReason, cause: error,
      ...(isSuspended(error) && { runId: error.runId, pendingApprovals: error.pendingApprovals }),
      text: typeof partialText === 'string' ? partialText : '',
      error: String(message || error),
    }) as EndedRun<T>;
  }
  const { output } = ended;
  const stopReason = last?.stopReason ?? 'completed';
  return new RunOutcome<T>({
    ...did, output, stopReason,
    reason: cutBy(stopReason) ?? (stopReason === 'error' ? 'failed' : 'completed'),
    ...(stopReason === 'error' && { error: 'The model stopped with an error before the answer was complete.' }),
    text: typeof output === 'string' ? output : last?.answer ?? '',
  }) as EndedRun<T>;
}
