/**
 * When a turn has to end: its caller aborts, or `maxExecutionTime` is used up
 * (Python parity: `ExecutionConfig.max_execution_time`, `utils/turn_limit.py`).
 *
 * One signal carries both, so everything that listens to the turn's signal (model
 * requests, waits before a retry, tools, handoffs) keeps the time limit too. What
 * does not listen (a hook, a guardrail, a memory search) is left behind: the
 * turn ends on time all the same, and nothing it does later counts.
 */
import { cancelledOr, ModelAnswerError } from '../../llm/answer-outcome';
import { linkAbortSignal, type AbortLink } from '../../utils/abort-link';
import { expectAbort } from '../../utils/log-once';
import { timerDelay } from '../../utils/timers';

/** How long a stopped turn may take to say itself how it ended, with the text it had. */
const GRACE_MS = 20;

/** `maxExecutionTime` in seconds; `undefined` when there is no limit (as in Python, also for 0). */
export function resolveTimeLimit(seconds: number | undefined | null): number | undefined {
  if (seconds === undefined || seconds === null) return undefined;
  if (typeof seconds !== 'number' || Number.isNaN(seconds) || seconds < 0) {
    throw new TypeError(`Invalid maxExecutionTime: ${String(seconds)}. Expected a non-negative number of seconds.`);
  }
  return seconds > 0 && seconds !== Infinity ? seconds : undefined;
}

/** Whether `error` says that an agent used up its `maxExecutionTime`. Doing the same again would take as long. */
export function ranOutOfTime(error: unknown): boolean {
  return (error as { code?: unknown } | null | undefined)?.code === 'TIME_LIMIT';
}

const keeps = new WeakMap<AbortSignal, () => AbortSignal>();

/**
 * From here on the turn counts: neither its caller nor its time limit can end it any more.
 * They still end what is asked beside its answer, which gets the signal that this returns.
 */
export function keepTurn(signal: AbortSignal | undefined): AbortSignal | undefined {
  return signal && keeps.get(signal)?.();
}

/** `turn`, or the reason to end it as soon as `signal` aborts, whatever the turn is waiting for. */
function untilEnded<T>(turn: Promise<T>, signal: AbortSignal): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    const stop = () => {
      timer = setTimeout(() => {
        // What the turn left behind may still fail because of it.
        expectAbort(signal.reason);
        reject(cancelledOr(undefined, signal));
      }, GRACE_MS);
    };
    signal.addEventListener('abort', stop, { once: true });
    const done = () => { clearTimeout(timer); signal.removeEventListener('abort', stop); };
    turn.then((value) => { done(); resolve(value); }, (error) => { done(); reject(error); });
  });
}

/**
 * Run one turn under the signal it was given and its time limit. The turn gets
 * a signal of its own, or none when nothing can end it.
 */
export function runTurnUntil<T>(
  agent: string,
  source: AbortSignal | undefined,
  seconds: number | undefined,
  traced: (signal: AbortSignal | undefined, bounded: (turn: () => Promise<T>) => Promise<T>) => Promise<T>,
): Promise<T> {
  return !source && seconds === undefined ? traced(undefined, (turn) => turn()) : runUntil(agent, source, seconds, traced);
}

const runUntil: typeof runTurnUntil = async (agent, source, seconds, traced) => {
  const link = linkAbortSignal(source);
  const { signal } = link;
  let beside: AbortLink | undefined;
  let timer: ReturnType<typeof setTimeout> | undefined;
  if (seconds !== undefined) {
    timer = setTimeout(() => (beside ?? link).abort(new ModelAnswerError(
      'TIME_LIMIT', `Agent ${agent} reached its time limit of ${seconds} s (maxExecutionTime).`,
    )), timerDelay(seconds * 1000));
  }
  keeps.set(signal, () => {
    link.unlink();
    return (beside ??= linkAbortSignal(source)).signal;
  });
  try {
    return await traced(signal, async (turn) => {
      try {
        if (signal.aborted) throw cancelledOr(undefined, signal);
        return await untilEnded(turn(), signal);
      } catch (error) {
        if (!signal.aborted || !ranOutOfTime(signal.reason) || error === signal.reason) throw error;
        const { message } = signal.reason as Error;
        const { partialText } = (error ?? {}) as { partialText?: string };
        throw new ModelAnswerError('TIME_LIMIT', message, partialText, signal.reason);
      }
    });
  } finally {
    clearTimeout(timer);
    link.unlink();
    beside?.unlink();
  }
};
