/** How the runs of agents, teams and workflows end when they are cancelled. */

import { cancelledOr } from '../llm/answer-outcome';
import { expectAbort } from '../utils/log-once';

export function throwIfCancelled(signal: AbortSignal | undefined): void {
  if (signal?.aborted) throw cancelledOr(undefined, signal);
}

/** `work`, or a rejection the moment `signal` aborts, also when something in the work does not stop. */
export function untilAborted<T>(work: Promise<T>, signal: AbortSignal | undefined): Promise<T> {
  if (!signal) return work;
  return new Promise((resolve, reject) => {
    const stop = () => {
      // The run says once that it was cancelled: not every agent at work as well.
      if (typeof signal.reason === 'object' && signal.reason !== null) expectAbort(signal.reason);
      reject(cancelledOr(undefined, signal));
    };
    if (signal.aborted) stop();
    else signal.addEventListener('abort', stop, { once: true });
    work.then(resolve, reject);
  });
}
