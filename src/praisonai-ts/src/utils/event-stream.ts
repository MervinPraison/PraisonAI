import { linkAbortSignal } from './abort-link';
import { expectAbort } from './log-once';

/**
 * Turn a run that reports what it does through `emit` into something to read
 * with `for await`. The run starts at the first read and gets a signal that
 * aborts with `source`, or when the reader stops reading.
 *
 * @param run - must not reject: it reports a failure as its last event.
 */
export async function* streamRun<Event>(
  source: AbortSignal | undefined,
  run: (emit: (event: Event) => void, signal: AbortSignal) => Promise<void>,
): AsyncGenerator<Event, void, undefined> {
  const link = linkAbortSignal(source);
  let queue: Event[] = [];
  let wake: (() => void) | undefined;
  let done = false;

  const finished = run((event) => {
    if (done) return;
    queue.push(event);
    wake?.();
  }, link.signal).finally(() => {
    done = true;
    wake?.();
  });

  try {
    while (!done || queue.length > 0) {
      if (queue.length === 0) {
        await new Promise<void>((resolve) => { wake = resolve; });
        continue;
      }
      // Taken as a whole: shift() on a long backlog costs time for every event still waiting.
      const waiting = queue;
      queue = [];
      for (const event of waiting) yield event;
    }
    await finished;
  } finally {
    link.unlink();
    if (!done) {
      done = true;
      link.abort();
      // Not reading on is a choice, not a failure to report.
      expectAbort(link.signal.reason);
    }
  }
}
