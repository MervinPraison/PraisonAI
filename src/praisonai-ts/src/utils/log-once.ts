import { Logger } from './logger';

const logged = new WeakSet<object>();

/** Never log `reason`, nor an error it caused: the abort it stands for is expected. */
export function expectAbort(reason: unknown): void {
  // A caller may abort with a text, and an old AbortController has no reason at all.
  if (typeof reason === 'object' && reason !== null) logged.add(reason);
}

/**
 * Log an error that passes through several layers only at the first one that reports it: its
 * message, and the rest of it (stack, cause, status) at debug level. The caller has the error itself.
 * A run that `signal` stopped did not fail: that is one line, without the partial answer.
 */
export async function logErrorOnce(message: string, error: unknown, signal?: AbortSignal): Promise<void> {
  if (typeof error === 'object' && error !== null) {
    // A run that waits for a person did not fail.
    if ((error as { code?: unknown }).code === 'RUN_SUSPENDED') return;
    const { cause } = error as { cause?: unknown };
    if (logged.has(error) || (typeof cause === 'object' && cause !== null && logged.has(cause))) return;
    logged.add(error);
  }
  if (signal?.aborted) {
    const { code, message: limit } = (signal.reason ?? {}) as { code?: unknown; message?: string };
    return Logger.info(code === 'TIME_LIMIT' ? limit! : 'The request was cancelled.');
  }
  // Providers repeat a wrong key in their answer, and logs are read by more people than have the key.
  const redact = await import('../observability/redact').catch(() => undefined);
  // A page that lost its connection cannot load it either. It still has to be told why the request failed.
  if (!redact) return Logger.error(message);
  const { redactError, redactText } = redact;
  await Logger.error(`${message}: ${redactText(error instanceof Error ? error.message : String(error))}`, Logger.detailed ? redactError(error) : undefined);
}
