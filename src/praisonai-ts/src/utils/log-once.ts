import { Logger } from './logger';

const logged = new WeakSet<object>();

/** Never log `reason`, nor an error it caused: the abort it stands for is expected. */
export function expectAbort(reason: object): void {
  logged.add(reason);
}

/** Log an error that passes through several layers only at the first one that reports it. */
export async function logErrorOnce(message: string, error: unknown): Promise<void> {
  if (typeof error === 'object' && error !== null) {
    const { cause } = error as { cause?: unknown };
    if (logged.has(error) || (typeof cause === 'object' && cause !== null && logged.has(cause))) return;
    logged.add(error);
  }
  await Logger.error(`${message}: ${error instanceof Error ? error.message : String(error)}`, error);
}
