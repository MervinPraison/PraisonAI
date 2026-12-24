import { Logger } from './logger';

const logged = new WeakSet<object>();

/** Log an error that passes through several layers only at the first one that reports it. */
export async function logErrorOnce(message: string, error: unknown): Promise<void> {
  if (typeof error === 'object' && error !== null) {
    if (logged.has(error)) return;
    logged.add(error);
  }
  await Logger.error(`${message}: ${error instanceof Error ? error.message : String(error)}`, error);
}
