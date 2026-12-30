/**
 * Sending a failed model request again: the one policy for every client.
 *
 * A client owns its retries: OpenAI's and the AI SDK's own are switched off
 * where this is used, so that two layers never multiply. An Agent with `retry`
 * counts the tries itself and gives its client none.
 */

import { timerDelay } from '../utils/timers';
import { cancelledOr, ModelAnswerError } from './answer-outcome';

/** Tries after the first one: a call that keeps failing sends three requests. */
export const DEFAULT_MAX_RETRIES = 2;

/** Codes that say the account cannot pay (as in Python). Waiting does not help. */
const NO_CREDIT_CODES = new Set([
  'insufficient_quota', 'billing_not_active', 'billing_hard_limit_reached', 'credit_balance_exhausted',
  'project_spend_limit_exceeded', 'api_key_spend_limit_exceeded', 'organization_spend_limit_exceeded', 'organization_usage_limit_exceeded',
]);

const NETWORK_CODES = new Set([
  'ECONNRESET', 'ECONNREFUSED', 'ECONNABORTED', 'ETIMEDOUT', 'EPIPE', 'EAI_AGAIN', 'ENOTFOUND', 'ENETUNREACH', 'EHOSTUNREACH',
  'UND_ERR_SOCKET', 'UND_ERR_CONNECT_TIMEOUT', 'UND_ERR_HEADERS_TIMEOUT', 'TIMEOUT',
]);

/** What clients and runtimes say when no answer came back and there is no code. */
const NETWORK_MESSAGE = /^(?:connection error|request timed out|fetch failed|failed to fetch|load failed|network ?error)/i;

/** An error and the ones it was made from. */
function chain(error: unknown): any[] {
  const found: any[] = [];
  let current: any = error;
  while (current && typeof current === 'object' && !found.includes(current)) {
    found.push(current);
    current = current.cause;
  }
  return found;
}

/** Whether the provider said that the account has no credit left. */
export function isOutOfCredit(error: unknown): boolean {
  return chain(error).some((each) =>
    // `error` is OpenAI's parsed body, `data` the AI SDK's.
    [each, each.error, each.error?.error, each.data?.error].some((said) =>
      NO_CREDIT_CODES.has(String(said?.code).toLowerCase()) || NO_CREDIT_CODES.has(String(said?.type).toLowerCase())));
}

function header(error: unknown, name: string): string | undefined {
  for (const each of chain(error)) {
    // The AI SDK calls them responseHeaders.
    const headers = each.headers ?? each.responseHeaders ?? each.response?.headers;
    const value = typeof headers?.get === 'function' ? headers.get(name) : headers?.[name];
    if (value) return String(value);
  }
  return undefined;
}

/** Whether the same request may succeed if it is sent again. */
export function isTransientError(error: unknown): boolean {
  const errors = chain(error);
  // The answer had begun, or the caller stopped it.
  if (errors.some((each) => each instanceof ModelAnswerError || each.name === 'AbortError' || each.code === 'CANCELLED')) return false;
  if (isOutOfCredit(error)) return false;
  const status = errors.map((each) => each.status ?? each.statusCode ?? each.response?.status).find((each) => typeof each === 'number' && each >= 400);
  if (status !== undefined) return status === 408 || status === 409 || status === 429 || status >= 500;
  return errors.some((each) => NETWORK_CODES.has(String(each.code)) || NETWORK_MESSAGE.test(String(each.message)));
}

/** Whether the request was sent and the wait for its answer ran out. The provider may still finish it, and charge for it. */
function gaveUpWaiting(error: unknown): boolean {
  const errors = chain(error);
  return !errors.some((each) => each.code === 'UND_ERR_CONNECT_TIMEOUT')
    && errors.some((each) => each.code === 'TIMEOUT' || each.code === 'UND_ERR_HEADERS_TIMEOUT' || /^request timed out/i.test(String(each.message)));
}

/** The same, but not after a time-out; and a server that says whether to try again (`x-should-retry`) decides. */
export function worthRetrying(error: unknown): boolean {
  const advice = header(error, 'x-should-retry');
  return advice === 'true' || (advice !== 'false' && isTransientError(error) && !gaveUpWaiting(error));
}

/** The wait that the server asked for with the failure, when it asked for less than a minute. */
export function requestedDelayMs(error: unknown): number | undefined {
  const ms = Number.parseFloat(header(error, 'retry-after-ms') ?? '');
  const after = header(error, 'retry-after') ?? '';
  const asked = !Number.isNaN(ms) ? ms : /^\s*[\d.]+\s*$/.test(after) ? Number.parseFloat(after) * 1000 : Date.parse(after) - Date.now();
  return asked >= 0 && asked < 60_000 ? asked : undefined;
}

/** What the server asked for, else 0.5 s, 1 s, 2 s, ... less some jitter. */
function retryDelayMs(error: unknown, attempt: number): number {
  return requestedDelayMs(error) ?? Math.min(500 * 2 ** attempt, 8000) * (1 - Math.random() * 0.25);
}

/** Wait for `ms`, or until `signal` aborts. */
export function wait(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal?.aborted) return resolve();
    const wake = () => {
      clearTimeout(timer);
      signal?.removeEventListener('abort', wake);
      resolve();
    };
    const timer = setTimeout(wake, timerDelay(ms));
    signal?.addEventListener('abort', wake, { once: true });
  });
}

let checkRetry: (() => void) | undefined;

/** `check` runs before a request is sent again, and throws to refuse it: another call may have spent a shared budget meanwhile. */
export function checkBeforeRetry(check: () => void): void {
  checkRetry = check;
}

/** Run `send`, and again after each transient failure that is not a time-out. Aborting `signal` ends the wait too. */
export async function withRetries<T>(
  send: () => Promise<T>,
  { maxRetries = DEFAULT_MAX_RETRIES, signal }: { maxRetries?: number; signal?: AbortSignal } = {}
): Promise<T> {
  for (let attempt = 0; ; attempt++) {
    try {
      return await send();
    } catch (error) {
      if (signal?.aborted) throw (error as { code?: unknown } | null)?.code === 'CANCELLED' ? error : cancelledOr(error, signal);
      if (attempt >= maxRetries || !worthRetrying(error)) throw error;
      await wait(retryDelayMs(error, attempt), signal);
      if (signal?.aborted) throw cancelledOr(error, signal);
      checkRetry?.();
    }
  }
}
