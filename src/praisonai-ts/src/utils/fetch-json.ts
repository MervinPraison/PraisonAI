/** Call the HTTP API of a service. */
import { linkAbortSignal } from './abort-link';
import { timerDelay } from './timers';

export interface FetchTextOptions {
  method?: string;
  headers?: Record<string, string>;
  body?: string;
  signal?: AbortSignal;
  /** Default: 30000. */
  timeoutMs?: number;
  /** Default: 'manual', a redirect is not followed, so a key goes to one host only. */
  redirect?: 'manual' | 'follow';
}

/** The answer as text, whatever its status. */
export async function fetchText(service: string, url: string, options: FetchTextOptions = {}): Promise<{ status: number; statusText: string; headers: Headers; text: string }> {
  const { signal, timeoutMs = 30_000, ...request } = options;
  const link = linkAbortSignal(signal);
  let late = false;
  const timer = setTimeout(() => {
    late = true;
    link.abort();
  }, timerDelay(timeoutMs));
  try {
    const response = await fetch(url, { redirect: 'manual', ...request, signal: link.signal });
    const { status, statusText, headers } = response;
    return { status, statusText, headers, text: await response.text() };
  } catch (error) {
    signal?.throwIfAborted();
    if (late) throw new Error(`${service} did not answer within ${timeoutMs / 1000} seconds`);
    const cause = (error as { cause?: { message?: string; code?: string } }).cause;
    throw Object.assign(new Error(`${service} could not be reached: ${cause?.message || cause?.code || (error as Error).message}`), { cause: error });
  } finally {
    clearTimeout(timer);
    link.unlink();
  }
}

/**
 * The parsed JSON answer. `body` is sent as JSON, with POST unless `method` says
 * otherwise. An error names the service and says what it answered, never what was sent.
 */
export async function fetchJson<T = any>(
  service: string,
  url: string,
  { body, headers, ...options }: Omit<FetchTextOptions, 'body'> & { body?: unknown } = {},
): Promise<T> {
  const { status, text } = await fetchText(service, url, {
    ...(body !== undefined && { method: 'POST', body: JSON.stringify(body) }),
    headers: { accept: 'application/json', ...(body !== undefined && { 'content-type': 'application/json' }), ...headers },
    ...options,
  });
  if (status < 200 || status >= 300) throw new Error(`${service} answered with status ${status}${text ? `: ${text.slice(0, 300)}` : ''}`);
  try {
    return JSON.parse(text) as T;
  } catch {
    throw new Error(`${service} did not answer with JSON`);
  }
}
