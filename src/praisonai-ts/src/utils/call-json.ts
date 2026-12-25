/** One small JSON call over fetch(), for the SDK's own REST adapters. */
export interface ApiCall {
  method?: string;
  headers?: Record<string, string>;
  json?: unknown;
  timeoutMs?: number;
  signal?: AbortSignal;
}

/** Call an API and return its status, headers and JSON body. Network failures reject. */
export async function callJson(url: string, call: ApiCall = {}): Promise<{ status: number; headers: Headers; body: any }> {
  const timeout = new AbortController();
  const stop = () => timeout.abort(call.signal?.reason);
  if (call.signal?.aborted) stop();
  call.signal?.addEventListener('abort', stop, { once: true });
  const timer = setTimeout(
    () => timeout.abort(Object.assign(new Error('request timed out'), { name: 'TimeoutError' })),
    call.timeoutMs ?? 30_000,
  );
  try {
    const response = await fetch(url, {
      method: call.method ?? (call.json === undefined ? 'GET' : 'POST'),
      headers: { ...(call.json === undefined ? {} : { 'content-type': 'application/json' }), ...call.headers },
      body: call.json === undefined ? undefined : JSON.stringify(call.json),
      signal: timeout.signal,
    });
    const text = await response.text();
    let body: any = {};
    try {
      body = text ? JSON.parse(text) : {};
    } catch {
      body = {};
    }
    return { status: response.status, headers: response.headers, body };
  } catch (error) {
    // fetch() hides the reason ("fetch failed"); its cause has the code the retry rules read.
    const cause = (error as { cause?: { code?: string; message?: string } }).cause;
    if (!cause?.code) throw error;
    throw Object.assign(new Error(`network error: ${cause.message || cause.code}`), { code: cause.code });
  } finally {
    clearTimeout(timer);
    call.signal?.removeEventListener('abort', stop);
  }
}
