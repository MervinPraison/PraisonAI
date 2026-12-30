/** A local HTTP server that stands in for the API of a chat platform and records every call. */
import * as http from 'http';

export interface ApiRequest {
  method: string;
  path: string;
  headers: http.IncomingHttpHeaders;
  body: any;
}

export interface PlatformApi {
  url: string;
  calls: ApiRequest[];
  /** Calls whose path contains `part`. */
  to(part: string): ApiRequest[];
  /** Resolves with the first `count` calls to `part` once they arrived. */
  waitFor(part: string, count?: number, timeoutMs?: number): Promise<ApiRequest[]>;
  close(): Promise<void>;
}

export interface ApiReply {
  status?: number;
  headers?: Record<string, string>;
  json?: unknown;
}

/** `answer` returns the JSON body, or `{ status, headers, json }` wrapped by {@link reply}. */
export async function startPlatformApi(answer: (request: ApiRequest) => unknown): Promise<PlatformApi> {
  const calls: ApiRequest[] = [];
  const watchers = new Set<() => void>();
  const server = http.createServer(async (req, res) => {
    let raw = '';
    for await (const part of req) raw += part;
    const request = { method: req.method!, path: req.url!, headers: req.headers, body: raw ? JSON.parse(raw) : undefined };
    calls.push(request);
    watchers.forEach((check) => check());
    const result: any = await answer(request);
    if (res.destroyed) return;
    const wrapped: ApiReply = result instanceof Reply ? result.value : { json: result };
    res.writeHead(wrapped.status ?? 200, { 'content-type': 'application/json', ...wrapped.headers });
    res.end(JSON.stringify(wrapped.json ?? {}));
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const to = (part: string) => calls.filter((call) => call.path.includes(part));
  return {
    url: `http://127.0.0.1:${(server.address() as any).port}`,
    calls,
    to,
    waitFor: (part, count = 1, timeoutMs = 20_000) => new Promise((resolve, reject) => {
      const check = () => {
        if (to(part).length < count) return;
        clearTimeout(timer);
        watchers.delete(check);
        resolve(to(part).slice(0, count));
      };
      const timer = setTimeout(() => {
        watchers.delete(check);
        reject(new Error(`expected ${count} calls to ${part}, got ${to(part).length}: ${calls.map((c) => c.path).join(' ')}`));
      }, timeoutMs);
      watchers.add(check);
      check();
    }),
    close: () => new Promise((resolve) => {
      server.close(() => resolve());
      server.closeAllConnections();
    }),
  };
}

class Reply {
  constructor(readonly value: ApiReply) {}
}

export const reply = (value: ApiReply) => new Reply(value);
