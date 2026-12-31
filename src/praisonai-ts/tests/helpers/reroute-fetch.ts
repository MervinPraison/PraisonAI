/**
 * Lets code that calls a fixed service address run against a real local server:
 * a `fetch` to one of `hosts` goes to the server, with the original host in the
 * `x-original-host` header. A call to any other host outside 127.0.0.1 fails.
 */
import http from 'node:http';
import type { AddressInfo } from 'node:net';

export interface ServiceRequest {
  method: string;
  host: string;
  path: string;
  query: URLSearchParams;
  headers: http.IncomingHttpHeaders;
  body: string;
}
export interface ServiceAnswer { status?: number; headers?: Record<string, string>; body?: unknown }
type Handler = (request: ServiceRequest) => ServiceAnswer | Promise<ServiceAnswer>;

export async function startService(handler: Handler, hosts: string[] = []) {
  const requests: ServiceRequest[] = [];
  const server = http.createServer(async (req, res) => {
    let body = '';
    for await (const chunk of req) body += chunk;
    const url = new URL(req.url!, 'http://local');
    const request: ServiceRequest = {
      method: req.method!, host: String(req.headers['x-original-host'] ?? req.headers.host),
      path: url.pathname, query: url.searchParams, headers: req.headers, body,
    };
    requests.push(request);
    const answer = await handler(request);
    const text = typeof answer.body === 'string' ? answer.body : JSON.stringify(answer.body ?? {});
    res.writeHead(answer.status ?? 200, { 'content-type': typeof answer.body === 'string' ? 'text/html' : 'application/json', ...answer.headers });
    res.end(text);
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  const original = globalThis.fetch;
  globalThis.fetch = ((input: any, init?: any) => {
    const wanted = new URL(typeof input === 'string' || input instanceof URL ? String(input) : input.url);
    if (wanted.hostname === '127.0.0.1') return original(input, init);
    if (!hosts.includes(wanted.hostname)) throw new Error(`The test called ${wanted.hostname}`);
    const headers = new Headers(init?.headers ?? input.headers);
    headers.set('x-original-host', wanted.hostname);
    return original(url + wanted.pathname + wanted.search, { ...init, headers });
  }) as typeof fetch;
  return {
    url,
    requests,
    async close() {
      globalThis.fetch = original;
      server.closeAllConnections();
      await new Promise((resolve) => server.close(resolve));
    },
  };
}
