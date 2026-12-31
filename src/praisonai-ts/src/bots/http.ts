/**
 * What every platform adapter needs from HTTP: one way to call a platform's
 * API, and one small server for the platforms that call us.
 */
import type { IncomingMessage, Server, ServerResponse } from 'http';
import { requireBindToken } from '../utils/bind-guard';
import { requestUrl } from '../utils/web-server';
import { markServesOthers } from '../utils/serves-others';

/** An answer of a platform's API that says the call failed. */
export class PlatformApiError extends Error {
  constructor(
    message: string,
    /** HTTP status, or the one that means the same for APIs that always answer 200. */
    readonly status: number,
    /** Seconds the platform asks us to wait. */
    readonly retryAfter: number | null = null,
    /** The platform's own error code, such as Slack's `channel_not_found`. */
    readonly reason: string = '',
  ) {
    super(message);
    this.name = 'PlatformApiError';
  }
}

export { callJson, type ApiCall } from '../utils/call-json';

/** `waitUntil` of a serverless platform: keeps the function alive until the answer is sent. */
export interface WebhookContext {
  waitUntil?: (promise: Promise<unknown>) => void;
}

/** A webhook as a standard `Request` to `Response` function, for Next.js, Hono, Workers and others. */
export type WebhookHandler = (request: Request, context?: WebhookContext) => Promise<Response>;

/** Platforms send a few hundred kilobytes at most; WhatsApp documents 3 MB. */
const MAX_BODY_BYTES = 4 * 1024 * 1024;

/** The raw body, which signatures are made over, or null when it is too large. */
export async function readRawBody(req: IncomingMessage, maxBytes = MAX_BODY_BYTES): Promise<string | null> {
  const parts: Buffer[] = [];
  let size = 0;
  for await (const part of req) {
    size += (part as Buffer).length;
    if (size > maxBytes) return null;
    parts.push(part as Buffer);
  }
  return Buffer.concat(parts).toString('utf8');
}

/** Run a {@link WebhookHandler} for a Node request. `rawBody` is for frameworks that read the body already. */
export async function answerNodeRequest(
  handler: WebhookHandler, req: IncomingMessage, res: ServerResponse, rawBody?: string,
): Promise<void> {
  const send = (status: number, body: string, headers: Record<string, string> = {}) => {
    res.writeHead(status, headers);
    res.end(body);
  };
  try {
    const body = rawBody ?? await readRawBody(req);
    if (body === null) return send(413, 'too large', { connection: 'close' });
    const headers = new Headers();
    for (const [name, value] of Object.entries(req.headers)) {
      if (value !== undefined) headers.set(name, Array.isArray(value) ? value.join(', ') : value);
    }
    const method = req.method ?? 'GET';
    const response = await handler(new Request(requestUrl(req.url), {
      method, headers, body: method === 'GET' || method === 'HEAD' ? undefined : body,
    }));
    send(response.status, await response.text(), Object.fromEntries(response.headers.entries()));
  } catch {
    if (!res.headersSent) send(500, 'error');
  }
}

export interface WebhookServerOptions {
  host: string;
  port: number;
  path: string;
  /** What proves that a request is from the platform. Needed to listen beyond this machine. */
  secret: string;
  name: string;
}

export interface WebhookServer {
  /** The port in use, also when 0 was asked for. */
  readonly port: number;
  close(): Promise<void>;
}

/** Serve one webhook path, and `/health`, on a Node server. */
export async function startWebhookServer(handler: WebhookHandler, options: WebhookServerOptions): Promise<WebhookServer> {
  requireBindToken(options.host, options.secret, { server: options.name, hint: 'Set the webhook secret of the platform' });
  markServesOthers();
  const http = await import('http');
  const server: Server = http.createServer((req, res) => {
    const path = requestUrl(req.url).pathname;
    if (path === options.path) return void answerNodeRequest(handler, req, res);
    res.writeHead(path === '/health' ? 200 : 404, { 'content-type': 'application/json' });
    res.end(path === '/health' ? '{"status":"ok"}' : '{"error":"not found"}');
  });
  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(options.port, options.host, () => {
      server.removeListener('error', reject);
      resolve();
    });
  });
  return {
    port: (server.address() as { port: number }).port,
    close: () => new Promise<void>((resolve) => {
      server.close(() => resolve());
      server.closeAllConnections?.();
    }),
  };
}
