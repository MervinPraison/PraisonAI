/**
 * The HTTP side of `MCPServer`, loaded when one is started.
 *
 * MCP clients get sessions and streaming from the official SDK's transports:
 * streamable HTTP, and the older SSE at `/sse`. A plain JSON-RPC POST without a
 * session is answered with one JSON document.
 */
import { webcrypto } from 'crypto';
import * as http from 'http';
import type { IncomingMessage, ServerResponse } from 'http';
import type { Server } from '@modelcontextprotocol/sdk/server/index.js';
import type { SSEServerTransport } from '@modelcontextprotocol/sdk/server/sse.js';
import type { StreamableHTTPServerTransport } from '@modelcontextprotocol/sdk/server/streamableHttp.js';
import { isLocalName, requireBindToken, tokenMatches } from '../utils/bind-guard';
import { timerDelay } from '../utils/timers';
import { randomUUID } from '../utils/uuid';
import { requestUrl } from '../utils/web-server';
import type { MCPSecurity } from './security';

export interface HttpHostOptions {
  port: number;
  host: string;
  name: string;
  authToken?: string;
  security?: MCPSecurity;
  allowedOrigins?: string[];
  maxBodyBytes: number;
  maxSessions: number;
  /** Seconds. */
  sessionTtl: number;
  /** The protocol for one session, not connected yet. */
  createSession: (onClose: () => void) => Promise<Server>;
  /** Answers one message that belongs to no session. */
  answer: (request: any, signal: AbortSignal) => Promise<object>;
}

export interface HttpHost {
  server: http.Server;
  close(): Promise<void>;
}

interface Session {
  transport: StreamableHTTPServerTransport | SSEServerTransport;
  /** Requests and streams that are open now. */
  open: number;
  expiry?: ReturnType<typeof setTimeout>;
}

const rpcError = (code: number, message: string) => ({ jsonrpc: '2.0', id: null, error: { code, message } });

function sendJson(res: ServerResponse, status: number, body: object, headers: Record<string, string> = {}): void {
  res.writeHead(status, { 'Content-Type': 'application/json', ...headers });
  res.end(JSON.stringify(body));
}

function hostnameOf(url: string): string {
  try {
    return new URL(url).hostname;
  } catch {
    return '';
  }
}

export async function startHttpHost(options: HttpHostOptions): Promise<HttpHost> {
  const { host, authToken, security, allowedOrigins, maxBodyBytes } = options;
  requireBindToken(host, authToken ?? (security?.requiresAuthentication ? 'security' : undefined), {
    server: 'MCPServer HTTP', hint: 'Set authToken (or PRAISONAI_MCP_AUTH_TOKEN)',
  });
  const sessions = new Map<string, Session>();

  /** Counts an open request or stream. A session expires only when it has none for `sessionTtl`. */
  const hold = (id: string, session: Session, res: ServerResponse) => {
    clearTimeout(session.expiry);
    session.open++;
    res.once('close', () => {
      if (--session.open > 0 || sessions.get(id) !== session) return;
      session.expiry = setTimeout(() => void session.transport.close(), timerDelay(options.sessionTtl * 1000));
      session.expiry.unref?.();
    });
  };
  const forget = (id: string) => {
    clearTimeout(sessions.get(id)?.expiry);
    sessions.delete(id);
  };
  const full = (res: ServerResponse) => {
    if (sessions.size < options.maxSessions) return false;
    sendJson(res, 503, rpcError(-32000, 'Too many active sessions'));
    return true;
  };

  /** Python `origin_guard.py`; a server that wants a token is protected by it. */
  const isRefused = (req: IncomingMessage): boolean => {
    const { origin } = req.headers;
    if (allowedOrigins && origin !== undefined && allowedOrigins.includes(origin)) return false;
    if (authToken || security?.requiresAuthentication) return Boolean(allowedOrigins && origin !== undefined);
    const hostname = hostnameOf(`http://${req.headers.host ?? ''}`);
    if (!isLocalName(hostname) && !allowedOrigins?.some(allowed => hostnameOf(allowed) === hostname)) return true;
    return origin !== undefined && !isLocalName(hostnameOf(origin));
  };

  const hasToken = (req: IncomingMessage): boolean => {
    if (!authToken) return true;
    const { authorization } = req.headers;
    return (authorization?.startsWith('Bearer ') && tokenMatches(authorization.slice(7), authToken))
      || tokenMatches(req.headers['x-auth-token'], authToken);
  };

  /** The body, or undefined after a 413. */
  const readBody = (req: IncomingMessage, res: ServerResponse) => new Promise<Buffer | undefined>((resolve, reject) => {
    const chunks: Buffer[] = [];
    let size = 0;
    const refuse = () => {
      chunks.length = 0;
      // The rest of the body is not read, so the connection cannot be reused.
      sendJson(res, 413, { error: `Request body exceeds ${maxBodyBytes} bytes` }, { Connection: 'close' });
      resolve(undefined);
    };
    if (Number(req.headers['content-length']) > maxBodyBytes) return refuse();
    req.on('data', (chunk: Buffer) => {
      if (res.writableEnded) return;
      size += chunk.length;
      if (size > maxBodyBytes) refuse();
      else chunks.push(chunk);
    });
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });

  async function startSession(req: IncomingMessage, res: ServerResponse, body: unknown): Promise<void> {
    if (full(res)) return;
    // The SDK's transport uses the global `crypto`, which Node 18 does not have.
    globalThis.crypto ??= webcrypto as Crypto;
    const { StreamableHTTPServerTransport: Transport } = await import('@modelcontextprotocol/sdk/server/streamableHttp.js');
    const transport = new Transport({
      sessionIdGenerator: () => randomUUID(),
      onsessioninitialized: (id) => {
        const session: Session = { transport, open: 0 };
        sessions.set(id, session);
        hold(id, session, res);
      },
    });
    const protocol = await options.createSession(() => { if (transport.sessionId) forget(transport.sessionId); });
    await protocol.connect(transport as Parameters<Server['connect']>[0]);
    await transport.handleRequest(req, res, body);
    if (!transport.sessionId) await protocol.close(); // the SDK refused the request
  }

  async function startSse(req: IncomingMessage, res: ServerResponse): Promise<void> {
    if (full(res)) return;
    const { SSEServerTransport: Transport } = await import('@modelcontextprotocol/sdk/server/sse.js');
    const transport = new Transport(requestUrl(req.url).pathname.replace(/sse$/, 'messages'), res);
    const session: Session = { transport, open: 0 };
    sessions.set(transport.sessionId, session);
    hold(transport.sessionId, session, res);
    const protocol = await options.createSession(() => forget(transport.sessionId));
    await protocol.connect(transport);
  }

  /** One JSON document for plain clients; nothing for notifications. */
  async function answerPlain(res: ServerResponse, body: unknown): Promise<void> {
    const messages = Array.isArray(body) ? body : [body];
    if (messages.length === 0 || messages.some(message => !message || typeof message !== 'object')) {
      return sendJson(res, 400, { error: 'Invalid request' });
    }
    const gone = new AbortController();
    res.once('close', () => { if (!res.writableEnded) gone.abort(new Error('The client disconnected')); });
    const answers = await Promise.all(messages.map(async (message) => {
      if (message.method === undefined && ('result' in message || 'error' in message)) return undefined;
      const answer = await options.answer(message, gone.signal);
      return message.id === undefined ? undefined : answer;
    }));
    const expected = answers.filter(Boolean) as object[];
    if (expected.length === 0) res.writeHead(202).end();
    else sendJson(res, 200, Array.isArray(body) ? expected : expected[0]);
  }

  async function handle(req: IncomingMessage, res: ServerResponse): Promise<void> {
    const url = requestUrl(req.url);
    if (isRefused(req)) return sendJson(res, 403, { error: 'cross-site request refused' });
    if (allowedOrigins && req.headers.origin !== undefined) {
      res.setHeader('Access-Control-Allow-Origin', req.headers.origin);
      res.setHeader('Access-Control-Expose-Headers', 'Mcp-Session-Id');
      res.setHeader('Vary', 'Origin');
      if (req.method === 'OPTIONS') {
        res.writeHead(204, {
          'Access-Control-Allow-Methods': 'GET, POST, DELETE',
          'Access-Control-Allow-Headers':
            req.headers['access-control-request-headers'] ?? 'Authorization, Content-Type, Mcp-Session-Id, Mcp-Protocol-Version',
        }).end();
        return;
      }
    }
    if (req.method === 'GET' && url.pathname === '/health') return sendJson(res, 200, { status: 'ok', server: options.name });

    if (!hasToken(req)) return sendJson(res, 401, { error: 'Unauthorized' }, { 'WWW-Authenticate': 'Bearer' });
    if (security) {
      const verdict = await security.validate({
        path: url.pathname, method: req.method, headers: req.headers, ip: req.socket.remoteAddress,
      });
      if (!verdict.allowed) return sendJson(res, verdict.code ?? 403, { error: verdict.reason ?? 'Forbidden' });
    }

    const id = req.headers['mcp-session-id'] as string | undefined;
    const known = id === undefined ? undefined : sessions.get(id);
    if (req.method === 'POST') {
      const raw = await readBody(req, res);
      if (!raw) return;
      let body: any;
      try {
        body = JSON.parse(raw.toString('utf8'));
      } catch {
        return sendJson(res, 400, { error: 'Invalid request' });
      }
      const sse = sessions.get(url.searchParams.get('sessionId') ?? '');
      if (sse && 'handlePostMessage' in sse.transport) return sse.transport.handlePostMessage(req, res, body);
      if (id === undefined) {
        // `Accept` is how a client says that it can read a stream.
        if (body?.method === 'initialize' && req.headers.accept?.includes('text/event-stream')) return startSession(req, res, body);
        if (url.searchParams.has('sessionId')) return sendJson(res, 404, rpcError(-32001, 'Session not found'));
        return answerPlain(res, body);
      }
      if (known && 'handleRequest' in known.transport) {
        hold(id, known, res);
        return known.transport.handleRequest(req, res, body);
      }
      return sendJson(res, 404, rpcError(-32001, 'Session not found'));
    }
    if (req.method === 'GET' && url.pathname.endsWith('/sse') && id === undefined) return startSse(req, res);
    if ((req.method === 'GET' || req.method === 'DELETE') && id !== undefined) {
      if (!known || !('handleRequest' in known.transport)) return sendJson(res, 404, rpcError(-32001, 'Session not found'));
      hold(id, known, res);
      return known.transport.handleRequest(req, res);
    }
    if (req.method === 'GET' && url.pathname === '/mcp') {
      return sendJson(res, 405, rpcError(-32000, 'Method not allowed: a stream needs a session'), { Allow: 'POST' });
    }
    res.writeHead(404).end();
  }

  const server = http.createServer((req, res) => {
    handle(req, res).catch((error) => {
      if (!res.headersSent) sendJson(res, 500, rpcError(-32603, 'Internal error'));
      else res.end();
      console.error(`[MCPServer] ${(error as Error)?.message ?? error}`);
    });
  });
  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(options.port, host, () => {
      server.off('error', reject);
      resolve();
    });
  });

  return {
    server,
    async close() {
      const closed = new Promise<void>(resolve => { server.close(() => resolve()); });
      await Promise.all([...sessions.values()].map(({ transport }) => transport.close()));
      // Keep-alive connections would hold the server open. Node 18.0 and 18.1 do not have it.
      server.closeAllConnections?.();
      await closed;
    },
  };
}
