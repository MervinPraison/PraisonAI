/**
 * MCP servers made with the official SDK, over real HTTP: streamable HTTP at /mcp and the older SSE at /sse.
 * The same server answers over a WebSocket at every address.
 */
import { randomUUID } from 'node:crypto';
import { createServer, type IncomingMessage } from 'node:http';
import type { AddressInfo } from 'node:net';
import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js';
import { SSEServerTransport } from '@modelcontextprotocol/sdk/server/sse.js';
import { StreamableHTTPServerTransport } from '@modelcontextprotocol/sdk/server/streamableHttp.js';
import type { Transport } from '@modelcontextprotocol/sdk/shared/transport.js';
import WebSocket, { WebSocketServer } from 'ws';
import { z } from 'zod';

export interface OfficialServerOptions {
  /** Answers 401 without this bearer token. */
  token?: string;
  /** Extra tools, resources or prompts. */
  setup?: (server: McpServer) => void;
  /** Path of the streamable HTTP endpoint. */
  path?: string;
  /** Status for a session the server does not know. Default: a new session is started. */
  unknownSession?: number;
  /** Subprotocol of the WebSocket: 'required' as in the Python SDK's server, 'unknown' for a server that knows none. */
  subprotocol?: 'required' | 'unknown';
}

export async function startOfficialServer(options: OfficialServerOptions = {}) {
  const requests: IncomingMessage[] = [];
  const sessions = new Map<string, StreamableHTTPServerTransport>();
  const sse = new Map<string, SSEServerTransport>();
  const build = () => {
    const server = new McpServer({ name: 'official', version: '1.0.0' });
    server.registerTool('add', {
      // `any`: the SDK's types for zod 3 and 4 together are too deep for the compiler.
      description: 'Add two numbers', inputSchema: { a: z.number().describe('First'), b: z.number() } as any,
    }, async ({ a, b }: any) => ({ content: [{ type: 'text' as const, text: String(a + b) }] }));
    server.registerTool('lines', {}, async () => ({ content: [{ type: 'text', text: 'one' }, { type: 'text', text: 'two' }] }));
    server.registerTool('fail', {}, async () => ({ content: [{ type: 'text', text: 'the disk is full' }], isError: true }));
    options.setup?.(server);
    return server;
  };
  const http = createServer(async (req, res) => {
    requests.push(req);
    if (options.token && req.headers.authorization !== `Bearer ${options.token}`) {
      res.writeHead(401).end();
      return;
    }
    const url = new URL(req.url!, 'http://localhost');
    if (url.pathname === '/sse' && req.method === 'GET') {
      const transport = new SSEServerTransport('/messages', res);
      sse.set(transport.sessionId, transport);
      await build().connect(transport);
    } else if (url.pathname === '/messages') {
      await sse.get(url.searchParams.get('sessionId')!)!.handlePostMessage(req, res);
    } else if (url.pathname === (options.path ?? '/mcp')) {
      const id = req.headers['mcp-session-id'];
      let transport = sessions.get(String(id));
      if (id && !transport && options.unknownSession) {
        res.writeHead(options.unknownSession).end();
        return;
      }
      if (!transport) {
        transport = new StreamableHTTPServerTransport({
          sessionIdGenerator: randomUUID,
          onsessioninitialized: id => { sessions.set(id, transport!); },
          onsessionclosed: id => { sessions.delete(id); },
        });
        await build().connect(transport);
      }
      await transport.handleRequest(req, res);
    } else {
      res.writeHead(404).end();
    }
  });
  const sockets = new WebSocketServer({ noServer: true, ...(options.subprotocol === 'unknown' ? { handleProtocols: () => false } : {}) });
  http.on('upgrade', (req, socket, head) => {
    requests.push(req);
    const wrong = options.token && req.headers.authorization !== `Bearer ${options.token}` ? '401 Unauthorized'
      : options.subprotocol === 'required' && req.headers['sec-websocket-protocol'] !== 'mcp' ? '400 Bad Request' : undefined;
    if (wrong) return void socket.end(`HTTP/1.1 ${wrong}\r\nConnection: close\r\n\r\n`);
    sockets.handleUpgrade(req, socket, head, connection => void build().connect(socketTransport(connection)));
  });
  await new Promise<void>(resolve => http.listen(0, '127.0.0.1', resolve));
  return {
    base: `http://127.0.0.1:${(http.address() as AddressInfo).port}`,
    requests,
    sessions,
    /** Open WebSocket connections. */
    sockets: sockets.clients,
    close: () => new Promise<void>(resolve => { sockets.clients.forEach(socket => socket.terminate()); http.close(() => resolve()); http.closeAllConnections(); }),
  };
}

/** The SDK has no WebSocket transport for servers. */
function socketTransport(socket: WebSocket): Transport {
  const transport: Transport = {
    start: async () => {
      socket.on('message', data => transport.onmessage?.(JSON.parse(String(data))));
      socket.on('close', () => transport.onclose?.());
    },
    send: async message => socket.send(JSON.stringify(message)),
    close: async () => socket.close(),
  };
  return transport;
}
