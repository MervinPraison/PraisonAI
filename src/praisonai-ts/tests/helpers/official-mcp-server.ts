/** MCP servers made with the official SDK, over real HTTP: streamable HTTP at /mcp and the older SSE at /sse. */
import { randomUUID } from 'node:crypto';
import { createServer, type IncomingMessage } from 'node:http';
import type { AddressInfo } from 'node:net';
import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js';
import { SSEServerTransport } from '@modelcontextprotocol/sdk/server/sse.js';
import { StreamableHTTPServerTransport } from '@modelcontextprotocol/sdk/server/streamableHttp.js';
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
  await new Promise<void>(resolve => http.listen(0, '127.0.0.1', resolve));
  return {
    base: `http://127.0.0.1:${(http.address() as AddressInfo).port}`,
    requests,
    sessions,
    close: () => new Promise<void>(resolve => { http.close(() => resolve()); http.closeAllConnections(); }),
  };
}
