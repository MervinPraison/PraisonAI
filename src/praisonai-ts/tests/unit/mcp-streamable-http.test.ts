/**
 * The MCP class against real servers from the official MCP SDK, over real HTTP.
 */
import { afterEach, describe, expect, it } from '@jest/globals';
import { randomUUID } from 'node:crypto';
import { createServer, type IncomingMessage, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { Server as McpServer } from '@modelcontextprotocol/sdk/server/index.js';
import { SSEServerTransport } from '@modelcontextprotocol/sdk/server/sse.js';
import { StreamableHTTPServerTransport } from '@modelcontextprotocol/sdk/server/streamableHttp.js';
import { CallToolRequestSchema, ListToolsRequestSchema } from '@modelcontextprotocol/sdk/types.js';
import { MCP } from '../../src/tools/mcp';
import { HTTPStreamingTransport, MCPHttpStreaming } from '../../src/tools/mcpHttpStreaming';

function mcpServer(): McpServer {
  const server = new McpServer({ name: 'test', version: '1.0.0' }, { capabilities: { tools: {} } });
  server.setRequestHandler(ListToolsRequestSchema, async () => ({
    tools: [{
      name: 'add',
      description: 'Add two numbers',
      inputSchema: { type: 'object' as const, properties: { a: { type: 'number' }, b: { type: 'number' } } },
    }],
  }));
  server.setRequestHandler(CallToolRequestSchema, async ({ params }) => ({
    content: [{ type: 'text' as const, text: String(Number(params.arguments?.a) + Number(params.arguments?.b)) }],
  }));
  return server;
}

const cleanups: Array<() => Promise<unknown> | unknown> = [];
afterEach(async () => {
  for (const cleanup of cleanups.splice(0).reverse()) await cleanup();
});

interface Started { base: string; requests: IncomingMessage[]; openSessions: () => number }

async function start(options: { stateless?: boolean; json?: boolean; token?: string } = {}): Promise<Started> {
  const requests: IncomingMessage[] = [];
  const sessions = new Map<string, StreamableHTTPServerTransport>();
  const sse = new Map<string, SSEServerTransport>();
  const http: Server = createServer(async (req, res) => {
    requests.push(req);
    if (options.token && req.headers.authorization !== `Bearer ${options.token}`) {
      res.writeHead(401).end();
      return;
    }
    const url = new URL(req.url!, 'http://localhost');
    if (url.pathname === '/sse') {
      const transport = new SSEServerTransport('/messages', res);
      sse.set(transport.sessionId, transport);
      await mcpServer().connect(transport);
      return;
    }
    if (url.pathname === '/messages') {
      await sse.get(url.searchParams.get('sessionId')!)!.handlePostMessage(req, res);
      return;
    }
    if (options.stateless && req.method !== 'POST') {
      res.writeHead(405).end();
      return;
    }
    const id = req.headers['mcp-session-id'] as string | undefined;
    let transport = id ? sessions.get(id) : undefined;
    if (!transport) {
      transport = new StreamableHTTPServerTransport({
        sessionIdGenerator: options.stateless ? undefined : randomUUID,
        enableJsonResponse: options.json,
        onsessioninitialized: sid => { sessions.set(sid, transport!); },
        onsessionclosed: sid => { sessions.delete(sid); },
      });
      await mcpServer().connect(transport);
    }
    await transport.handleRequest(req, res);
  });
  await new Promise<void>(resolve => http.listen(0, '127.0.0.1', resolve));
  cleanups.push(() => new Promise(resolve => { http.close(resolve); http.closeAllConnections(); }));
  return {
    base: `http://127.0.0.1:${(http.address() as AddressInfo).port}`,
    requests,
    openSessions: () => sessions.size,
  };
}

function track<T extends { close(): Promise<void> }>(client: T): T {
  cleanups.push(() => client.close());
  return client;
}

describe('MCP over streamable HTTP', () => {
  it.each([
    ['a stateful server', {}],
    ['a stateless server', { stateless: true }],
    ['a server that answers with plain JSON', { json: true }],
  ])('lists and calls a tool on %s', async (_label, options) => {
    const { base } = await start(options);
    const mcp = track(new MCP(`${base}/mcp`));
    expect(mcp.transportType).toBe('http-streaming');
    await mcp.initialize();
    expect(mcp.toOpenAITools()).toEqual([expect.objectContaining({
      function: expect.objectContaining({ name: 'add', description: 'Add two numbers' }),
    })]);
    expect(await [...mcp][0].run({ a: 2, b: 3 })).toBe('5');
  }, 5000);

  it('MCPHttpStreaming lists and calls a tool', async () => {
    const { base } = await start();
    const mcp = track(new MCPHttpStreaming(`${base}/mcp`));
    await mcp.initialize();
    expect(await [...mcp][0].run({ a: 20, b: 3 })).toBe('23');
  }, 5000);

  it('ends the server session on close and can connect again', async () => {
    const { base, openSessions } = await start();
    const mcp = track(new MCP(`${base}/mcp`));
    await mcp.initialize();
    expect(openSessions()).toBe(1);
    await mcp.close();
    expect(openSessions()).toBe(0);
    expect(mcp.isConnected).toBe(false);
    await mcp.initialize();
    expect(await [...mcp][0].run({ a: 1, b: 1 })).toBe('2');
  }, 5000);

  it.each([
    ['MCP over HTTP', '/mcp', (url: string, options: any) => new MCP(url, 'auto', false, options)],
    ['MCP over SSE', '/sse', (url: string, options: any) => new MCP(url, 'auto', false, options)],
    ['MCPHttpStreaming', '/mcp', (url: string, options: any) => new MCPHttpStreaming(url, false, options)],
  ])('%s sends headers and OAuth tokens on every request', async (_label, path, create) => {
    const { base, requests } = await start({ token: 'dummy' });
    const plain = track(create(`${base}${path}`, undefined));
    await expect(plain.initialize()).rejects.toThrow('Failed to initialize');
    expect(plain.isConnected).toBe(false);

    const authProvider = {
      redirectUrl: undefined,
      clientMetadata: { redirect_uris: [] },
      clientInformation: () => undefined,
      tokens: () => ({ access_token: 'dummy', token_type: 'bearer' }),
      saveTokens: () => {},
      redirectToAuthorization: () => {},
      saveCodeVerifier: () => {},
      codeVerifier: () => '',
    };
    for (const options of [{ headers: { Authorization: 'Bearer dummy', 'X-Team': 'a' } }, { authProvider }]) {
      requests.length = 0;
      const mcp = track(create(`${base}${path}`, options));
      await mcp.initialize();
      expect(await [...mcp][0].run({ a: 1, b: 2 })).toBe('3');
      expect(requests.length).toBeGreaterThan(2);
      expect(requests.every(req => req.headers.authorization === 'Bearer dummy')).toBe(true);
      if ('headers' in options) expect(requests.every(req => req.headers['x-team'] === 'a')).toBe(true);
    }
  }, 5000);

  it('reports a server that is not there', async () => {
    const mcp = track(new MCP('http://127.0.0.1:1/mcp'));
    await expect(mcp.initialize()).rejects.toThrow('Failed to initialize MCP client');
    expect(mcp.isConnected).toBe(false);
  }, 5000);

  it('still uses SSE for /sse addresses', async () => {
    const { base, requests } = await start();
    const mcp = track(new MCP(`${base}/sse`));
    await mcp.initialize();
    expect(mcp.transportType).toBe('sse');
    expect(await [...mcp][0].run({ a: 4, b: 5 })).toBe('9');
    expect(requests[0].url).toBe('/sse');
  }, 5000);

  it('HTTPStreamingTransport keeps its (url, headers) form and send/receive', async () => {
    const { base, requests } = await start({ json: true });
    const transport = track(new HTTPStreamingTransport(new URL(`${base}/mcp`), { 'X-Team': 'b' }));
    await transport.start();
    await transport.send({
      jsonrpc: '2.0', id: 1, method: 'initialize',
      params: { protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 't', version: '1' } },
    });
    expect(await transport.receive()).toMatchObject({ id: 1, result: { serverInfo: { name: 'test' } } });
    expect(requests[0].headers['x-team']).toBe('b');
    await transport.close();
    await expect(transport.send({ jsonrpc: '2.0', method: 'ping' })).rejects.toThrow('Transport is closed');
    await expect(transport.receive()).rejects.toThrow('Transport is closed');
  }, 5000);
});
