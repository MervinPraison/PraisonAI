import { afterEach, beforeEach, describe, expect, it, jest } from '@jest/globals';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { ListToolsResult, Request } from '@modelcontextprotocol/sdk/types.js';
import { createMCP } from '../../src/ai/mcp';
import { MCPClient } from '../../src/mcp';
import { MCP } from '../../src/tools/mcp';
import { MCPHttpStreaming } from '../../src/tools/mcpHttpStreaming';
import { MCP as MCPSse } from '../../src/tools/mcpSse';

const inputSchema = { type: 'object' as const };
const outputSchema = {
  type: 'object' as const,
  required: ['count'],
  properties: { count: { type: 'integer' } },
};
const pages: Record<string, ListToolsResult> = {
  first: { tools: [{ name: 'a', inputSchema, outputSchema }], nextCursor: 'p2' },
  p2: { tools: [{ name: 'b', inputSchema, outputSchema }], nextCursor: 'p3' },
  p3: { tools: [{ name: 'c', inputSchema }] },
};
const readPage = (request: Request) => pages[String(request.params?.cursor ?? 'first')];

describe('MCP tools/list pagination', () => {
  beforeEach(() => {
    jest.spyOn(Client.prototype, 'connect').mockResolvedValue(undefined);
    jest.spyOn(Client.prototype, 'request').mockImplementation(
      async (request: Request) => (request.method === 'tools/list'
        ? readPage(request)
        : { content: [], structuredContent: { count: 'wrong type' } }) as never,
    );
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('createMCP returns tools from every page', async () => {
    const client = await createMCP({ transport: { type: 'stdio', command: 'unused' } });
    const tools = await client.tools();
    expect(Object.keys(tools)).toEqual(['a', 'b', 'c']);
    await expect(tools.a.execute({})).rejects.toThrow('output schema');
    await expect(tools.b.execute({})).rejects.toThrow('output schema');
  });

  it.each([
    ['MCP', () => new MCP('http://localhost/sse')],
    ['MCPSse', () => new MCPSse('http://localhost/sse')],
    ['MCPHttpStreaming', () => new MCPHttpStreaming('http://localhost/mcp')],
  ])('%s loads tools from every page', async (_label, create) => {
    const client = create();
    await client.initialize();
    expect([...client].map(tool => tool.name)).toEqual(['a', 'b', 'c']);
  });

  it('MCPClient loads tools from every page', async () => {
    const client = new MCPClient();
    const send = jest.fn(async (method: string, params?: Request['params']) => readPage({ method, params }));
    Object.assign(client, { transport: { send } });
    await client.refreshTools();
    expect(client.getSession().tools.map(tool => tool.name)).toEqual(['a', 'b', 'c']);

    send.mockImplementation(async (_method, params) => {
      if (params?.cursor) throw new Error('page fetch failed');
      return { tools: [{ name: 'new', inputSchema }], nextCursor: 'p2' };
    });
    await expect(client.refreshTools()).rejects.toThrow('page fetch failed');
    expect(client.getSession().tools.map(tool => tool.name)).toEqual(['a', 'b', 'c']);
  });

  it('shares initial discovery and retries after closing a failed connection', async () => {
    const client = new MCPClient({ transport: 'websocket' });
    const close = jest.fn();
    const failure = new Error('page fetch failed');
    let failDiscovery = true;
    const connectWebSocket = jest.fn(async () => {
      const send = async (method: string, params?: Request['params']) => {
        if (method === 'initialize') return { serverInfo: { name: 'test' } };
        if (method === 'tools/call') return { content: [{ type: 'text', text: 'ok' }] };
        if (failDiscovery && params?.cursor) throw failure;
        return readPage({ method, params });
      };
      Object.assign(client, { transport: { type: 'websocket', ws: { close }, send } });
    });
    Object.assign(client, { connectWebSocket });

    const initial = await Promise.allSettled([client.listTools(), client.callTool('a')]);
    expect(connectWebSocket).toHaveBeenCalledTimes(1);
    expect(initial).toEqual([
      { status: 'rejected', reason: failure },
      { status: 'rejected', reason: failure },
    ]);
    expect(client.isConnected()).toBe(false);
    expect(close).toHaveBeenCalledTimes(1);

    failDiscovery = false;
    const [tools, result] = await Promise.all([client.listTools(), client.callTool('a')]);
    expect(connectWebSocket).toHaveBeenCalledTimes(2);
    expect(tools.map(tool => tool.name)).toEqual(['a', 'b', 'c']);
    expect(result.content).toEqual([{ type: 'text', text: 'ok' }]);
    await client.disconnect();
  });

  it('stays disconnected when an in-flight discovery page completes', async () => {
    const client = new MCPClient({ serverUrl: 'http://localhost:1234' });
    let markPageStarted!: () => void;
    let finishPage!: () => void;
    const pageStarted = new Promise<void>(resolve => { markPageStarted = resolve; });
    const pendingPage = new Promise<void>(resolve => { finishPage = resolve; });
    jest.spyOn(globalThis, 'fetch').mockImplementation(async (_url, options) => {
      const message = JSON.parse(String(options?.body)) as Request;
      if (message.method === 'initialize') {
        return Response.json({ result: { serverInfo: { name: 'test' } } });
      }
      if (message.params?.cursor) {
        markPageStarted();
        await pendingPage;
        return Response.json({ result: { tools: [] } });
      }
      return Response.json({ result: readPage(message) });
    });

    const rejected = expect(client.listTools()).rejects.toThrow('disconnected during initialization');
    await pageStarted;
    await client.disconnect();
    finishPage();
    await rejected;
    expect(client.isConnected()).toBe(false);
  });

  it('stops when the server repeats a cursor', async () => {
    const request = jest.spyOn(Client.prototype, 'request')
      .mockResolvedValue({ tools: [], nextCursor: 'same' });
    const client = new MCPSse('http://localhost/sse');
    await client.initialize();
    expect(request).toHaveBeenCalledTimes(2);
  });

  it('bounds discovery even when each cursor is different', async () => {
    let count = 0;
    const request = jest.spyOn(Client.prototype, 'request').mockImplementation(async () => {
      count++;
      return (count <= 1_000 ? { tools: [], nextCursor: String(count) } : { tools: [] }) as never;
    });
    const client = await createMCP({ transport: { type: 'stdio', command: 'unused' } });
    await expect(client.tools()).rejects.toThrow('MCP tool discovery exceeded 1000 pages');
    expect(request).toHaveBeenCalledTimes(1_000);
  });
});
