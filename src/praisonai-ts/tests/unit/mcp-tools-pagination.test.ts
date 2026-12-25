import { afterEach, beforeEach, describe, expect, it, jest } from '@jest/globals';
import { EventEmitter } from 'node:events';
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

class MockWebSocket extends EventEmitter {
  static sockets: MockWebSocket[] = [];
  static onRequest: (socket: MockWebSocket, request: Request & { id: string }) => void;
  close = jest.fn();

  constructor() {
    super();
    MockWebSocket.sockets.push(this);
    queueMicrotask(() => this.emit('open'));
  }

  terminate() {}

  send(data: string, sent: () => void) {
    sent();
    const message = JSON.parse(data);
    if (message.id !== undefined) MockWebSocket.onRequest(this, message);
  }
}

jest.mock('ws', () => ({ __esModule: true, default: MockWebSocket }));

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

  it.each([
    ['MCP', () => new MCP('http://localhost/sse')],
    ['MCPSse', () => new MCPSse('http://localhost/sse')],
    ['MCPHttpStreaming', () => new MCPHttpStreaming('http://localhost/mcp')],
  ])('%s connects once when initialize() is called concurrently', async (_label, create) => {
    const client = create();
    await Promise.all([client.initialize(), client.initialize(), client.initialize()]);
    expect(Client.prototype.connect).toHaveBeenCalledTimes(1);
    expect([...client].map(tool => tool.name)).toEqual(['a', 'b', 'c']);
  });

  it.each([
    ['MCP', () => new MCP('http://localhost/sse')],
    ['MCPSse', () => new MCPSse('http://localhost/sse')],
    ['MCPHttpStreaming', () => new MCPHttpStreaming('http://localhost/mcp')],
  ])('%s closes even while its first import is pending', async (_label, create) => {
    const client = create();
    const close = jest.spyOn(Client.prototype, 'close').mockResolvedValue(undefined);
    await Promise.all([expect(client.initialize()).rejects.toThrow('closed'), client.close()]);
    expect(close).toHaveBeenCalledTimes(1);
    expect(client.isConnected).toBe(false);
    expect([...client]).toEqual([]);
    await client.initialize();
    expect(Client.prototype.connect).toHaveBeenCalledTimes(1);
  });

  it.each([
    ['MCP', () => new MCP('http://localhost/sse')],
    ['MCPSse', () => new MCPSse('http://localhost/sse')],
    ['MCPHttpStreaming', () => new MCPHttpStreaming('http://localhost/mcp')],
  ])('%s handles rejected and overlapping connection attempts in order', async (_label, create) => {
    const client = create();
    const close = jest.spyOn(Client.prototype, 'close').mockResolvedValue(undefined);
    jest.mocked(Client.prototype.connect).mockRejectedValueOnce(new Error('unavailable'));
    await expect(client.initialize()).rejects.toThrow('unavailable');
    expect(client.isConnected).toBe(false);
    expect(close).toHaveBeenCalledTimes(1);

    await Promise.all([expect(client.initialize()).rejects.toThrow('closed'), client.close(), client.initialize()]);
    expect(client.isConnected).toBe(true);
    expect([...client].map(tool => tool.name)).toEqual(['a', 'b', 'c']);
    expect(Client.prototype.connect).toHaveBeenCalledTimes(2);
    await Promise.all([client.close(), client.close()]);
    expect(close).toHaveBeenCalledTimes(3);
  });

  it('can close a stalled handshake and reconnect', async () => {
    const client = new MCP('http://localhost/sse');
    const close = jest.spyOn(Client.prototype, 'close').mockResolvedValue(undefined);
    let started!: () => void;
    const connecting = new Promise<void>(resolve => { started = resolve; });
    jest.mocked(Client.prototype.connect).mockImplementationOnce(() => {
      started();
      return new Promise<void>(() => {});
    });
    const opening = client.initialize();
    await connecting;
    const rejected = expect(opening).rejects.toThrow('closed');
    await client.close();
    await rejected;
    expect(close).toHaveBeenCalledTimes(1);
    expect(client.isConnected).toBe(false);
    await client.initialize();
    expect(client.isConnected).toBe(true);
    await client.close();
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
    const connectSdk = jest.fn(async () => {
      const send = async (method: string, params?: Request['params']) => {
        if (method === 'tools/call') return { content: [{ type: 'text', text: 'ok' }] };
        if (failDiscovery && params?.cursor) throw failure;
        return readPage({ method, params });
      };
      Object.assign(client, { transport: { type: 'websocket', close, send, client: { transport: {}, getServerVersion() {}, getServerCapabilities() {} } } });
    });
    Object.assign(client, { connectSdk });

    const initial = await Promise.allSettled([client.listTools(), client.callTool('a')]);
    expect(connectSdk).toHaveBeenCalledTimes(1);
    expect(initial).toEqual([
      { status: 'rejected', reason: failure },
      { status: 'rejected', reason: failure },
    ]);
    expect(client.isConnected()).toBe(false);
    expect(close).toHaveBeenCalledTimes(1);

    failDiscovery = false;
    const [tools, result] = await Promise.all([client.listTools(), client.callTool('a')]);
    expect(connectSdk).toHaveBeenCalledTimes(2);
    expect(tools.map(tool => tool.name)).toEqual(['a', 'b', 'c']);
    expect(result.content).toEqual([{ type: 'text', text: 'ok' }]);
    await client.disconnect();
  });

  it.each(['abort', 'late response'])('reconnects during HTTP discovery after %s', async (mode) => {
    jest.restoreAllMocks(); // the SDK's own client runs here
    const client = new MCPClient({ serverUrl: 'http://localhost:1234' });
    let markPageStarted!: () => void;
    let finishPage!: () => void;
    let markReconnectStarted!: () => void;
    let finishReconnect!: () => void;
    let firstSignal: AbortSignal | null | undefined;
    let initializations = 0;
    const pageStarted = new Promise<void>(resolve => { markPageStarted = resolve; });
    const pendingPage = new Promise<void>(resolve => { finishPage = resolve; });
    const reconnectStarted = new Promise<void>(resolve => { markReconnectStarted = resolve; });
    const pendingReconnect = new Promise<void>(resolve => { finishReconnect = resolve; });
    jest.spyOn(globalThis, 'fetch').mockImplementation(async (_url, options) => {
      if (options?.method === 'GET') return new Response(null, { status: 405 });
      const message = JSON.parse(String(options?.body)) as Request & { id?: number };
      if (message.id === undefined) return new Response(null, { status: 202 });
      const answer = (result: object) => Response.json({ jsonrpc: '2.0', id: message.id, result });
      if (message.method === 'initialize') {
        const attempt = ++initializations;
        if (attempt > 1) {
          markReconnectStarted();
          await pendingReconnect;
        }
        return answer({
          protocolVersion: '2025-06-18', capabilities: { tools: {} }, serverInfo: { name: String(attempt), version: '1' },
        });
      }
      if (message.params?.cursor) {
        firstSignal = options?.signal;
        markPageStarted();
        if (mode === 'abort') {
          return new Promise((_resolve, reject) => {
            firstSignal?.addEventListener('abort', () => reject(firstSignal?.reason), { once: true });
          });
        }
        await pendingPage;
        return answer({ tools: [] });
      }
      return answer(initializations === 1 ? readPage(message) : { tools: pages.p3.tools });
    });

    const old = client.listTools().catch(error => error);
    await pageStarted;
    try {
      await client.disconnect();
      expect(firstSignal?.aborted).toBe(true);
      if (mode === 'abort') {
        expect(await old).toEqual(expect.objectContaining({ message: expect.stringMatching(/disconnected/) }));
      }
      const replacement = client.listTools();
      await reconnectStarted;
      finishPage();
      expect(await old).toEqual(expect.objectContaining({ message: expect.stringMatching(/disconnected/) }));
      const concurrent = client.listTools();
      finishReconnect();
      const [tools, concurrentTools] = await Promise.all([replacement, concurrent]);
      expect(tools.map(tool => tool.name)).toEqual(['c']);
      expect(concurrentTools).toEqual(tools);
      expect(initializations).toBe(2);
      expect(client.isConnected()).toBe(true);
      expect(client.getSession()).toMatchObject({ serverInfo: { name: '2' }, tools });
    } finally {
      finishPage();
      finishReconnect();
      await client.disconnect();
    }
  }, 2500);

  it('rejects pending WebSocket discovery and leaves the replacement open', async () => {
    jest.restoreAllMocks(); // the SDK's own client runs here
    MockWebSocket.sockets = [];
    let markPageStarted!: () => void;
    const pageStarted = new Promise<void>(resolve => { markPageStarted = resolve; });
    MockWebSocket.onRequest = (socket, message) => {
      const first = socket === MockWebSocket.sockets[0];
      if (first && message.params?.cursor) {
        markPageStarted();
        return;
      }
      const result = message.method === 'initialize'
        ? { protocolVersion: '2025-06-18', capabilities: { tools: {} }, serverInfo: { name: 'test', version: '1' } }
        : first ? readPage(message) : { tools: pages.p3.tools };
      socket.emit('message', JSON.stringify({ jsonrpc: '2.0', id: message.id, result }));
    };

    const client = new MCPClient({ transport: 'websocket', serverUrl: 'ws://localhost' });
    const old = client.listTools().catch(error => error);
    await pageStarted;
    await client.disconnect();
    expect(MockWebSocket.sockets[0].close).toHaveBeenCalledTimes(1);
    expect(await old).toEqual(expect.objectContaining({ message: expect.stringMatching(/disconnected/) }));

    const tools = await client.listTools();
    MockWebSocket.sockets[0].emit('close');
    expect(tools.map(tool => tool.name)).toEqual(['c']);
    expect(MockWebSocket.sockets[1].close).not.toHaveBeenCalled();
    expect(client.isConnected()).toBe(true);
    await client.disconnect();
  }, 2500);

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
