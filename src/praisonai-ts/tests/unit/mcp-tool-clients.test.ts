/** What MCP, MCPHttpStreaming and the SSE-only MCP have in common: their tools, and opening and closing. */
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { MCP } from '../../src/tools/mcp';
import { MCPHttpStreaming } from '../../src/tools/mcpHttpStreaming';
import { MCP as SseMCP } from '../../src/tools/mcpSse';
import { startOfficialServer } from '../helpers/official-mcp-server';

const cleanups: Array<() => unknown> = [];
afterEach(async () => { for (const cleanup of cleanups.splice(0).reverse()) await cleanup(); });

describe.each([
  ['MCP', '/mcp', (url: string, debug = false) => new MCP(url, 'auto', debug), 'MCP client', ['url', 'debug', 'tools', 'transport', 'actualTransport', 'restarts', 'prefix']],
  ['MCPHttpStreaming', '/mcp', (url: string, debug = false) => new MCPHttpStreaming(url, debug), 'MCP HTTP-Streaming client', ['url', 'debug', 'tools']],
  ['MCP of mcpSse', '/sse', (url: string, debug = false) => new SseMCP(url, debug), 'MCP client', ['url', 'debug', 'tools', 'client']],
])('%s', (_name, path, make, label, fields) => {
  it('connects once, gives its tools, closes twice and connects again', async () => {
    const server = await startOfficialServer();
    cleanups.push(server.close);
    const mcp = make(server.base + path);
    cleanups.push(() => mcp.close());
    expect([mcp.isConnected, [...mcp]]).toEqual([false, []]);
    for (let round = 0; round < 2; round++) {
      await Promise.all([mcp.initialize(), mcp.initialize()]);
      expect(mcp.isConnected).toBe(true);
      const add = [...mcp].find((tool) => tool.name === 'add')!;
      expect(mcp.toOpenAITools()).toContainEqual(add.toOpenAITool());
      expect(add.schemaProperties).toHaveProperty('a');
      expect(await add.execute({ a: 2, b: 3 })).toBe('5');
      await Promise.all([mcp.close(), mcp.close()]);
      expect([mcp.isConnected, mcp.tools]).toEqual([false, []]);
    }
  });

  it('stops connecting when it is closed', async () => {
    const silent = createServer(() => {}).listen(0, '127.0.0.1');
    cleanups.push(() => { silent.closeAllConnections(); silent.close(); });
    await new Promise((resolve) => silent.once('listening', resolve));
    const mcp = make(`http://127.0.0.1:${(silent.address() as AddressInfo).port}${path}`);
    const failed = expect(mcp.initialize()).rejects.toThrow(`Failed to initialize ${label}: MCP client closed`);
    await new Promise((resolve) => setTimeout(resolve, 200));
    await mcp.close();
    await failed;
    expect([mcp.isConnected, mcp.tools]).toEqual([false, []]);
  });

  it('says which client failed, and keeps the cause', async () => {
    const error: any = await make(`http://127.0.0.1:9${path}`).initialize().catch((reason) => reason);
    expect(error.message).toBe(`Failed to initialize ${label}: ${error.cause.message}`);
  });

  it('says so with debug when closing fails', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    const log = jest.spyOn(console, 'log').mockImplementation(() => {});
    cleanups.push(() => { warn.mockRestore(); log.mockRestore(); });
    const server = await startOfficialServer();
    cleanups.push(server.close);
    const mcp = make(server.base + path, true);
    await mcp.initialize();
    const { client } = mcp as any;
    const close = client.close.bind(client);
    const problem = new Error('stuck');
    client.close = async () => { await close(); throw problem; };
    await mcp.close();
    expect(warn).toHaveBeenCalledWith(`Error closing ${label}:`, problem);
  });

  it('shows the same fields', () => {
    const mcp = make(`http://127.0.0.1:9${path}`);
    expect(Object.keys(JSON.parse(JSON.stringify(mcp))).sort()).toEqual([...fields].sort());
    expect((mcp as any).client).toBeNull();
  });
});

it('MCP of mcpSse uses createTransport so saved OAuth tokens reach authenticated SSE servers', async () => {
  const connectMod = await import('../../src/mcp/connect');
  const spy = jest.spyOn(connectMod, 'createTransport');
  cleanups.push(() => spy.mockRestore());
  const server = await startOfficialServer();
  cleanups.push(server.close);
  const mcp = new SseMCP(server.base + '/sse');
  cleanups.push(() => mcp.close());
  await mcp.initialize();
  expect(spy).toHaveBeenCalledWith({ type: 'sse', url: server.base + '/sse' });
});
