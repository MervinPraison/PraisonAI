/**
 * Verifies that MCP wrapper classes and runtime helpers delegate transport and
 * client lifecycle setup to `src/mcp/connect.ts` and `src/utils/mcp-pagination.ts`.
 */
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import * as mcpConnect from '../../src/mcp/connect';
import { MCP as MCPSse } from '../../src/tools/mcpSse';
import { HTTPStreamingTransport, MCPHttpStreaming } from '../../src/tools/mcpHttpStreaming';
import { connectMcp } from '../../src/cli/runtime/mcp-servers';

describe('MCP wrapper delegation', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('openMCPClient constructs transport via createTransport and closes client on connect failure', async () => {
    const connectSpy = jest.spyOn(Client.prototype, 'connect').mockRejectedValueOnce(new Error('handshake failed'));
    const closeSpy = jest.spyOn(Client.prototype, 'close').mockResolvedValue(undefined);

    await expect(
      mcpConnect.openMCPClient({ type: 'http', url: 'http://localhost:9999/mcp', oauth: false }, { timeout: 5000 })
    ).rejects.toThrow('handshake failed');

    expect(connectSpy).toHaveBeenCalledTimes(1);
    expect(connectSpy.mock.calls[0][0]).toBeInstanceOf(HTTPStreamingTransport);
    expect(connectSpy.mock.calls[0][1]).toEqual({ timeout: 5000 });
    expect(closeSpy).toHaveBeenCalledTimes(1);
  });

  it('tools/mcpSse MCP delegates SSE transport creation to createTransport', async () => {
    const fakeTransport = { start: jest.fn(), send: jest.fn(), close: jest.fn().mockResolvedValue(undefined) } as any;
    const createTransportSpy = jest.spyOn(mcpConnect, 'createTransport').mockResolvedValue(fakeTransport);
    jest.spyOn(Client.prototype, 'connect').mockResolvedValue(undefined);
    jest.spyOn(Client.prototype, 'request').mockResolvedValue({ tools: [{ name: 'ping', inputSchema: { type: 'object' } }] } as never);
    jest.spyOn(Client.prototype, 'close').mockResolvedValue(undefined);

    const mcp = new MCPSse('http://localhost:9999/sse');
    await mcp.initialize();
    expect(createTransportSpy).toHaveBeenCalledWith({ type: 'sse', url: 'http://localhost:9999/sse' });
    expect([...mcp].map((t) => t.name)).toEqual(['ping']);
    await mcp.close();
  });

  it('tools/mcpHttpStreaming MCPHttpStreaming delegates HTTP transport + options to createTransport', async () => {
    const fakeTransport = { start: jest.fn(), send: jest.fn(), close: jest.fn().mockResolvedValue(undefined) } as any;
    const createTransportSpy = jest.spyOn(mcpConnect, 'createTransport').mockResolvedValue(fakeTransport);
    jest.spyOn(Client.prototype, 'connect').mockResolvedValue(undefined);
    jest.spyOn(Client.prototype, 'request').mockResolvedValue({ tools: [{ name: 'echo', inputSchema: { type: 'object' } }] } as never);
    jest.spyOn(Client.prototype, 'close').mockResolvedValue(undefined);

    const mcp = new MCPHttpStreaming('http://localhost:9999/mcp', false, { headers: { Authorization: 'Bearer secret' } });
    expect(mcp).toBeInstanceOf(MCPSse);
    expect(JSON.stringify(mcp)).not.toContain('secret');

    await mcp.initialize();
    expect(createTransportSpy).toHaveBeenCalledWith({
      type: 'http',
      url: 'http://localhost:9999/mcp',
      headers: { Authorization: 'Bearer secret' },
    });
    expect([...mcp].map((t) => t.name)).toEqual(['echo']);
    await mcp.close();
  });

  it('cli/runtime/mcp-servers connectMcp delegates stdio, sse, and http targets to openMCPClient', async () => {
    const fakeClient = { close: jest.fn().mockResolvedValue(undefined) } as unknown as Client;
    const openSpy = jest.spyOn(mcpConnect, 'openMCPClient').mockResolvedValue({
      client: fakeClient,
      transport: {} as any,
    });

    await connectMcp({ name: 'local', command: 'node', args: ['server.js'] });
    expect(openSpy).toHaveBeenLastCalledWith(
      { type: 'stdio', command: 'node', args: ['server.js'] },
      { name: 'praisonai-ts', version: '1.0.0' },
    );

    await connectMcp({ name: 'remote-sse', command: 'https://example.com/sse', headers: { 'X-Key': 'k' } });
    expect(openSpy).toHaveBeenLastCalledWith(
      { type: 'sse', url: 'https://example.com/sse', headers: { 'X-Key': 'k' }, oauth: false },
      { name: 'praisonai-ts', version: '1.0.0' },
    );

    await connectMcp({ name: 'remote-http', command: 'https://example.com/mcp', headers: { 'X-Key': 'k' } });
    expect(openSpy).toHaveBeenLastCalledWith(
      { type: 'http', url: 'https://example.com/mcp', headers: { 'X-Key': 'k' }, oauth: false },
      { name: 'praisonai-ts', version: '1.0.0' },
    );
  });
});
