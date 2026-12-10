import { afterEach, beforeEach, describe, expect, it, jest } from '@jest/globals';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { createMCP } from '../../src/ai/mcp';
import { MCPClient } from '../../src/mcp';
import { MCP } from '../../src/tools/mcp';
import { MCPHttpStreaming } from '../../src/tools/mcpHttpStreaming';
import { MCP as MCPSse } from '../../src/tools/mcpSse';

const pages: Record<string, { tools: any[]; nextCursor?: string }> = {
  first: { tools: [{ name: 'a', inputSchema: { type: 'object' } }], nextCursor: 'p2' },
  p2: { tools: [{ name: 'b', inputSchema: { type: 'object' } }], nextCursor: 'p3' },
  p3: { tools: [{ name: 'c', inputSchema: { type: 'object' } }] },
};

describe('MCP tools/list pagination', () => {
  beforeEach(() => {
    jest.spyOn(Client.prototype, 'connect').mockResolvedValue(undefined);
    jest.spyOn(Client.prototype, 'listTools').mockImplementation(
      async (params?: any) => pages[params?.cursor ?? 'first'] as any
    );
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('createMCP returns tools from every page', async () => {
    const client = await createMCP({ transport: { type: 'stdio', command: 'unused' } });
    expect(Object.keys(await client.tools())).toEqual(['a', 'b', 'c']);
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
    (client as any).transport = {
      send: async (_method: string, params?: any) => pages[params?.cursor ?? 'first'],
    };
    await client.refreshTools();
    expect((client as any).session.tools.map((tool: any) => tool.name)).toEqual(['a', 'b', 'c']);
  });

  it('stops when the server repeats a cursor', async () => {
    jest.spyOn(Client.prototype, 'listTools').mockResolvedValue({ tools: [], nextCursor: 'same' } as any);
    const client = new MCPSse('http://localhost/sse');
    await client.initialize();
    expect(Client.prototype.listTools).toHaveBeenCalledTimes(2);
  });
});
