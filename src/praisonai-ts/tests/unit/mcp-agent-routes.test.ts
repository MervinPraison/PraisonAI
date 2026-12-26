/** An Agent uses the tools of an official MCP server, whichever client of this SDK brings them. */
import { startModelServer } from '../helpers/http-model-server';
import * as path from 'node:path';
import { Agent } from '../../src/agent';
import { createMCP } from '../../src/ai/mcp';
import { MCPClient, serveAgents } from '../../src/mcp';
import { toolCallOutput } from '../../src/mcp/result';
import { MCP } from '../../src/tools/mcp';
import { startOfficialServer } from '../helpers/official-mcp-server';

const cleanups: Array<() => Promise<unknown> | void> = [];
afterEach(async () => { for (const cleanup of cleanups.splice(0).reverse()) await cleanup(); });

/** The tools for `tools:`, from a client of the kind `route`. */
const routes: Record<string, (url: string) => Promise<any>> = {
  'the MCP object': async (url) => { const mcp = new MCP(url); cleanups.push(() => mcp.close()); await mcp.initialize(); return mcp; },
  'the tools of MCP': async (url) => { const mcp = new MCP(url); cleanups.push(() => mcp.close()); await mcp.initialize(); return [...mcp]; },
  'the MCP object in a list': async (url) => { const mcp = new MCP(url); cleanups.push(() => mcp.close()); await mcp.initialize(); return [mcp]; },
  'createMCP().tools()': async (url) => {
    const client = await createMCP({ transport: { type: url.endsWith('/sse') ? 'sse' : 'http', url } });
    cleanups.push(() => client.close());
    return client.tools();
  },
  'MCPClient.getToolsAsAISDK()': async (url) => {
    const client = new MCPClient({ serverUrl: url });
    cleanups.push(() => client.disconnect());
    await client.connect();
    return client.getToolsAsAISDK();
  },
};

describe.each(['/mcp', '/sse'])('over %s', (endpoint) => {
  it.each(Object.entries(routes))('%s', async (_route, load) => {
    const { base, close } = await startOfficialServer();
    cleanups.push(close);
    const tools = await load(base + endpoint);
    const model = await startModelServer([
      { tools: [{ name: 'add', args: { a: 2, b: 3 } }, { name: 'lines', args: {} }, { name: 'fail', args: {} }] },
      { text: 'Done.' },
    ]);
    cleanups.push(() => model.close());
    const agent = new Agent({ instructions: 'Use the tools', apiKey: 'test', baseURL: model.url, stream: false, verbose: false, tools } as any);
    expect(await agent.chat('go')).toBe('Done.');

    const [first, second] = model.requests as any[];
    const offered = first.body.tools.find((t: any) => t.function.name === 'add').function;
    expect(offered.description).toContain('Add two numbers');
    expect(offered.parameters).toMatchObject({ properties: { a: { type: 'number', description: 'First' }, b: { type: 'number' } }, required: ['a', 'b'] });
    const told = second.body.messages.filter((m: any) => m.role === 'tool').map((m: any) => m.content);
    expect(told[0]).toBe('5');
    expect(told[1]).toMatch(/one[\s\S]*two/);
    expect(told[2]).toMatch(/error/i);
    expect(told[2]).toContain('the disk is full');
  });
});

it('a local program, by its command', async () => {
  const program = path.join(__dirname, '../fixtures/mcp/notes-server.cjs');
  const mcp = new MCP(`"${process.execPath}" "${program}"`);
  cleanups.push(() => mcp.close());
  await mcp.initialize();
  const model = await startModelServer([{ tools: [{ name: 'whoami', args: {} }] }, { text: 'Done.' }]);
  cleanups.push(() => model.close());
  const agent = new Agent({ instructions: 'Use the tools', apiKey: 'test', baseURL: model.url, stream: false, verbose: false, tools: mcp } as any);
  expect(await agent.chat('go')).toBe('Done.');
  expect((model.requests as any[])[1].body.messages.find((m: any) => m.role === 'tool').content).not.toMatch(/error/i);
});

it.each([
  ['text that says more than the structured content', [{ type: 'text', text: 'It is sunny.' }], { id: 7 }, 'It is sunny.'],
  ['structured content that the text repeats', [{ type: 'text', text: '{ "id": 7 }' }], { id: 7 }, { id: 7 }],
  ['structured content without text', [], { id: 7 }, { id: 7 }],
])('gives an agent %s', (_label, content, structuredContent, expected) => {
  expect(toolCallOutput('t', { content, structuredContent })).toEqual(expected);
});

it('an agent talks to an agent that another program serves', async () => {
  const server = await serveAgents({ name: 'Echo', chat: async message => `you said ${message}` }, { port: 0 });
  cleanups.push(() => server.stop());
  const mcp = new MCP(server.url!);
  cleanups.push(() => mcp.close());
  await mcp.initialize();
  expect(await mcp.tools[0].execute({ message: 'hi' })).toBe('you said hi');
});
