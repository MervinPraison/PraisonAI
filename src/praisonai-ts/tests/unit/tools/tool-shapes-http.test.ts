/**
 * Every shape a tool can have in an Agent's `tools`, over real HTTP: what the
 * model is told, and that the call reaches the tool with the right arguments.
 */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { Server as McpServer } from '@modelcontextprotocol/sdk/server/index.js';
import { StreamableHTTPServerTransport } from '@modelcontextprotocol/sdk/server/streamableHttp.js';
import { CallToolRequestSchema, ListToolsRequestSchema } from '@modelcontextprotocol/sdk/types.js';
import { jsonSchema, tool as aiTool } from 'ai';
import { z } from 'zod/v4';
import { Agent } from '../../../src/agent/simple';
import { createMCP, mcpToolsToAITools } from '../../../src/ai/mcp';
import { MCPClient } from '../../../src/mcp';
import { MCP } from '../../../src/tools/mcp';
import { BaseTool, coerceToFunctionTool, createTool, functionToTool, tool, type ToolContext } from '../../../src/tools';
import { AgentTeam, Task } from '../../../src/index';

let model: ModelServer;
const cleanups: Array<() => unknown> = [];
beforeEach(async () => {
  jest.spyOn(console, 'error').mockImplementation(() => undefined); // refused calls are logged
  model = await startModelServer([]);
});
afterEach(async () => {
  for (const cleanup of cleanups.splice(0).reverse()) await cleanup();
  await model.close();
  jest.restoreAllMocks();
});

/** Offer `tools`, have the model call `name` with `args`; returns what the model was told. */
async function run(tools: any, name: string, args: unknown, options: Record<string, unknown> = {}) {
  model.setScript([{ tools: [{ name, args }] }, { text: 'done' }]);
  const agent = new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: model.url, stream: false, verbose: false, tools, ...options } as any);
  await agent.chat('go');
  const [first, second] = model.requests.slice(-2);
  const offered = first.body.tools.find((t: any) => t.function.name === name)?.function;
  return { offered, schema: offered?.parameters, result: second.toolMessages[0].content };
}

const text = (name: string, extra = {}) => ({ type: 'string', description: `Parameter ${name} for function weather`, ...extra });

describe('plain functions', () => {
  const kinds: Array<[string, (...args: any[]) => any, any, unknown[], unknown]> = [
    ['a default value', function weather(city: string, days = 5) { return [city, days]; },
      { properties: { city: text('city'), days: { ...text('days'), type: 'number' } }, required: ['city'] }, ['x', 5], { city: 'x' }],
    ['null for a default value', function weather(city: string, days = 5) { return [city, days]; },
      expect.anything(), ['x', 5], { city: 'x', days: null }],
    ['destructured inputs', function weather({ city, days = 5, unit: u = 'C', ...rest }: any) { return [city, days, u, rest]; },
      { properties: { city: text('city'), days: { ...text('days'), type: 'number' }, unit: text('unit') }, required: ['city'] }, ['x', 5, 'C', {}], { city: 'x' }],
    ['both', function weather(id: string, { fast = false, place: { street } }: any = {}) { return [id, fast, street]; },
      { properties: { id: text('id'), fast: { ...text('fast'), type: 'boolean' }, place: { ...text('place'), type: 'object' } }, required: ['id', 'place'] },
      ['7', true, 's'], { id: '7', fast: true, place: { street: 's' } }],
    ['defaults that hold commas, brackets and comments',
      function weather(sep = ',)', list = ['a', 'b'] /* one, two */, last: any = (() => 'z')()) { return [sep, list, last]; },
      { properties: { sep: text('sep'), list: { ...text('list'), type: 'array', items: { type: 'string' } }, last: text('last') }, required: [] },
      [',)', ['a', 'b'], 'y'], { last: 'y' }],
    ['a rest parameter after a named one', function weather(city: string, ...rest: string[]) { return [city, rest]; },
      { properties: { city: text('city') }, required: ['city'] }, ['x', []], { city: 'x' }],
  ];
  it.each(kinds)('%s', async (_kind, fn, schema, result, args) => {
    const seen = await run([fn], 'weather', args);
    if (schema.properties) expect(seen.schema).toEqual({ type: 'object', ...schema });
    expect(JSON.parse(seen.result)).toEqual(result);
  });

  it('an arrow without brackets, and a method', async () => {
    const shout = Object.defineProperty(eval('async city => city + "!"'), 'name', { value: 'shout' });
    expect(await run([shout], 'shout', { city: 'x' })).toMatchObject({ schema: { required: ['city'] }, result: 'x!' });
    const { greet } = { greet(name: string) { return `hi ${name}`; } };
    expect(await run([greet], 'greet', { name: 'x' })).toMatchObject({ schema: { required: ['name'] }, result: 'hi x' });
  });

  it('describes a function given as toolFunctions the same way', async () => {
    const seen = await run(undefined, 'weather', { city: 'x' }, { toolFunctions: { weather: ({ city, days = 5 }: any) => `${city} ${days}` } });
    expect(seen).toMatchObject({ schema: { properties: { days: { type: 'number' } }, required: ['city'] }, result: 'x 5' });
  });

  it('warns once when the names were minified or cannot be read', () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    const make = (tools: any[]) => new Agent({ instructions: 'x', apiKey: 'test', verbose: false, tools });
    const n = (o: string, t: string) => o + t;
    make([n]);
    make([n]);
    expect(warn.mock.calls).toEqual([[expect.stringMatching(/'n' .*minified.*tool\(\{/)]]);
    make([function weather(city: string) { return city; }.bind(null)]);
    expect(warn).toHaveBeenLastCalledWith(expect.stringContaining('cannot be read'));
    warn.mockClear();
    make([function add(a: number, b: number) { return a + b; }, function now() { return 1; }]);
    expect(warn).not.toHaveBeenCalled();
  });

  it('functionToTool() reads them the same way, and does not hold arguments to guessed types', async () => {
    const made = functionToTool(function add(a: number, b = 2) { return a + b; });
    expect(made.parameters).toMatchObject({ properties: { b: { type: 'number' } }, required: ['a'] });
    expect(await made.execute({ a: 1 })).toBe(3);
  });
});

describe('tool objects', () => {
  const parameters = z.object({ city: z.string().transform(c => c.toUpperCase()), days: z.number().default(1) });
  const execute = jest.fn(async ({ city, days }: any) => `${city} ${days}`);
  beforeEach(() => execute.mockClear());
  class Weather extends BaseTool {
    name = 'weather';
    description = 'd';
    parameters = parameters;
    run = execute;
  }
  const base = { name: 'weather', description: 'd' };
  const kinds: Array<[string, () => any]> = [
    ['tool()', () => tool({ ...base, parameters, execute })],
    ['createTool({ run })', () => createTool({ ...base, parameters, run: execute })],
    ['createTool({ execute })', () => createTool({ ...base, parameters, execute })],
    ['a BaseTool class', () => new Weather()],
    ['a registered BaseTool', () => coerceToFunctionTool(new Weather())],
    ['a plain object', () => ({ ...base, parameters, execute })],
    ['a plain object with run()', () => ({ ...base, parameters, run: execute })],
    ['an AI SDK tool with a name', () => ({ name: 'weather', ...aiTool({ description: 'd', inputSchema: parameters, execute }) })],
  ];

  it.each(kinds)('%s gets checked arguments, once', async (_kind, make) => {
    const good = await run([make()], 'weather', { city: 'Paris' });
    expect(good.offered).toMatchObject({ description: 'd', parameters: { properties: { city: { type: 'string' } }, required: ['city'] } });
    expect(good.result).toBe('PARIS 1');

    execute.mockClear();
    const bad = await run([make()], 'weather', { city: 42 });
    expect(bad.result).toMatch(/^Error: Invalid arguments for tool 'weather': city: .*string/);
    expect(execute).not.toHaveBeenCalled();
  });

  it('checks a tool described with JSON Schema', async () => {
    const seen = await run([tool({
      ...base, parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] }, execute,
    })], 'weather', { city: 42 });
    expect(seen.result).toContain('city: expected string, received number');
    expect(execute).not.toHaveBeenCalled();
  });

  it('checks before it asks for approval, and does not retry bad arguments', async () => {
    const guard = jest.fn(() => true);
    const strict = tool({ ...base, parameters, execute, inputGuardrails: guard as any, retryPolicy: { initialDelayMs: 0 } });
    await expect(strict.execute({ city: 1 as any })).rejects.toThrow('Invalid arguments');
    expect(guard).not.toHaveBeenCalled();
    const checks = jest.fn(() => ({ issues: [{ message: 'no' }] }));
    await run([{ ...base, inputSchema: { type: 'object', properties: {}, '~standard': { validate: checks, jsonSchema: { input: () => ({ type: 'object' }) } } }, execute }],
      'weather', { city: 'x' }, { toolConfig: { retryPolicy: { maxAttempts: 3, initialDelay: 0 } } });
    expect(checks).toHaveBeenCalledTimes(1);
  });

  it('checks against the schema the model saw', async () => {
    const wide = tool({
      ...base,
      parameters: z.object({ city: z.string() }),
      dynamicSchemaOverrides: schema => ({ ...schema, properties: { ...schema.properties, extra: { type: 'number' } } }),
      execute: async args => args,
    });
    expect(await wide.execute({ city: 'x', extra: 1 } as any)).toEqual({ city: 'x', extra: 1 });
  });

  it('createTool() without a function says so at once', () => {
    expect(() => createTool({ ...base })).toThrow("Tool 'weather': createTool() needs a `run` (or `execute`) function");
  });

  it('safeRun() reports arguments that do not fit', async () => {
    expect(await new Weather().safeRun({ city: 1 })).toMatchObject({ success: false, error: expect.stringContaining('city') });
    expect(await createTool({ ...base, parameters, run: execute }).safeRun({ city: 1 as any })).toMatchObject({ success: false });
  });

  it('createTool() and BaseTool also get the context of the call', async () => {
    const seen: unknown[] = [];
    class Weather extends BaseTool<{ city: string }, string> {
      name = 'weather';
      description = 'd';
      run(_args: { city: string }, context?: ToolContext) { seen.push(context); return 'ok'; }
    }
    const made = createTool({ name: 'weather', description: 'd', execute: (_args, context) => { seen.push(context); return 'ok'; } });
    for (const one of [new Weather(), made]) {
      const server = await startModelServer([{ tools: [{ name: 'weather', args: { city: 'x' }, id: 'call_7' }] }, { text: 'done' }]);
      cleanups.push(() => server.close());
      await new Agent({ name: 'A', instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false, tools: [one] })
        .chat('go', undefined, new AbortController().signal);
    }
    const context = expect.objectContaining({ agentName: 'A', toolCallId: 'call_7', signal: expect.any(AbortSignal) });
    expect(seen).toEqual([context, context]);
  });

  it('a named set as the tools of a Task', async () => {
    const server = await startModelServer([{ tools: [{ name: 'weather', args: { city: 'x' } }] }, { text: 'done' }]);
    cleanups.push(() => server.close());
    const execute = jest.fn(async () => 'ok');
    const agent = new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false });
    const task = new Task({ name: 't', description: 'd', agent, tools: { weather: aiTool({ inputSchema: z.object({ city: z.string() }), execute }) } });
    await new AgentTeam({ agents: [agent], tasks: [task], verbose: false }).start();
    expect(server.requests[0].body.tools.map((each: any) => each.function.name)).toEqual(['weather']);
    expect(execute).toHaveBeenCalledTimes(1);
  });

  it('an AI SDK tool set, with the second argument its tools read', async () => {
    const tools = {
      weather: aiTool({ description: 'd', inputSchema: parameters, execute: async ({ city }: any, { messages }: any) => `${city} ${messages.length}` }),
      search: aiTool({ description: 's', inputSchema: jsonSchema<{ q: string }>({ type: 'object', properties: { q: { type: 'string' } }, required: ['q'] }), execute: async ({ q }: any) => q }),
    };
    expect((await run(tools, 'weather', { city: 'x' })).result).toBe('X 0');
    const seen = await run([() => 1, tools], 'search', { q: 'y' });
    expect(seen).toMatchObject({ schema: { properties: { q: { type: 'string' } }, required: ['q'] }, result: 'y' });
  });
});

describe('MCP tools', () => {
  const inputSchema = { type: 'object' as const, properties: { a: { type: 'number' }, b: { type: 'number' } }, required: ['a', 'b'] };
  let url: string;
  beforeEach(async () => {
    const http = createServer(async (req, res) => {
      if (req.method !== 'POST') return void res.writeHead(405).end();
      const server = new McpServer({ name: 'test', version: '1.0.0' }, { capabilities: { tools: {} } });
      server.setRequestHandler(ListToolsRequestSchema, async () => ({ tools: [{ name: 'add', description: 'Add', inputSchema }] }));
      server.setRequestHandler(CallToolRequestSchema, async ({ params }) => ({
        content: [{ type: 'text' as const, text: `sum ${Number(params.arguments?.a) + Number(params.arguments?.b)}` }],
      }));
      const transport = new StreamableHTTPServerTransport({ sessionIdGenerator: undefined, enableJsonResponse: true });
      await server.connect(transport);
      await transport.handleRequest(req, res);
    });
    await new Promise<void>(resolve => http.listen(0, '127.0.0.1', resolve));
    cleanups.push(() => new Promise(resolve => { http.close(resolve); http.closeAllConnections(); }));
    url = `http://127.0.0.1:${(http.address() as AddressInfo).port}/mcp`;
  });

  const expectAdd = (seen: Awaited<ReturnType<typeof run>>) => {
    expect(seen.schema).toEqual(inputSchema);
    expect(seen.result).toContain('sum 3');
  };

  it('createMCP().tools(), as a set or in a list, and mcpToolsToAITools()', async () => {
    const client = await createMCP({ transport: { type: 'http', url } });
    cleanups.push(() => client.close());
    const tools = await client.tools();
    for (const given of [tools, [tools], Object.values(tools), mcpToolsToAITools(tools)]) {
      expectAdd(await run(given, 'add', { a: 1, b: 2 }));
    }
    expect(() => new Agent({ instructions: 'x', tools: [client] })).toThrow('pass `await client.tools()`');
  });

  it('MCP, once it is connected', async () => {
    const mcp = new MCP(url);
    expect(() => new Agent({ instructions: 'x', tools: [mcp] })).toThrow('mcp.initialize()');
    await mcp.initialize();
    cleanups.push(() => mcp.close());
    expectAdd(await run([mcp], 'add', { a: 1, b: 2 }));
  });

  it('getToolsAsAISDK()', async () => {
    const client = new MCPClient({} as any);
    jest.spyOn(client, 'listTools').mockResolvedValue([{ name: 'add', description: 'Add', inputSchema }] as any);
    jest.spyOn(client, 'callTool').mockImplementation(async (_name, args: any) => ({ content: [{ type: 'text', text: `sum ${args.a + args.b}` }] }) as any);
    expectAdd(await run(await client.getToolsAsAISDK(), 'add', { a: 1, b: 2 }));
    expect(() => new Agent({ instructions: 'x', tools: [client] })).toThrow('pass `await client.getToolsAsAISDK()`');
    const listed = await client.listTools();
    expect(() => new Agent({ instructions: 'x', tools: listed })).toThrow('pass `await client.getToolsAsAISDK()`');
  });
});

describe('what is not a tool', () => {
  it('does not compile', () => {
    // @ts-expect-error a number is not a tool
    expect(() => new Agent({ instructions: 'x', tools: [42] })).toThrow();
  });

  it.each<[any, string]>([
    [[42], 'tools[0] is not a tool: expected a function or a tool object, got 42.'],
    [[() => 1, 'search'], 'tools[1] is not a tool'],
    [[null], 'tools[0] is not a tool'],
    [[{ foo: 1 }], 'got an object with foo.'],
    [[{ description: 'd', execute: async () => 1 }], 'tools[0] has no name'],
    ['search', '`tools` is not a tool'],
  ])('%j throws', (tools, message) => {
    expect(() => new Agent({ instructions: 'x', apiKey: 'test', tools })).toThrow(message);
  });

  it('throws for the tools of one call too', async () => {
    const agent = new Agent({ instructions: 'x', apiKey: 'test', baseURL: model.url, verbose: false });
    await expect(agent.chat('go', undefined, undefined, { tools: [42] as any })).rejects.toThrow('tools[0] is not a tool');
    expect(model.requests).toHaveLength(0);
  });

  it('leaves tool definitions as they are', async () => {
    const definition = { type: 'function', function: { name: 'later', description: 'd', parameters: { type: 'object', properties: {} } } };
    const seen = await run([definition], 'later', {}, { toolFunctions: { later: () => 'ran' } });
    expect(seen.offered).toEqual(definition.function);
    expect(seen.result).toBe('ran');
  });
});
