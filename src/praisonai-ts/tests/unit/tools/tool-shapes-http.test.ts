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

  describe('in toolFunctions', () => {
    const call = async (weather: Function, args: unknown, tools?: any) =>
      JSON.parse((await run(tools, 'weather', args, { toolFunctions: { weather } })).result);

    it('gets its values one by one when it has a parameter for each', async () => {
      expect(await call((city: string) => [`Sunny in ${city}`], { city: 'Paris' })).toEqual(['Sunny in Paris']);
      expect(await call((city: string, days = 5) => [city.trim(), days], { city: 'x' })).toEqual(['x', 5]);
      expect(await call((city: string, days = 5) => [city, days], { days: 2, city: 'x' })).toEqual(['x', 2]);
    });

    it.each<[string, Function, unknown, unknown]>([
      ['destructured', ({ city }: any) => [city], { city: 'x' }, ['x']],
      ['destructured, with more after it', ({ city }: any, more: any) => [city, typeof more], { city: 'x', more: 1 }, ['x', 'undefined']],
      ['a name that was not offered', (args: any) => [args.city], { city: 'x' }, ['x']],
      ['a name that was not offered beside one that was', (args: any) => [args.city], { args: 1, city: 'x' }, ['x']],
      ['its own name', (query: any) => [query.query], { query: 'x' }, ['x']],
      ['its own name, optional', (query: any) => [query?.query], { query: 'x' }, ['x']],
      ['its own name, in brackets', (query: any) => [query['query']], { query: 'x' }, ['x']],
      ['its own name, taken out', (query: any) => { const { query: text } = query; return [text]; }, { query: 'x' }, ['x']],
      ['every value', (args: any) => Object.values(args), { args: 'x' }, ['x']],
      ['all of it as JSON', (args: any) => [JSON.stringify(args)], { args: 'x' }, ['{"args":"x"}']],
      ['no parameter', function () { return [arguments[0]]; }, { city: 'x' }, [{ city: 'x' }]],
      ['a required value left out', (city: any) => [city], {}, [{}]],
    ])('still gets one object when it reads one: %s', async (_kind, weather, args, result) => {
      expect(await call(weather, args)).toEqual(result);
    });

    it('still gets one object when it has a definition', async () => {
      const definition = { type: 'function', function: { name: 'weather', parameters: { type: 'object', properties: { city: { type: 'string' } } } } };
      expect(await call((city: any) => [city], { city: 'x' }, [definition])).toEqual([{ city: 'x' }]);
    });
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

describe('an AI SDK tool that yields', () => {
  const temperature = (execute: any) => ({ weather: aiTool({ inputSchema: z.object({}), execute }) });

  it('answers with the last value', async () => {
    const seen = await run(temperature(async function* () { yield { status: 'loading' }; yield { status: 'ready', temp: 21 }; }), 'weather', {});
    expect(JSON.parse(seen.result)).toEqual({ status: 'ready', temp: 21 });
  });

  it('that fails says so', async () => {
    const seen = await run(temperature(async function* () { yield 1; throw new Error('no signal'); }), 'weather', {});
    expect(seen.result).toBe('Error: no signal');
  });

  it('stops when the run is cancelled', async () => {
    const cancel = new AbortController();
    let ended!: () => void;
    const finished = new Promise<void>(resolve => { ended = resolve; });
    const tools = temperature(async function* () {
      try {
        for (let n = 0; ; n++) {
          if (n === 2) cancel.abort();
          yield n;
        }
      } finally { ended(); }
    });
    model.setScript([{ tools: [{ name: 'weather', args: {} }] }]);
    const agent = new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: model.url, stream: false, verbose: false, tools });
    await expect(agent.chat('go', undefined, cancel.signal)).rejects.toThrow();
    await finished;
  });
});

describe('an Agent in `tools`', () => {
  it.each([['in a list', (expert: Agent) => [expert], 'invoke_expert'], ['in a named set', (expert: Agent) => ({ helper: expert }), 'helper']])(
    '%s is used as agent.asTool()', async (_kind, toolsOf, name) => {
      const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
      const other = await startModelServer([{ text: '4' }]);
      cleanups.push(() => other.close());
      const expert = new Agent({ name: 'expert', instructions: 'You do maths.', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: other.url, stream: false, verbose: false });
      const seen = await run(toolsOf(expert), name, { input: '2+2' });
      expect(seen).toMatchObject({ schema: { required: ['input'] }, result: '4' });
      expect(other.requests[0].messages.at(-1)).toEqual({ role: 'user', content: '2+2' });
      expect(warn).not.toHaveBeenCalled();
    });
});

it.each(['toString', 'constructor', '__proto__'])('a tool that nobody gave is unknown, also when it is named %s', async (name) => {
  expect((await run([() => 1], name, {})).result).toBe(`Error: Function ${name} not registered`);
  model.setScript([{ tools: [{ name, args: {} }] }, { text: 'done' }]);
  await new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: model.url, stream: false, verbose: false })
    .chat('go', undefined, undefined, { tools: [() => 1] });
  expect(model.requests.at(-1)!.toolMessages[0].content).toBe(`Error: Function ${name} not registered`);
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

  /** The tools of a server wait for the search, whatever their names; the others are sent. */
  const expectSearch = async (tools: any) => {
    const weather = tool({ name: 'weather', execute: async () => 'x' });
    const seen = await run([weather, tools], 'tool_call', { tool_name: 'add', tool_args: { a: 1, b: 2 } }, { toolSearch: true });
    expect(seen.result).toContain('sum 3');
    expect(model.requests.at(-2)!.toolNames).toEqual(['weather', 'tool_search', 'tool_describe', 'tool_call']);
    expect(model.requests.at(-1)!.rawBody).not.toContain('__praisonai');
  };

  it('createMCP().tools(), as a set or in a list, and mcpToolsToAITools()', async () => {
    const client = await createMCP({ transport: { type: 'http', url } });
    cleanups.push(() => client.close());
    const tools = await client.tools();
    for (const given of [tools, [tools], Object.values(tools), mcpToolsToAITools(tools)]) {
      expectAdd(await run(given, 'add', { a: 1, b: 2 }));
    }
    await expectSearch(tools);
    expect(() => new Agent({ instructions: 'x', tools: [client] })).toThrow('pass `await client.tools()`');
  });

  it('MCP, once it is connected', async () => {
    const mcp = new MCP(url);
    expect(() => new Agent({ instructions: 'x', tools: [mcp] })).toThrow('mcp.initialize()');
    await mcp.initialize();
    cleanups.push(() => mcp.close());
    expectAdd(await run([mcp], 'add', { a: 1, b: 2 }));
    await expectSearch(mcp);
    await expectSearch({ add: [...mcp][0] });
  });

  it('getToolsAsAISDK()', async () => {
    const client = new MCPClient({} as any);
    jest.spyOn(client, 'listTools').mockResolvedValue([{ name: 'add', description: 'Add', inputSchema }] as any);
    jest.spyOn(client, 'callTool').mockImplementation(async (_name, args: any) => ({ content: [{ type: 'text', text: `sum ${args.a + args.b}` }] }) as any);
    expectAdd(await run(await client.getToolsAsAISDK(), 'add', { a: 1, b: 2 }));
    expect(() => new Agent({ instructions: 'x', tools: [client] })).toThrow('pass `await client.getToolsAsAISDK()`');
    await expectSearch(await client.getToolsAsAISDK());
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

describe('a definition without a function to call', () => {
  const parameters = { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] };
  const nested = { type: 'function', function: { name: 'weather', description: 'The weather', parameters } };
  it.each([
    ['nested', nested, nested], ['flat, as the Responses API has it', { type: 'function', name: 'weather', description: 'The weather', parameters }, nested],
    ['flat and strict', { type: 'function', name: 'weather', description: 'The weather', parameters, strict: true }, { ...nested, function: { ...nested.function, strict: true } }],
    ['without a type', { name: 'weather', description: 'The weather', parameters }, nested],
  ])('%s', async (_, definition, sent) => {
    for (const llm of ['gpt-4o-mini', 'anthropic/claude-haiku-4-5']) {
      model.setScript([{ text: 'done' }]);
      const agent = new Agent({ instructions: 'x', llm, apiKey: 'test', baseURL: llm.startsWith('gpt') ? model.url : model.url.replace(/\/v1$/, ''), stream: false, verbose: false, tools: [definition] } as any);
      await agent.chat('go');
      const [offered] = model.requests.at(-1)!.body.tools;
      if (llm.startsWith('gpt')) expect(offered).toEqual(sent);
      else expect(offered).toMatchObject({ name: 'weather', description: 'The weather', input_schema: parameters });
    }
  });

  it('of a flat one, `toolFunctions` may take the values themselves or the object', async () => {
    const seen: unknown[] = [];
    const callbacks = [(city: string) => { seen.push(city.trim()); return 'dry'; }, ({ city }: { city: string }) => { seen.push(city.trim()); return 'dry'; }];
    for (const weather of callbacks) {
      model.setScript([{ tools: [{ name: 'weather', args: { city: 'Paris ' } }] }, { text: 'done' }]);
      const agent = new Agent({
        instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: model.url, stream: false, verbose: false,
        tools: [{ type: 'function', name: 'weather', description: 'The weather', parameters }], toolFunctions: { weather },
      } as any);
      await agent.chat('go');
      expect(model.requests.at(-1)!.body.tools).toEqual([nested]);
    }
    expect(seen).toEqual(['Paris', 'Paris']);
  });
});
