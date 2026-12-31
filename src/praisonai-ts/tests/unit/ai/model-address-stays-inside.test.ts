/**
 * What a visitor reads when something fails. Of a failed model call its kind and status: the address,
 * the server's answer and what to do about it are for the developer, in the log. A tool's own words stay whole.
 */
import { inspect } from 'node:util';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { startPlatformApi } from '../../helpers/platform-api';
import { Agent, AgentFlow, AgentOS, AgentTeam, Bot, LLMError, tool } from '../../../src';
import { createRouteHandler } from '../../../src/ai/nextjs';
import { createHonoHandler } from '../../../src/ai/server';
import { WebSocketGateway } from '../../../src/gateway/server';
import { GatewayClient } from '../../../src/gateway/client';
import { askTools, callTool, publishedTools } from '../../../src/mcp/published-tools';
import { A2A } from '../../../src/ui/a2a';
import { AGUI } from '../../../src/ui/agui';
import { errorText, toolErrorText } from '../../../src/utils/web-server';

const PAGE = '<html><body>nginx on llm.inside-7.example:8443</body></html>';
/** Answers each request with {@link PAGE}. */
let failing: ModelServer;
/** Calls the tool `work` once, then answers. */
let working: ModelServer;
let log: unknown[][];
beforeAll(async () => {
  failing = await startModelServer(() => ({ status: 502, body: PAGE }));
  working = await startModelServer((request) => (request.messages.some((m) => m.role === 'tool') ? { text: 'done' } : { tools: [{ name: 'work', args: {} }] }));
});
afterAll(() => Promise.all([failing.close(), working.close()]));
const stops: Array<() => unknown> = [];
beforeEach(() => {
  log = [];
  for (const level of ['error', 'warn', 'log'] as const) jest.spyOn(console, level).mockImplementation((...args) => { log.push(args); });
});
afterEach(async () => {
  for (const stop of stops.splice(0).reverse()) await stop();
  jest.restoreAllMocks();
});

const inner = (baseURL = failing.origin) => new Agent({
  name: 'Inner', instructions: 'i', llm: { model: 'anthropic/claude-opus-4-8', apiKey: 'test', baseURL }, retry: { maxRetries: 0 }, verbose: false,
} as any);
const work = (execute: () => Promise<unknown>) => tool({ name: 'work', description: 'w', parameters: { type: 'object', properties: {} }, execute });
const outer = (execute: () => Promise<unknown>) => new Agent({
  name: 'Outer', instructions: 'o', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: working.url, verbose: false, tools: [work(execute)],
} as any);

const post = (body: unknown, headers = {}, path = '') =>
  new Request(`http://app.test/${path}`, { method: 'POST', headers: { 'Content-Type': 'application/json', ...headers }, body: JSON.stringify(body) });
const chat = { messages: [{ id: '1', role: 'user', parts: [{ type: 'text', text: 'hi' }] }] };
const route = async (agent: any, more: object = {}, body: unknown = { message: 'hi' }) => (await createRouteHandler({ agent, ...more })(post(body) as any)).text();
const agui = async (agent: any) => (await new AGUI({ agent }).handle(post({ messages: [{ id: '1', role: 'user', content: 'hi' }] }, {}, 'agui'))).text();
const agentOS = async (options: object, path: string) => {
  const os = new AgentOS({ ...options, config: { port: 0 } } as any);
  await os.serve();
  stops.push(() => os.stop());
  const { port } = (os as any)._server.address();
  return (await fetch(`http://127.0.0.1:${port}${path}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{"message":"hi"}' })).text();
};
/** All that a client of the gateway gets to see. */
const gateway = async (agent: any) => {
  const server = new WebSocketGateway({ port: 0, agents: { it: agent } });
  await server.start();
  stops.push(() => server.stop());
  const client = new GatewayClient({ url: server.url, agentId: 'it' });
  stops.push(() => client.close());
  await client.connect();
  const seen: unknown[] = [];
  (client as any).socket.addEventListener('message', ({ data }: any) => seen.push(String(data)));
  seen.push(await client.send('hi').catch((error) => error.message));
  return seen.join('\n');
};
const telegram = async (agent: any) => {
  const update = { update_id: 1, message: { message_id: 1, from: { id: 1, is_bot: false }, chat: { id: 1, type: 'private' }, text: 'hi' } };
  const api = await startPlatformApi(async ({ path, body }) => {
    if (path.endsWith('/getMe')) return { ok: true, result: { id: 7, is_bot: true, username: 'b' } };
    if (!path.endsWith('/getUpdates')) return { ok: true, result: { message_id: 2 } };
    if (body.offset > 1) await new Promise((resolve) => setTimeout(resolve, 50));
    return { ok: true, result: body.offset > 1 ? [] : [update] };
  });
  stops.push(() => api.close());
  const bot = new Bot('telegram', { token: 'T', apiUrl: api.url, agent, unknownUserPolicy: 'allow' } as any);
  await bot.start();
  stops.push(() => bot.stop());
  return (await api.waitFor('/sendMessage'))[0].body.text;
};

const FAILED = 'The model call failed: overloaded (status 502).';
const places: Array<[string, string, (agent: any) => Promise<string>]> = [
  ['a route', FAILED, (agent) => route(agent)],
  ['a streaming route', FAILED, (agent) => route(agent, { streaming: true })],
  ['useChat', 'An error occurred.', (agent) => route(agent, { streaming: 'ui-message' }, chat)],
  ['a server adapter', FAILED, async (agent) => {
    const answer = createHonoHandler({ handler: async () => agent.chat('hi') });
    return (await answer({ req: { json: async () => ({}), method: 'POST' }, json: (body: unknown) => new Response(JSON.stringify(body)) })).text();
  }],
  ['AG-UI', FAILED, agui],
  ['A2A', FAILED, async (agent) => (await new A2A({ agent }).handle(post({
    jsonrpc: '2.0', id: 1, method: 'SendMessage', params: { message: { messageId: '1', role: 'ROLE_USER', parts: [{ text: 'hi' }] } },
  }, { 'A2A-Version': '1.0' }, 'a2a'))).text()],
  ['an MCP tool', FAILED, async (agent) => JSON.stringify(await callTool(askTools([agent])[0], { message: 'hi' }, {} as any))],
  ['AgentOS', FAILED, (agent) => agentOS({ agents: [agent] }, '/api/chat')],
  ['AgentOS, streaming', FAILED, (agent) => agentOS({ agents: [agent] }, '/api/chat/stream')],
  ['a team of AgentOS', FAILED, (agent) => agentOS({ teams: [new AgentTeam({ name: 't', agents: [agent], verbose: false } as any)] }, '/api/teams/t/run')],
  ['a flow of AgentOS', FAILED, (agent) => agentOS({ flows: [new AgentFlow({ name: 'f', steps: [agent] })] }, '/api/flows/f/run')],
  ['the gateway', 'The agent could not answer. Please try again.', gateway],
  ['a bot', 'Sorry, something went wrong. Please try again.', telegram],
];

it('the program gets the whole error', async () => {
  await expect(inner().chat('hi')).rejects.toThrow(/502 .<html>.*inside-7.*Try again later, or set fallbackModels\./);
});

it.each(places)('%s names a failed model call, and the log has the rest', async (_place, said, visit) => {
  const text = await visit(inner());
  expect(text).toContain(said);
  expect(text).not.toMatch(/inside-7|127\.0\.0\.1|html|fallbackModels|Try again later/);
  expect(inspect(log, { depth: 9 })).toContain('inside-7');
}, 30_000);

const refused = 'http://127.0.0.1:9/v1/inside';
it.each([
  ['that finds no server', refused, () => ({}), 'The model call failed: connection error.'],
  ['with a wrong key', undefined, () => ({ status: 401, error: { message: 'Wrong key at inside' } }), 'The model call failed: auth (status 401).'],
  ['that is limited', undefined, () => ({ status: 429, error: { message: 'inside is busy' } }), 'The model call failed: rate limit (status 429).'],
  ['for no such model', undefined, () => ({ status: 404, error: { message: 'inside has no such model' } }), 'The model call failed: model not found (status 404).'],
  ['that is answered with a page', undefined, () => ({ body: { page: 'inside' } }), 'The model call failed.'],
] as Array<[string, string | undefined, () => object, string]>)('a visitor reads only what kind of failure it was: a call %s', async (_what, address, reply, said) => {
  const server = await startModelServer(reply as any);
  stops.push(() => server.close());
  const agent = new Agent({ instructions: 'i', llm: { model: 'gpt-4o-mini', apiKey: 'test', baseURL: address ?? server.url }, retry: { maxRetries: 0 }, stream: false, verbose: false } as any);
  expect(JSON.parse(await route(agent))).toEqual({ error: said });
}, 30_000);

const toolPlaces: Array<[string, (execute: () => Promise<unknown>) => Promise<string>]> = [
  ['useChat', (execute) => route(outer(execute), { streaming: 'ui-message' }, chat)],
  ['useChat with a team', (execute) => route(new AgentTeam({ agents: [outer(execute)], verbose: false } as any), { streaming: 'ui-message' }, chat)],
  ['AG-UI', (execute) => agui(outer(execute))],
  ['the gateway', (execute) => gateway(outer(execute))],
  ['an MCP server', async (execute) => JSON.stringify(await callTool(publishedTools([work(execute)])[0], {}, {} as any))],
];
const OWN = [
  'Connection error: the orders table is locked until 14:00. Order 55 was NOT saved. Use save_later instead.',
  '3 of 5 orders were sent, do not send them again. fetch failed: shop api returned 503\nNot sent: 14, 15',
  'Check the shop and the address Main Street 5. Check the address https://shop.example/orders. Then ask again.',
];

it.each(toolPlaces)('%s shows the whole text of a tool that failed', async (_place, visit) => {
  for (const words of OWN) expect(await visit(async () => { throw new Error(words); })).toContain(JSON.stringify(words).slice(1, -1));
}, 30_000);

it('AgentOS shows the whole text of a step that failed', async () => {
  const steps = [async () => { throw new Error(OWN[1]); }];
  expect(JSON.parse(await agentOS({ flows: [new AgentFlow({ name: 'f', steps } as any)] }, '/api/flows/f/run'))).toEqual({ error: OWN[1] });
});

it.each(toolPlaces)('%s only names the failed model call of a tool that asks an agent', async (_place, visit) => {
  const text = await visit(() => inner().chat('hi'));
  expect(text).toContain(FAILED);
  expect(text).not.toMatch(/inside-7|html|fallbackModels/);
}, 30_000);

describe('an error that quotes a failed model call', () => {
  it('keeps its own words', () => {
    const cause = new LLMError('502 <html>inside</html>. Try again later.', { status: 502, errorCategory: 'overloaded' });
    expect(errorText(Object.assign(new Error(`Order 5 is open: ${cause.message}`), { cause }))).toBe(`Order 5 is open: ${FAILED}`);
  });

  it.each([
    ['Connection error: connect ECONNREFUSED 10.0.0.1:9. Check the network and the address http://inside:9/v1.', 'Connection error. Check the network.'],
    ['The connection to the model was lost (Connection error: read 10.0.0.1:9). Check the network and the address http://inside/v1.',
      'The connection to the model was lost (Connection error). Check the network.'],
    ['The connection to the model was lost (terminated). Check the network and the address http://inside/v1.', 'The connection to the model was lost (terminated). Check the network.'],
    ['404 No. Check the model name "m" and the address http://inside/v1. Bye', '404 No. Check the model name "m". Bye'],
    ['The server did not send an answer of a model but "<p>\ninside". Check the address http://inside/v1.', 'The server did not send an answer of a model.'],
  ])('as text only, it says nothing of the address: %s', (output, shown) => {
    expect(toolErrorText({ output: `Saved 3. ${output}` })).toBe(`Saved 3. ${shown}`);
  });
});
