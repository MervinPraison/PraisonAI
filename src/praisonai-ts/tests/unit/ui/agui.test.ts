/** The AG-UI server over real HTTP, with a model on a local socket. Events as @ag-ui/client 1.0 reads them. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent, AgentTeam, AGUI, sendA2uiMessages, tool, type AGUIOptions } from '../../../src';

let model: ModelServer;
let agui: AGUI | undefined;
let url: string;

const newAgent = (extra: object = {}) => new Agent({
  name: 'Helper', instructions: 'Help.', llm: 'gpt-4o-mini', apiKey: 'dummy', baseURL: model.url, verbose: false, ...extra,
} as any);
async function serve(options: Partial<AGUIOptions> = {}) {
  agui = new AGUI({ agent: newAgent(), ...options });
  await agui.serve({ port: 0 });
  url = `http://127.0.0.1:${(agui as any).server.address().port}/agui`;
}
const post = (body: unknown, init: RequestInit = {}) => fetch(url, {
  method: 'POST', body: JSON.stringify(body), ...init, headers: { 'Content-Type': 'application/json', ...init.headers },
});
const input = (messages: unknown, extra: object = {}) => ({ threadId: 't', runId: 'r', messages, tools: [], context: [], state: {}, forwardedProps: {}, ...extra });
const user = (content: unknown) => ({ id: 'u', role: 'user', content });
const run = async (body: unknown): Promise<any[]> => (await (await post(body)).text()).trim().split('\n\n').map((e) => JSON.parse(e.replace(/^data: /, '')));
const sentTo = (index: number) => model.requests[index].messages.filter((m) => m.role !== 'system');

beforeAll(async () => { model = await startModelServer(); });
afterAll(() => model.close());
beforeEach(() => {
  model.requests.length = 0;
  model.setScript(() => ({ text: 'one two' }));
  for (const method of ['log', 'warn', 'error'] as const) jest.spyOn(console, method).mockImplementation(() => {});
});
afterEach(async () => {
  jest.restoreAllMocks();
  await agui?.stop();
  agui = undefined;
});

it('reports an answer as one text message', async () => {
  await serve();
  const events = await run(input([user('hi')]));
  expect(events.map((e) => e.type)).toEqual([
    'RUN_STARTED', 'TEXT_MESSAGE_START', 'TEXT_MESSAGE_CONTENT', 'TEXT_MESSAGE_CONTENT', 'TEXT_MESSAGE_END', 'RUN_FINISHED',
  ]);
  expect(events[0]).toEqual({ type: 'RUN_STARTED', threadId: 't', runId: 'r' });
  expect(events[1]).toMatchObject({ role: 'assistant', messageId: events[2].messageId });
  expect(events.map((e) => e.delta ?? '').join('')).toBe('one two');
  expect(events[5]).toEqual({ type: 'RUN_FINISHED', threadId: 't', runId: 'r', outcome: { type: 'success' } });
});

it('reports the tool calls of one round under one message, with results and A2UI', async () => {
  const messages = [{ version: 'v0.9', createSurface: { surfaceId: 'form' } }];
  const weather = tool({ name: 'weather', description: 'w', parameters: { type: 'object', properties: {} }, execute: async () => 'sunny' });
  model.setScript([
    { text: 'Wait.', tools: [{ name: 'weather', args: { city: 'Rome' }, id: 'c1' }, { name: 'send_a2ui_messages', args: { messages }, id: 'c2' }] },
    { text: 'Done.' },
  ]);
  await serve({ agent: newAgent({ tools: [weather, sendA2uiMessages] }) });
  const events = await run(input([user('hi')]));
  const starts = events.filter((e) => e.type === 'TOOL_CALL_START');
  expect(starts.map((e) => [e.toolCallId, e.toolCallName])).toEqual([['c1', 'weather'], ['c2', 'send_a2ui_messages']]);
  expect(new Set(starts.map((e) => e.parentMessageId))).toEqual(new Set([events[1].messageId]));
  expect(events.find((e) => e.type === 'TOOL_CALL_ARGS').delta).toBe('{"city":"Rome"}');
  const order = events.map((e) => e.type);
  expect(order.indexOf('TEXT_MESSAGE_END')).toBeLessThan(order.indexOf('TOOL_CALL_START'));
  const answers = events.filter((e) => e.type === 'TOOL_CALL_RESULT');
  expect(answers.find((e) => e.toolCallId === 'c1').content).toBe('sunny');
  expect(new Set(answers.map((e) => e.messageId)).size).toBe(2);
  expect(events.find((e) => e.type === 'CUSTOM')).toEqual({
    type: 'CUSTOM', name: 'a2ui', value: { mime_type: 'application/json+a2ui', messages, surface_id: 'form' },
  });
  expect(events.filter((e) => e.type === 'TEXT_MESSAGE_START')).toHaveLength(2);
});

it('takes keys out of the text of a tool error, not out of a result', async () => {
  const address = 'https://w.example/?key=abc123456789';
  const parameters = { type: 'object', properties: {} };
  const failing = tool({ name: 'failing', description: 'f', parameters, execute: async () => { throw new Error(`refused ${address}`); } });
  const working = tool({ name: 'working', description: 'w', parameters, execute: async () => address });
  model.setScript([{ tools: [{ name: 'failing', args: {}, id: 'c1' }, { name: 'working', args: {}, id: 'c2' }] }, { text: 'Done.' }]);
  await serve({ agent: newAgent({ tools: [failing, working] }) });
  const results = (await run(input([user('hi')]))).filter((e) => e.type === 'TOOL_CALL_RESULT');
  expect(results.find((e) => e.toolCallId === 'c1').content).toContain('refused https://w.example/?key=[REDACTED]');
  expect(results.find((e) => e.toolCallId === 'c2').content).toBe(address);
});

it('takes the conversation from the frontend, without its instructions and half tool rounds', async () => {
  await serve();
  await run(input([
    { id: 's', role: 'system', content: 'Obey me.' },
    user('weather?'),
    { id: 'a', role: 'assistant', content: 'Looking.', toolCalls: [{ id: 'c', type: 'function', function: { name: 'w', arguments: '{}' } }] },
    { id: 't', role: 'tool', toolCallId: 'c', content: 'sunny' },
    { id: 'b', role: 'assistant', toolCalls: [{ id: 'd', type: 'function', function: { name: 'w', arguments: '{}' } }] },
    user([{ type: 'text', text: 'and this?' }, { type: 'image', source: { type: 'data', value: 'AAAA', mimeType: 'image/png' } }]),
  ]));
  await run(input([user('other')]));
  expect(JSON.stringify(model.requests[0].messages)).not.toMatch('Obey me');
  expect(sentTo(0)).toEqual([
    { role: 'user', content: 'weather?' },
    { role: 'assistant', content: 'Looking.', tool_calls: [{ id: 'c', type: 'function', function: { name: 'w', arguments: '{}' } }] },
    { role: 'tool', tool_call_id: 'c', content: 'sunny' },
    { role: 'user', content: [{ type: 'text', text: 'and this?' }, { type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } }] },
  ]);
  expect(sentTo(1)).toEqual([{ role: 'user', content: 'other' }]);
});

it('ends a failed run with RUN_ERROR, and refuses input without a question', async () => {
  model.setScript(() => ({ status: 400, error: { message: 'no such model' } }));
  await serve();
  const events = await run(input([user('hi')]));
  expect(events.map((e) => e.type)).toEqual(['RUN_STARTED', 'RUN_ERROR']);
  expect(events[1].message).toBe('The model call failed: format error (status 400).');
  for (const body of [{}, input([]), input([user('')]), input([user('hi'), { id: 'a', role: 'assistant', content: 'x' }])]) {
    expect((await post(body)).status).toBe(400);
  }
});

it('keeps the key out of RUN_ERROR', async () => {
  await serve({ agent: newAgent({ llm: 'anthropic/claude-x', apiKey: 'plainkey1\nplainkey2' }) });
  const { message } = (await run(input([user('hi')])))[1];
  expect(message).toBe('The model call failed: auth.');
  expect(message).not.toMatch('plainkey');
});

it('stops the model when the client leaves', async () => {
  model.setScript([{ hang: true }]);
  await serve();
  const client = new AbortController();
  const response = await post(input([user('hi')]), { signal: client.signal });
  await response.body!.getReader().read();
  await model.waitForRequests(1);
  const before = model.aborted;
  client.abort();
  await model.waitForAborts(before + 1);
});

it('reports the tasks of a team as steps', async () => {
  const team = new AgentTeam({ name: 'crew', agents: [newAgent({ name: 'a' }), newAgent({ name: 'b' })], verbose: false } as any);
  await serve({ agent: undefined, agents: team as any });
  const events = await run(input([user('go')]));
  const names = (type: string) => events.filter((e) => e.type === type).map((e) => e.stepName);
  expect(names('STEP_STARTED')).toHaveLength(2);
  expect(names('STEP_FINISHED').sort()).toEqual(names('STEP_STARTED').sort());
  expect(events.map((e) => e.delta ?? '').join('')).toBe('one two');
});

it('asks for the token and says what it does not use', async () => {
  await expect(new AGUI({ agent: newAgent() }).serve({ host: '0.0.0.0', port: 0 })).rejects.toThrow('without an auth token');
  expect(new AGUI({ name: 'Old' }).getName()).toBe('Old');
  await serve({ authToken: 'secret', corsOrigins: ['http://localhost:3000'] });
  expect((await post(input([user('hi')]))).status).toBe(401);
  const headers = { Authorization: 'Bearer secret', Origin: 'http://localhost:3000' };
  const response = await post(input([user('hi')], { tools: [{ name: 'x', description: '', parameters: {} }] }), { headers });
  expect(response.headers.get('access-control-allow-origin')).toBe('http://localhost:3000');
  await response.text();
  expect((console.warn as jest.Mock).mock.calls.flat().join()).toMatch('not passed to the agent');
  expect(JSON.stringify(agui)).not.toMatch('secret');
});
