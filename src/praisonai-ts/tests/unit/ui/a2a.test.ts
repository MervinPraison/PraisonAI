/** The A2A server over real HTTP, with a model on a local socket. Wire forms as @a2a-js/sdk 1.3 and 0.3 read them. */
import http from 'http';
import { inspect } from 'util';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { A2A, Agent, AgentTeam, AGUI, createRouteHandler, sendA2uiMessages, type A2AOptions } from '../../../src';

let model: ModelServer;
let a2a: A2A | undefined;

const said = (messages: any[]) => messages.filter((m) => m.role !== 'system').map((m) => m.content);
const newAgent = (extra: object = {}) => new Agent({
  name: 'Helper', role: 'Assistant', instructions: 'Help.', llm: 'gpt-4o-mini', apiKey: 'dummy', baseURL: model.url, verbose: false, ...extra,
} as any);

async function serve(options: Partial<A2AOptions> = {}) {
  a2a = new A2A({ agent: newAgent(), ...options });
  await a2a.serve({ port: 0 });
}
const send = (method: string, params: unknown, headers: Record<string, string> = {}) => fetch(a2a!.url, {
  method: 'POST',
  headers: { 'Content-Type': 'application/json', ...headers },
  body: JSON.stringify({ jsonrpc: '2.0', id: 7, method, params }),
});
const call = async (method: string, params: unknown = {}, headers?: Record<string, string>): Promise<any> => (await send(method, params, headers)).json();
const v1 = (text: string, extra: object = {}) => ({ message: { messageId: 'm1', role: 'ROLE_USER', parts: [{ text }], ...extra } });
const v03 = (text: string, extra: object = {}) => ({ message: { kind: 'message', messageId: 'm1', role: 'user', parts: [{ kind: 'text', text }], ...extra } });
const results = (text: string) => text.trim().split('\n\n').map((e) => JSON.parse(e.replace(/^data: /, ''))).map((e) => {
  expect([e.jsonrpc, e.id]).toEqual(['2.0', 7]);
  return e.result;
});

beforeAll(async () => { model = await startModelServer(); });
afterAll(() => model.close());
beforeEach(() => {
  model.requests.length = 0;
  model.setScript((request) => ({ text: `re: ${said(request.messages).pop()}` }));
  for (const method of ['log', 'error'] as const) jest.spyOn(console, method).mockImplementation(() => {});
});
afterEach(async () => {
  jest.restoreAllMocks();
  await a2a?.stop();
  a2a = undefined;
});

describe('the card', () => {
  it('describes the agent for 1.0 and 0.3 clients at both addresses', async () => {
    const weather = { type: 'function', function: { name: 'weather', description: 'Weather\nof a city', parameters: { type: 'object', properties: {} } } };
    await serve({ agent: newAgent({ tools: [weather] }), prefix: 'v1/' });
    const { origin } = new URL(a2a!.url);
    const cards = await Promise.all(['/.well-known/agent-card.json', '/.well-known/agent.json', '/v1/.well-known/agent-card.json']
      .map(async (path) => (await fetch(origin + path)).json()));
    expect(new Set(cards.map((card) => JSON.stringify(card))).size).toBe(1);
    expect(cards[0]).toMatchObject({
      name: 'Helper', description: 'Assistant', url: `${origin}/v1/a2a`, version: '1.0.0',
      supportedInterfaces: [
        { url: `${origin}/v1/a2a`, protocolBinding: 'JSONRPC', protocolVersion: '1.0' },
        { url: `${origin}/v1/a2a`, protocolBinding: 'JSONRPC', protocolVersion: '0.3' },
      ],
      protocolVersion: '0.3.0', preferredTransport: 'JSONRPC',
      capabilities: { streaming: true, pushNotifications: false },
      defaultInputModes: ['text/plain'], defaultOutputModes: ['text/plain'],
      skills: [{ id: 'weather', name: 'weather', description: 'Weather', tags: ['tool'] }],
    });
    expect(await (await fetch(`${origin}/v1/status`)).json()).toEqual({ status: 'ok', name: 'Helper', version: '1.0.0' });
  });

  it('can be made without an agent, as before', () => {
    const card = new A2A({ name: 'Card', description: 'D', url: 'http://x/a2a', skills: [{ id: 's', name: 'S' }] }).getAgentCard();
    expect(card).toMatchObject({ name: 'Card', description: 'D', url: 'http://x/a2a', version: '1.0.0', skills: [{ id: 's' }] });
  });
});

describe('who may call', () => {
  it('needs a token to listen on other machines', async () => {
    await expect(new A2A({ agent: newAgent() }).serve({ host: '0.0.0.0', port: 0 })).rejects.toThrow('without an auth token');
    await expect(new A2A({ name: 'x' }).serve({ port: 0 })).rejects.toThrow('needs an agent');
  });

  it('asks for the token on calls, not on the card, and keeps it out of the output', async () => {
    await serve({ authToken: 'secret' });
    const card: any = await (await fetch(new URL('/.well-known/agent-card.json', a2a!.url))).json();
    expect(card.securityRequirements).toEqual([{ schemes: { bearer: { list: [] } } }]);
    expect(card.security).toEqual([{ bearer: [] }]);
    const refused = await send('SendMessage', v1('x'));
    expect([refused.status, refused.headers.get('www-authenticate')]).toEqual([401, 'Bearer']);
    expect((await send('SendMessage', v1('x'), { Authorization: 'Bearer wrong' })).status).toBe(401);
    expect((await call('SendMessage', v1('x'), { Authorization: 'Bearer secret' })).result.task.status.state).toBe('TASK_STATE_COMPLETED');
    expect(JSON.stringify(a2a)).not.toMatch('secret');
    expect(model.requests).toHaveLength(1);
  });

  it('answers web pages only when their site is allowed, and never takes a form post', async () => {
    await serve({ corsOrigins: ['https://a.example'] });
    const asked = (origin: string) => fetch(a2a!.url, { method: 'OPTIONS', headers: { Origin: origin } });
    expect((await asked('https://a.example')).headers.get('access-control-allow-origin')).toBe('https://a.example');
    expect((await asked('https://evil.example')).headers.get('access-control-allow-origin')).not.toBe('https://evil.example');
    const form = await fetch(a2a!.url, { method: 'POST', body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'SendMessage', params: v1('x') }) });
    expect(form.status).toBe(415);
    expect(model.requests).toHaveLength(0);
  });
});

describe('messages', () => {
  it('answers 1.0 and continues the conversation of a contextId', async () => {
    await serve();
    const { result: { task } } = await call('SendMessage', v1('one'));
    expect(task).toMatchObject({
      status: { state: 'TASK_STATE_COMPLETED' },
      artifacts: [{ name: 'response', parts: [{ text: 're: one' }] }],
      history: [{ role: 'ROLE_USER', messageId: 'm1', taskId: task.id }, { role: 'ROLE_AGENT', parts: [{ text: 're: one' }] }],
    });
    await call('SendMessage', v1('two', { contextId: task.contextId }));
    await call('SendMessage', v1('three'));
    expect(model.requests.map((r) => said(r.messages))).toEqual([['one'], ['one', 're: one', 'two'], ['three']]);
    expect((await call('GetTask', { id: task.id, historyLength: 1 })).result.history).toHaveLength(1);
  });

  it('answers 0.3, also without `kind` as the Python client sends', async () => {
    await serve();
    const { result } = await call('message/send', { message: { messageId: 'p', role: 'user', parts: [{ text: 'one' }] } });
    expect(result).toMatchObject({
      kind: 'task', status: { state: 'completed' }, artifacts: [{ parts: [{ kind: 'text', text: 're: one' }] }],
      history: [{ kind: 'message', role: 'user' }, { kind: 'message', role: 'agent' }],
    });
    expect((await call('tasks/get', { id: result.id })).result.kind).toBe('task');
  });

  it('streams both versions; the pieces make up the answer', async () => {
    await serve();
    const one = results(await (await send('SendStreamingMessage', v1('a b'))).text());
    expect(Object.keys(one[0])).toEqual(['task']);
    const updates = one.slice(1, -1).map((e) => e.artifactUpdate);
    expect(updates.map((u) => u.artifact.parts[0].text).join('')).toBe('re: a b');
    expect(updates.map((u) => u.append)).toEqual([false, ...updates.slice(1).map(() => true)]);
    expect(updates.map((u) => u.lastChunk)).toEqual([...updates.slice(1).map(() => false), true]);
    expect(one[one.length - 1].statusUpdate.status.state).toBe('TASK_STATE_COMPLETED');

    const old = results(await (await send('message/stream', v03('a b'))).text());
    expect(old[0].kind).toBe('task');
    expect(old[1]).toMatchObject({ kind: 'artifact-update', artifact: { parts: [{ kind: 'text' }] } });
    expect(old[old.length - 1]).toMatchObject({ kind: 'status-update', status: { state: 'completed' }, final: true });
  });

  it('replaces what was said before a tool call, and passes on A2UI messages', async () => {
    const messages = [{ version: 'v0.9', createSurface: { surfaceId: 's' } }];
    model.setScript([{ text: 'Wait. ', tools: [{ name: 'send_a2ui_messages', args: { messages } }] }, { text: 'Done.' }]);
    await serve({ agent: newAgent({ tools: [sendA2uiMessages] }) });
    const sent = results(await (await send('SendStreamingMessage', v1('form'))).text()).flatMap((e) => (e.artifactUpdate ? [e.artifactUpdate] : []));
    expect(sent.find((u) => u.artifact.name === 'a2ui').artifact.parts)
      .toEqual([{ data: { messages }, metadata: { mimeType: 'application/json+a2ui' } }]);
    expect(sent[sent.length - 1]).toMatchObject({ append: false, lastChunk: true, artifact: { parts: [{ text: 'Done.' }] } });
  });

  it('shows pictures to the agent and never opens a file of this machine', async () => {
    await serve();
    await call('SendMessage', { message: { messageId: 'm', role: 'ROLE_USER', parts: [
      { text: 'look' }, { raw: 'AAAA', mediaType: 'image/png' }, { url: 'file:///etc/passwd', mediaType: 'image/png' },
      { url: '/etc/passwd', mediaType: 'image/png' }, { raw: Buffer.from('notes').toString('base64'), mediaType: 'text/plain', filename: 'n.txt' },
    ] } });
    expect(said(model.requests[0].messages)[0]).toEqual([
      { type: 'text', text: 'look\n[file: file:///etc/passwd]\n[file: /etc/passwd]\nn.txt:\nnotes' },
      { type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } },
    ]);
    const { error } = await call('SendMessage', { message: { role: 'ROLE_USER', parts: [{ raw: 'AAAA', mediaType: 'video/mp4' }] } });
    expect(error).toMatchObject({ code: -32005, data: [{ reason: 'CONTENT_TYPE_NOT_SUPPORTED' }] });
  });

  it('serves a team', async () => {
    await serve({ agent: undefined, agents: new AgentTeam({ agents: [newAgent(), newAgent({ name: 'Second' })], verbose: false } as any) as any });
    const { result } = await call('SendMessage', v1('go'));
    expect(result.task.status.state).toBe('TASK_STATE_COMPLETED');
    expect(result.task.artifacts[0].parts[0].text).toMatch(/^re: /);
  });
});

describe('tasks', () => {
  it('go on when the client leaves, can be followed again, and stop when cancelled', async () => {
    let release!: () => void;
    const held = new Promise<void>((resolve) => { release = resolve; });
    model.setScript([{ chunks: (async function* () { yield 'a'; await held; yield 'b'; })() }, { hang: true }]);
    await serve();
    const client = new AbortController();
    const first = await fetch(a2a!.url, {
      method: 'POST', signal: client.signal, headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jsonrpc: '2.0', id: 7, method: 'SendStreamingMessage', params: v1('x') }),
    });
    const { value } = await first.body!.getReader().read();
    const { id } = JSON.parse(new TextDecoder().decode(value).split('\n')[0].replace(/^data: /, '')).result.task;
    client.abort();
    const again = await send('SubscribeToTask', { id });
    release();
    expect(results(await again.text()).pop().statusUpdate.status.state).toBe('TASK_STATE_COMPLETED');
    expect((await call('GetTask', { id })).result.artifacts[0].parts).toEqual([{ text: 'ab' }]);
    expect((await call('SubscribeToTask', { id })).error.code).toBe(-32004);

    const { result: { task } } = await call('SendMessage', { ...v1('y'), configuration: { returnImmediately: true } });
    expect(['TASK_STATE_SUBMITTED', 'TASK_STATE_WORKING']).toContain(task.status.state);
    await model.waitForRequests(2);
    const before = model.aborted;
    expect((await call('CancelTask', { id: task.id })).result.status.state).toBe('TASK_STATE_CANCELED');
    await model.waitForAborts(before + 1);
    expect((await call('CancelTask', { id: task.id })).error).toMatchObject({ code: -32002, data: [{ reason: 'TASK_NOT_CANCELABLE' }] });
  });

  it('are cancelled by stop(), also in a server of your own', async () => {
    for (const mounted of [false, true]) {
      await serve();
      model.setScript([{ hang: true }]);
      const before = [model.requests.length, model.aborted];
      const { result: { task } } = mounted
        ? await (await a2a!.handle(new Request('http://localhost/a2a', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ jsonrpc: '2.0', id: 7, method: 'SendMessage', params: { ...v1('x'), configuration: { returnImmediately: true } } }),
        }))).json() as any
        : await call('SendMessage', { ...v1('x'), configuration: { returnImmediately: true } });
      await model.waitForRequests(before[0] + 1);
      await a2a!.stop();
      await model.waitForAborts(before[1] + 1);
      await a2a!.serve({ port: 0 });
      expect((await call('GetTask', { id: task.id })).result.status.state).toBe('TASK_STATE_CANCELED');
      await a2a!.stop();
    }
  });

  it('are forgotten, oldest first, when they hold too much', async () => {
    await serve({ agent: { name: 'Helper', chat: async () => 'ok' } });
    const ids: string[] = [];
    for (let i = 0; i < 12; i++) ids.push((await call('SendMessage', { ...v1('x'.repeat(9_000_000)), configuration: { historyLength: 0 } })).result.task.id);
    expect((await call('GetTask', { id: ids[0] })).error.code).toBe(-32001);
    expect((await call('GetTask', { id: ids[11], historyLength: 0 })).result.status.state).toBe('TASK_STATE_COMPLETED');
  });

  it('say why they failed', async () => {
    model.setScript(() => ({ status: 400, error: { message: 'no such model' } }));
    await serve();
    const { status } = (await call('SendMessage', v1('x'))).result.task;
    expect(status).toMatchObject({ state: 'TASK_STATE_FAILED', message: { role: 'ROLE_AGENT' } });
    expect(status.message.parts[0].text).toBe('The model call failed: format error (status 400).');
  });

  it('say why they failed without the key that the model server was sent', async () => {
    await serve({ agent: newAgent({ llm: 'anthropic/claude-x', apiKey: 'plainkey1\nplainkey2' }) });
    const { status } = (await call('SendMessage', v1('x'))).result.task;
    expect(status.message.parts[0].text).toBe('The model call failed: auth.');
    expect(JSON.stringify(status)).not.toMatch('plainkey');
  });

  it('are listed page by page, for one context unless there is a token', async () => {
    await serve();
    for (const text of ['1', '2', '3']) await call('SendMessage', v1(text, { contextId: 'c' }));
    expect((await call('ListTasks')).error).toMatchObject({ code: -32602 });
    const { result } = await call('ListTasks', { contextId: 'c', pageSize: 2 });
    expect(result).toMatchObject({ pageSize: 2, totalSize: 3, nextPageToken: '2' });
    expect(result.tasks.map((t: any) => t.history[0].parts[0].text)).toEqual(['3', '2']);
    expect(result.tasks[0].artifacts).toBeUndefined();
    const rest = (await call('ListTasks', { contextId: 'c', pageSize: 2, pageToken: '2', includeArtifacts: true })).result;
    expect([rest.nextPageToken, rest.tasks.length, rest.tasks[0].artifacts.length]).toEqual(['', 1, 1]);
    expect((await call('ListTasks', { contextId: 'c', status: 'TASK_STATE_FAILED' })).result.totalSize).toBe(0);
    await a2a!.stop();
    await serve({ authToken: 't', extendedAgentCardCallback: (card) => ({ ...card, description: 'More' }) });
    const headers = { Authorization: 'Bearer t' };
    expect((await call('ListTasks', {}, headers)).result.totalSize).toBe(0);
    expect((await call('GetExtendedAgentCard', {}, headers)).result.description).toBe('More');
  });
});

it('answers wrong calls with the errors of the specification', async () => {
  await serve();
  const raw = async (body: string) => (await (await fetch(a2a!.url, { method: 'POST', body, headers: { 'Content-Type': 'application/json' } })).json() as any).error.code;
  expect(await raw('{')).toBe(-32700);
  expect(await raw('[]')).toBe(-32600);
  const code = async (method: string, params?: unknown, headers?: Record<string, string>) => (await call(method, params, headers)).error?.code;
  expect(await code('constructor')).toBe(-32601);
  expect(await code('SendMessage', {})).toBe(-32602);
  expect(await code('SendMessage', { message: { parts: [] } })).toBe(-32602);
  expect(await code('SendMessage', v1('x', { taskId: 'none' }))).toBe(-32001);
  for (const configuration of [{ historyLength: -1 }, { historyLength: '2' }, { blocking: 'no' }, { returnImmediately: 1 }, 'x']) {
    expect(await code('SendMessage', { ...v1('x'), configuration })).toBe(-32602);
    expect(await code('SendStreamingMessage', { ...v1('x'), configuration })).toBe(-32602);
  }
  expect(await code('SendMessage', { ...v1('x'), metadata: [] })).toBe(-32602);
  expect(await code('SendMessage', v1('x', { contextId: 5 }))).toBe(-32602);
  expect(await code('ListTasks', { contextId: 'c', historyLength: -1 })).toBe(-32602);
  expect(await code('GetTask', { id: 'none' })).toBe(-32001);
  expect(await code('tasks/pushNotificationConfig/set', {})).toBe(-32003);
  expect(await code('GetExtendedAgentCard')).toBe(-32007);
  expect(await code('SendMessage', v1('x'), { 'A2A-Version': '2.0' })).toBe(-32009);
  await new Promise((resolve) => setTimeout(resolve, 50));
  expect(model.requests).toHaveLength(0);
});

it.each([['A2A', A2A], ['AGUI', AGUI]])('%s leaves the body of other requests to the routes behind it', async (_name, Kind) => {
  const app = require('express')();
  app.use(new Kind({ agent: newAgent() }).getRouter());
  // Whoever comes next may read the body later.
  app.use((_req: unknown, _res: unknown, next: () => void) => { setTimeout(next, 20); });
  app.use(require('express').json());
  app.post('/own', (req: any, res: any) => res.json(req.body));
  const server = http.createServer(app);
  await new Promise<void>((resolve) => { server.listen(0, '127.0.0.1', resolve); });
  try {
    const response = await fetch(`http://127.0.0.1:${(server.address() as any).port}/own`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{"mine":1}', signal: AbortSignal.timeout(20_000),
    });
    expect(await response.json()).toEqual({ mine: 1 });
  } finally {
    server.closeAllConnections();
    await new Promise((resolve) => server.close(resolve));
  }
});

it('mounts in an Express app and in a server that speaks web requests', async () => {
  const mounted = new A2A({ agent: newAgent(), prefix: '/agents' });
  const app = require('express')();
  app.use(require('express').json());
  app.use(mounted.getRouter());
  app.get('/own', (_req: unknown, res: any) => res.send('mine'));
  const server = http.createServer(app);
  await new Promise<void>((resolve) => { server.listen(0, '127.0.0.1', resolve); });
  try {
    const base = `http://127.0.0.1:${(server.address() as any).port}`;
    expect(await (await fetch(`${base}/own`)).text()).toBe('mine');
    const init = { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'SendMessage', params: v1('hi') }) };
    const direct = await mounted.handle(new Request('http://localhost/agents/a2a', init));
    for (const response of [await fetch(`${base}/agents/a2a`, init), direct]) {
      expect((await response.json() as any).result.task.artifacts[0].parts[0].text).toBe('re: hi');
    }
    expect((await mounted.handle(new Request('http://localhost/other'))).status).toBe(404);
  } finally {
    server.closeAllConnections();
    await new Promise((resolve) => server.close(resolve));
  }
});

it('leaves a key that the provider repeats out of the answer and of the log', async () => {
  const lines: string[] = [];
  for (const level of ['error', 'warn', 'log'] as const) jest.spyOn(console, level).mockImplementation((...args) => { lines.push(inspect(args, { depth: 9 })); });
  model.setScript(() => ({ status: 401, error: { message: 'Bad key sk-abcdefghijklmnop1234567890' } }));
  const post = (path: string, body: object) => new Request(`http://localhost${path}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const agent = () => newAgent({ verbose: true });
  const responses = [
    await new A2A({ agent: agent() }).handle(post('/a2a', { jsonrpc: '2.0', id: 1, method: 'message/send', params: v03('hi') })),
    await new AGUI({ agent: agent() }).handle(post('/agui', {
      threadId: 't', runId: 'r', messages: [{ id: '1', role: 'user', content: 'hi' }], tools: [], context: [], state: {}, forwardedProps: {},
    })),
    await createRouteHandler({ agent: agent() })(post('/api', { message: 'hi' })),
  ];
  const answers = await Promise.all(responses.map((response) => response.text()));
  for (const answer of answers.slice(0, 2)) expect(answer).toContain('The model call failed: auth (status 401).');
  const log = lines.join('\n');
  for (const part of ['A2A task failed', 'AG-UI run failed', 'Route handler error', 'Error in chat', '401 Bad key [REDACTED]', ' at ']) expect(log).toContain(part);
  expect(answers.join() + log).not.toContain('abcdefgh');
});
