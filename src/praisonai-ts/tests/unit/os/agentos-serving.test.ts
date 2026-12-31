/** AgentOS over real HTTP, with a model on a local socket: streaming, teams, flows, CORS, errors. */
import http from 'http';
import { startModelServer, type ModelServer, type RecordedRequest } from '../../helpers/http-model-server';
import { Agent, AgentFlow, AgentOS, AgentTeam, Loop, pause } from '../../../src';
import { Logger } from '../../../src/utils/logger';

let model: ModelServer;
let os: AgentOS | undefined;
let base: string;

const said = (request: RecordedRequest) => request.messages.filter((m) => m.role !== 'system').map((m) => String(m.content));
const newAgent = (extra: object = {}) =>
  new Agent({ name: 'helper', instructions: 'Help.', llm: 'gpt-4o-mini', apiKey: 'dummy', baseURL: model.url, verbose: false, ...extra } as any);

async function serve(options: ConstructorParameters<typeof AgentOS>[0]) {
  os = new AgentOS({ ...options, config: { port: 0, ...options?.config } });
  await os.serve();
  base = `http://127.0.0.1:${(os as any)._server.address().port}`;
}
const post = (path: string, body: unknown, init: RequestInit = {}) => fetch(base + path, {
  method: 'POST',
  body: typeof body === 'string' ? body : JSON.stringify(body),
  ...init,
  headers: { 'Content-Type': 'application/json', ...init.headers },
});
const frames = (text: string) => text.trim().split('\n\n').map((frame) => JSON.parse(frame.replace(/^data: /, '')));

beforeAll(async () => { model = await startModelServer(); });
afterAll(() => model.close());
beforeEach(() => {
  model.requests.length = 0;
  model.setScript((request) => ({ text: `re: ${said(request).pop()}` }));
  for (const method of ['log', 'warn', 'error'] as const) jest.spyOn(console, method).mockImplementation(() => {});
});
afterEach(async () => {
  jest.restoreAllMocks();
  await os?.stop();
  os = undefined;
});

it('does not say that it runs when the port is in use', async () => {
  await serve({ agents: [newAgent()] });
  const second = new AgentOS({ agents: [newAgent()], config: { port: Number(new URL(base).port) } });
  const log = jest.spyOn(console, 'log').mockClear();
  await expect(second.serve()).rejects.toThrow('EADDRINUSE');
  expect(log).not.toHaveBeenCalled();
});

describe('POST /api/chat/stream', () => {
  it('sends the answer in pieces and remembers the conversation', async () => {
    await serve({ agents: [newAgent()] });
    const response = await post('/api/chat/stream', { message: 'one two', session_id: 's1' });
    expect(response.headers.get('content-type')).toMatch('text/event-stream');
    const events = frames(await response.text());
    expect(events.length).toBeGreaterThan(2);
    expect(events.pop()).toEqual({ done: true });
    expect(events.map((e) => e.delta).join('')).toBe('re: one two');

    await (await post('/api/chat', { message: 'three', session_id: 's1' })).json();
    expect(said(model.requests[1])).toEqual(['one two', 're: one two', 'three']);

    const saved: any = await (await fetch(`${base}/api/sessions/s1?limit=2`)).json();
    expect(saved.session_id).toBe('s1');
    expect(saved.messages.map((m: any) => m.content)).toEqual(['three', 're: three']);
    expect((await fetch(`${base}/api/sessions/other`)).status).toBe(404);
  });

  it('delivers the first piece before the model is done, and stops the model when the client leaves', async () => {
    let release!: () => void;
    const held = new Promise<void>((resolve) => { release = resolve; });
    model.setScript([{ chunks: (async function* () { yield 'first'; await held; yield 'second'; })() }]);
    await serve({ agents: [newAgent()] });
    const client = new AbortController();
    const before = model.aborted;
    const response = await post('/api/chat/stream', { message: 'go' }, { signal: client.signal });
    const { value } = await response.body!.getReader().read();
    expect(new TextDecoder().decode(value)).toBe('data: {"delta":"first"}\n\n');
    client.abort();
    await model.waitForAborts(before + 1);
    release();
  });

  it('ends with an error frame when the model fails, and validates like /api/chat', async () => {
    model.setScript(() => ({ status: 400, error: { message: 'no such model' } }));
    await serve({ agents: [newAgent()] });
    const events = frames(await (await post('/api/chat/stream', { message: 'x' })).text());
    expect(events).toHaveLength(1);
    expect(events[0].error).toBe('The model call failed: format error (status 400).');
    expect((await post('/api/chat/stream', {})).status).toBe(400);
    expect((await post('/api/chat/stream', { message: 'x', agent_name: 'nobody' })).status).toBe(404);
  });

  it('sends one response frame for an object that only has chat()', async () => {
    await serve({ agents: [{ name: 'plain', chat: async (m: string) => `plain ${m}` }] });
    expect(frames(await (await post('/api/chat/stream', { message: 'x' })).text())).toEqual([{ response: 'plain x' }, { done: true }]);
  });
});

describe('a caller that leaves', () => {
  /** The model holds its first answer back; the caller leaves meanwhile. Only the later answers come at once. */
  async function leave(path: string, body: object = {}) {
    let release!: () => void;
    const held = new Promise<void>((resolve) => { release = resolve; });
    let asked = 0;
    model.setScript(() => (asked++ === 0 ? { text: 'late', waitFor: held } : { text: 'next' }));
    const client = new AbortController();
    const { aborted } = model;
    const { length } = model.requests;
    const answer = post(path, { message: 'go', ...body }, { signal: client.signal }).catch((error) => error.name);
    await model.waitForRequests(length + 1);
    client.abort();
    expect(await answer).toBe('AbortError');
    await model.waitForAborts(aborted + 1);
    release();
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(model.requests).toHaveLength(length + 1);
    expect(console.error).not.toHaveBeenCalled();
  }

  it('stops an agent, a team and a flow', async () => {
    const team = new AgentTeam({ name: 'news', agents: [newAgent({ name: 'a' }), newAgent({ name: 'b' })], verbose: false } as any);
    const flow = new AgentFlow({ name: 'story', steps: [newAgent({ name: 'c' }), newAgent({ name: 'd' })] });
    await serve({ agents: [newAgent()], teams: [team], flows: [flow] });
    for (const path of ['/api/chat', '/api/teams/news/run', '/api/flows/story/run']) await leave(path);
  });

  it('can go on with the session', async () => {
    await serve({ agents: [newAgent()] });
    await leave('/api/chat', { session_id: 's1' });
    expect(await (await post('/api/chat', { message: 'again', session_id: 's1' })).json()).toMatchObject({ response: 'next' });
    expect(said(model.requests.at(-1)!).pop()).toBe('again');
  });
});

describe('teams and flows', () => {
  it('runs a team and a flow by name; no visitor sees another one\'s run', async () => {
    const writer = newAgent({ name: 'writer' });
    const team = new AgentTeam({ name: 'news', agents: [newAgent({ name: 'a' }), newAgent({ name: 'b' })], verbose: false } as any);
    const flow = new AgentFlow({ name: 'story', steps: [writer] });
    await serve({ teams: [team], flows: [flow] });

    expect((await (await fetch(`${base}/api/teams`)).json() as any).teams[0].name).toBe('news');
    const ran = await post('/api/teams/news/run', { message: 'rain', session_id: 'v1' });
    expect(ran.status).toBe(200);
    const body: any = await ran.json();
    expect(body).toMatchObject({ team: 'news', session_id: 'v1' });
    expect(body.result).toMatch(/^re: /);
    expect(JSON.stringify(model.requests[0].messages)).toMatch('rain');

    model.requests.length = 0;
    const [one, two]: any[] = await Promise.all(['first', 'second'].map(async (message) => (await post('/api/flows/story/run', { message })).json()));
    expect(one).toMatchObject({ flow: 'story', result: 're: first' });
    expect(two.result).toBe('re: second');
    const third: any = await (await post('/api/flows/story/run', { message: 'third' })).json();
    expect(third.result).toBe('re: third');
    expect(model.requests.map(said)).toEqual(expect.arrayContaining([['first'], ['second'], ['third']]));
    expect(writer.getHistory()).toEqual([]);

    expect((await post('/api/flows/none/run', { message: 'x' })).status).toBe(404);
    expect((await post('/api/teams/none/run', { message: 'x' })).status).toBe(404);
    expect((await post('/api/teams/news/run', {})).status).toBe(400);
  });

  it('a flow that waits says what it asks, also when an item before it failed', async () => {
    const send = (_: unknown, { metadata }: any) => { if (metadata.item === 'a') throw new Error('no'); return 'sent'; };
    await serve({ flows: [new AgentFlow({
      name: 'mail', cache: true, variables: { items: ['a', 'b'] },
      steps: [new Loop([send], { over: 'items', continueOnError: true }), pause({ name: 'check', message: 'Go on?' })],
    })] });
    const response = await post('/api/flows/mail/run', { message: 'x' });
    expect([response.status, await response.json()]).toEqual([200, {
      flow: 'mail', result: '', paused: { step: 'check', message: 'Go on?', id: expect.any(String) },
    }]);
  });

  it('a pause that one session answered is asked of another one', async () => {
    const flow = new AgentFlow({ name: 'pay', cache: true, steps: [pause({ name: 'check', message: 'Pay?' }), () => 'paid'] });
    await serve({ flows: [flow] });
    const run = async (session_id: string) => (await post('/api/flows/pay/run', { message: 'x', session_id })).json() as Promise<any>;
    expect((await run('a')).paused).toMatchObject({ step: 'check' });
    await flow.answer('yes', 'x', { variables: { session_id: 'a' } });
    expect(await run('a')).toMatchObject({ result: 'paid' });
    expect((await run('b')).paused).toMatchObject({ step: 'check' });
  });

  it('answers 500 when a run fails', async () => {
    model.setScript(() => ({ status: 400, error: { message: 'broken' } }));
    await serve({
      teams: [new AgentTeam({ name: 't', agents: [newAgent()], verbose: false } as any)],
      flows: [new AgentFlow({ name: 'f', steps: [newAgent()] })],
    });
    for (const path of ['/api/teams/t/run', '/api/flows/f/run']) {
      const response = await post(path, { message: 'x' });
      expect([path, response.status]).toEqual([path, 500]);
      expect((await response.json() as any).error).toBe('The model call failed: format error (status 400).');
    }
  });
});

describe('the web server', () => {
  it('describes itself at /openapi.json and /docs, behind the key', async () => {
    await serve({ name: 'A <b>', agents: [newAgent()], config: { apiKey: 'k' } });
    for (const path of ['/openapi.json', '/docs', '/api/sessions/s', '/api/agents']) expect((await fetch(base + path)).status).toBe(401);
    for (const path of ['/api/chat/stream', '/api/teams/t/run', '/api/flows/f/run']) expect((await post(path, { message: 'x' })).status).toBe(401);
    const headers = { Authorization: 'Bearer k' };
    const api: any = await (await fetch(`${base}/openapi.json`, { headers })).json();
    expect(Object.keys(api.paths)).toContain('/api/chat/stream');
    const routes = (os!.getApp()._router ?? os!.getApp().router).stack.filter((l: any) => l.route)
      .map((l: any) => l.route.path.replace(/:sessionId/, '{session_id}').replace(/:(\w+)/, '{$1}'));
    expect(routes.filter((r: string) => !['/openapi.json', '/docs'].includes(r)).sort()).toEqual(Object.keys(api.paths).sort());
    const page = await (await fetch(`${base}/docs`, { headers })).text();
    expect(page).toMatch('<title>A &#60;b&#62;</title>');
    expect(JSON.stringify(os)).not.toMatch('"k"');
    expect(os!.config.apiKey).toBe('k');
  });

  it.each(['/docs', '/help/api/'])('shows the endpoints at %s when it is mounted under a path', async (docsUrl) => {
    const mounted = new AgentOS({ agents: [newAgent()], config: { docsUrl } });
    const app = require('express')();
    app.use('/ai', mounted.getApp());
    const server = http.createServer(app);
    await new Promise<void>((resolve) => { server.listen(0, '127.0.0.1', resolve); });
    try {
      const page = `http://127.0.0.1:${(server.address() as any).port}/ai${docsUrl}`;
      const [, link] = /SwaggerUIBundle\({ url: "([^"]+)"/.exec(await (await fetch(page)).text())!;
      const description = new URL(link, page);
      const api: any = await (await fetch(description)).json();
      const agents = new URL(`.${Object.keys(api.paths).find((path) => path.endsWith('/agents'))}`, new URL(api.servers[0].url, description));
      expect(await (await fetch(agents)).json()).toMatchObject({ agents: [{ name: 'helper' }] });
    } finally {
      server.closeAllConnections();
      await new Promise((resolve) => server.close(resolve));
    }
  });

  it('keeps the key out of its error answers', async () => {
    await serve({ agents: [newAgent({ llm: 'anthropic/claude-x', apiKey: 'plainkey1\nplainkey2' })] });
    for (const path of ['/api/chat', '/api/chat/stream']) {
      const text = await (await post(path, { message: 'x' })).text();
      expect(text).toMatch('The model call failed: auth.');
      expect(text).not.toMatch('plainkey');
    }
  });

  it('takes debug as logLevel debug, unless logLevel says otherwise', async () => {
    const before = (Logger as any)._level;
    const ask = async (config: object) => {
      (console.log as jest.Mock).mockClear();
      Logger.setLevel('info');
      await serve({ agents: [newAgent({ verbose: true })], config });
      await (await post('/api/chat', { message: 'x' })).text();
      await os!.stop();
      return (console.log as jest.Mock).mock.calls.flat().join('\n');
    };
    try {
      expect(await ask({ debug: true })).toMatch('[DEBUG]');
      expect(await ask({ debug: true, logLevel: 'info' })).not.toMatch('DEBUG');
    } finally {
      (Logger as any)._level = before;
    }
  });

  it('honours logLevel', async () => {
    const before = (Logger as any)._level;
    const printed = (method: 'log' | 'warn') => (console[method] as jest.Mock).mock.calls.flat().join('\n');
    try {
      await serve({ agents: [newAgent({ verbose: true })], config: { logLevel: 'debug' } });
      await (await post('/api/chat', { message: 'x' })).text();
      expect(printed('log')).toMatch('running at');
      expect(printed('log')).toMatch('[DEBUG]');
      await os!.stop();
      Logger.setLevel('info');
      const agent = newAgent({ verbose: true });
      (console.log as jest.Mock).mockClear();
      await serve({ agents: [agent], config: { logLevel: 'error', workers: 2 } });
      expect(printed('log')).toBe('');
      await (await post('/api/chat', { message: 'x' })).text();
      expect(printed('log')).not.toMatch('DEBUG');
      expect(printed('warn')).toBe('');
    } finally {
      (Logger as any)._level = before;
    }
  });

  it.each([
    ['the default, a local page', {}, 'http://localhost:3000', 'http://localhost:3000'],
    ['the default, another site', {}, 'https://evil.example', null],
    ['the default with a key', { apiKey: 'k' }, 'https://site.example', '*'],
    ['every site', { corsOrigins: ['*'] }, 'https://site.example', '*'],
    ['a list, on it', { corsOrigins: ['https://a.example', 'https://b.example'] }, 'https://b.example', 'https://b.example'],
    ['a list, not on it', { corsOrigins: ['https://a.example', 'https://b.example'] }, 'https://evil.example', null],
  ])('CORS: %s', async (_name, config, origin, allowed) => {
    await serve({ agents: [newAgent()], config });
    const response = await fetch(`${base}/api/chat`, { method: 'OPTIONS', headers: { Origin: origin, 'Access-Control-Request-Method': 'POST' } });
    expect(response.headers.get('access-control-allow-origin')).toBe(allowed);
    expect(response.headers.get('access-control-allow-credentials')).toBe(allowed && allowed !== '*' ? 'true' : null);
  });

  it('answers bad input as JSON and takes long messages', async () => {
    await serve({ agents: [newAgent()] });
    const bad = await post('/api/chat', '{"message": ');
    expect(bad.status).toBe(400);
    expect(bad.headers.get('content-type')).toMatch('application/json');
    expect(JSON.stringify(await bad.json())).not.toMatch('node_modules');
    expect((await post('/api/chat', { message: 'x'.repeat(300_000) })).status).toBe(200);
  });

  it('honours a timeout that was set', async () => {
    model.setScript([{ hang: true }, { hang: true }]);
    await serve({ agents: [newAgent()], config: { timeout: 0.05 } });
    expect((await post('/api/chat', { message: 'x' })).status).toBe(504);
    expect(frames(await (await post('/api/chat/stream', { message: 'x' })).text())[0].error).toMatch('0.05 seconds');
  });

  it('says that reload and workers do nothing', async () => {
    await serve({ agents: [newAgent()], config: { workers: 4, reload: true } });
    const warnings = (console.warn as jest.Mock).mock.calls.flat().join('\n');
    expect(warnings).toMatch('workers');
    expect(warnings).toMatch('reload');
  });
});

it('stop() waits for the answer under way, and not for its connection to time out', async () => {
  let release!: () => void;
  const held = new Promise<void>((resolve) => { release = resolve; });
  model.setScript([{ chunks: (async function* () { await held; yield 'done'; })() }]);
  await serve({ agents: [newAgent()] });
  // A connection may stay idle for longer than this test may take, so that stop() ends is the proof.
  (os as any)._server.keepAliveTimeout = 600_000;
  // This client keeps its connection for a next request until the server closes it. fetch may close it first.
  const agent = new http.Agent({ keepAlive: true });
  const answer = new Promise<string>((resolve, reject) => {
    const request = http.request(`${base}/api/chat/stream`, { method: 'POST', agent, headers: { 'Content-Type': 'application/json' } }, (response) => {
      let text = '';
      response.setEncoding('utf8').on('data', (part) => { text += part; }).on('end', () => resolve(text)).on('error', reject);
    });
    request.on('error', reject).end(JSON.stringify({ message: 'go' }));
  });
  await model.waitForRequests(1);
  const stopped = os!.stop();
  release();
  expect(frames(await answer)[0]).toEqual({ delta: 'done' });
  await stopped;
  agent.destroy();
});
