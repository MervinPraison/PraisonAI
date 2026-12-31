/** The same handler in real http, Express, Hono, Fastify and Nest-style servers, with a model on a local socket. */
import * as http from 'http';
import { inspect } from 'node:util';
import type { AddressInfo } from 'net';
import { createOpenAI } from '@ai-sdk/openai';
import { MockLanguageModelV3, convertArrayToReadableStream } from 'ai/test';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent, AgentTeam } from '../../../src';
import {
  createExpressHandler, createFastifyHandler, createHonoHandler, createHttpHandler, createNestHandler, createPagesHandler,
  createRouteHandler, streamText, type ServerHandlerConfig,
} from '../../../src/ai';

let model: ModelServer;
let stop: (() => Promise<unknown>) | undefined;

beforeAll(async () => { model = await startModelServer(); });
afterAll(() => model.close());
beforeEach(() => {
  model.requests.length = 0;
  model.setScript(() => ({ text: 'one two three' }));
  jest.spyOn(console, 'error').mockImplementation(() => {});
});
/** Each one would end a server's process. */
const unhandled: unknown[] = [];
const note = (reason: unknown) => { unhandled.push(reason); };
beforeAll(() => { process.on('unhandledRejection', note); });
afterAll(() => { process.off('unhandledRejection', note); });
afterEach(async () => {
  await new Promise(setImmediate);
  expect(unhandled.splice(0)).toEqual([]);
  jest.restoreAllMocks();
  await stop?.();
  stop = undefined;
});

const listen = (server: http.Server) => new Promise<string>((resolve) => {
  server.listen(0, '127.0.0.1', () => resolve(`http://127.0.0.1:${(server.address() as AddressInfo).port}/chat`));
  stop = () => new Promise((done) => { server.close(done); server.closeAllConnections(); });
});

async function express(make: (app: any) => any, parser = true) {
  const lib = require('express');
  const app = lib();
  if (parser) app.use(lib.json());
  app.all('/chat', make(app));
  return listen(http.createServer(app));
}

/** Starts a server of each kind and gives the address of its `/chat`. */
const servers: Record<string, (config: ServerHandlerConfig) => Promise<string>> = {
  http: (config) => listen(http.createServer(createHttpHandler(config).handle)),
  express: (config) => express(() => createExpressHandler(config)),
  'express without express.json()': (config) => express(() => createExpressHandler(config), false),
  nest: (config) => express(() => (req: any, res: any) => createNestHandler(config)(req.body, res)),
  hono: async (config) => {
    const { Hono } = require('hono');
    const app = new Hono();
    app.all('/chat', createHonoHandler(config));
    return listen(require('@hono/node-server').createAdaptorServer({ fetch: app.fetch }));
  },
  fastify: async (config) => {
    const app = require('fastify')({ forceCloseConnections: true });
    app.route({ method: ['POST', 'OPTIONS'], url: '/chat', handler: createFastifyHandler(config) });
    stop = () => app.close();
    return `${await app.listen({ port: 0, host: '127.0.0.1' })}/chat`;
  },
};
const names = Object.keys(servers);
const post = (url: string, body: unknown = { message: 'hi' }, init: RequestInit = {}) => fetch(url, {
  method: 'POST', body: typeof body === 'string' ? body : JSON.stringify(body), ...init,
  headers: { 'Content-Type': 'application/json', ...init.headers },
});
const events = (text: string) => text.trim().split('\n\n').map((e) => e.replace(/^data: /, '')).map((e) => (e === '[DONE]' ? e : JSON.parse(e)));
const newAgent = () => new Agent({ instructions: 'Help.', llm: 'gpt-4o-mini', apiKey: 'dummy', baseURL: model.url, verbose: false });
const streams = async (input: any, { signal }: { signal: AbortSignal }) => ({ textStream: newAgent().stream(input.message, { signal }) });
/** As in the docs of the handlers. */
const viaStreamText = ({ passSignal = false, own }: { passSignal?: boolean; own?: any } = {}) =>
  async (input: any, request?: { signal: AbortSignal }) => streamText({
    model: own ?? createOpenAI({ apiKey: 'dummy', baseURL: model.url }).chat('gpt-4o-mini'),
    prompt: input.message, maxRetries: 0, ...(passSignal && { abortSignal: request?.signal }),
  });
/** Its server sends an error event after half an answer. */
const failsHalfway = () => new MockLanguageModelV3({
  doStream: async () => ({
    stream: convertArrayToReadableStream<any>([
      { type: 'stream-start', warnings: [] }, { type: 'text-start', id: 't' }, { type: 'text-delta', id: 't', delta: 'half' },
      { type: 'error', error: { type: 'server_error', message: 'fell over' } },
    ]),
  }),
});

describe.each(names)('%s', (name) => {
  const start = (config: ServerHandlerConfig) => servers[name](config);

  it('answers as JSON', async () => {
    const url = await start({ handler: async (input) => ({ response: await newAgent().chat(input.message) }) });
    const response = await post(url);
    expect(response.headers.get('content-type')).toMatch('application/json');
    expect(await response.json()).toEqual({ response: 'one two three' });
  });

  it('streams a textStream without being told to, and collects it with streaming: false', async () => {
    const response = await post(await start({ handler: streams }));
    expect(response.headers.get('content-type')).toMatch('text/event-stream');
    const sent = events(await response.text());
    expect(sent.pop()).toBe('[DONE]');
    expect(sent.length).toBeGreaterThan(1);
    expect(sent.map((e) => e.text).join('')).toBe('one two three');
    await stop!();
    expect(await (await post(await start({ handler: streams, streaming: false }))).json()).toEqual({ text: 'one two three' });
  });

  it('reports an error in the middle of a stream and stays up', async () => {
    const url = await start({ handler: async () => ({ textStream: (async function* () { yield 'a'; throw new Error('lost'); })() }) });
    expect(events(await (await post(url)).text())).toEqual([{ text: 'a' }, { error: 'lost' }]);
    expect((await post(url)).status).toBe(200);
  });

  it('streams what agent.stream() gives, and collects it with streaming: false', async () => {
    const handler = async (input: any, { signal }: { signal: AbortSignal }) => newAgent().stream(input.message, { signal });
    const sent = events(await (await post(await start({ handler }))).text());
    expect(sent.pop()).toBe('[DONE]');
    expect(sent.length).toBeGreaterThan(1);
    expect(sent.map((e) => e.text).join('')).toBe('one two three');
    await stop!();
    expect(await (await post(await start({ handler, streaming: false }))).json()).toEqual({ text: 'one two three' });
  });

  it('says so when the model of a streamText() answer refuses or fails, and leaves no promise that ends the process', async () => {
    const url = await start({ handler: viaStreamText() });
    model.setScript([{ status: 401, error: { message: 'bad key' } }, { text: 'fine' }]);
    expect(events(await (await post(url)).text())).toEqual([{ error: 'The model call failed: auth (status 401).' }]);
    const next = events(await (await post(url)).text());
    expect([next.map((e) => e.text ?? '').join(''), next.pop()]).toEqual(['fine', '[DONE]']);
    await stop!();
    const halfway = await post(await start({ handler: viaStreamText({ own: failsHalfway() }) }));
    expect(events(await halfway.text())).toEqual([{ text: 'half' }, { error: 'fell over' }]);
    await stop!();
    model.setScript([{ status: 401, error: { message: 'bad key' } }]);
    const whole = await post(await start({ handler: viaStreamText(), streaming: false }));
    expect([whole.status, await whole.json()]).toEqual([500, { error: 'The model call failed: auth (status 401).' }]);
  });

  it.each([true, false])('stops the model of a streamText() answer when the client leaves (signal passed on: %s)', async (passSignal) => {
    model.setScript([{ chunks: (async function* () { yield 'a'; await new Promise(() => {}); })() }]);
    const before = model.aborted;
    const client = new AbortController();
    const response = await post(await start({ handler: viaStreamText({ passSignal }) }), undefined, { signal: client.signal });
    await response.body!.getReader().read();
    client.abort();
    await model.waitForAborts(before + 1);
    await new Promise((resolve) => setTimeout(resolve, 20));
  });

  it('answers 500 for a failed handler, or what onError sends', async () => {
    const handler = async () => { throw Object.assign(new Error('no'), { status: 401 }); };
    const response = await post(await start({ handler }));
    expect([response.status, await response.json()]).toEqual([500, { error: 'no' }]);
    await stop!();
    const own = await start({
      handler,
      onError: (error, _req, res) => {
        if (name === 'hono') return res.json({ own: error.message }, 418);
        if (name === 'fastify') return res.status(418).send({ own: error.message });
        res.writeHead(418, { 'Content-Type': 'application/json' });
        return res.end(JSON.stringify({ own: error.message }));
      },
    });
    const custom = await post(own);
    expect([custom.status, await custom.json()]).toEqual([418, { own: 'no' }]);
  });

  it('stops the model when the client leaves', async () => {
    let release!: () => void;
    const held = new Promise<void>((resolve) => { release = resolve; });
    model.setScript([{ chunks: (async function* () { yield 'a'; await held; yield 'b'; })() }]);
    const before = model.aborted;
    const client = new AbortController();
    const response = await post(await start({ handler: streams }), undefined, { signal: client.signal });
    const { value } = await response.body!.getReader().read();
    expect(new TextDecoder().decode(value)).toBe('data: {"text":"a"}\n\n');
    client.abort();
    await model.waitForAborts(before + 1);
    release();
  });

  it('says that the model call failed, and why in the log, without the key or the password in the URL', async () => {
    const failing = (settings: object) => async (input: any) => ({
      text: await new Agent({ instructions: 'Help.', llm: 'anthropic/claude-x', verbose: false, ...settings } as any).chat(input.message),
    });
    const settings = [
      { apiKey: 'plainkey1\nplainkey2', baseURL: model.url },
      { apiKey: 'plainkey1', baseURL: model.url.replace('//', '//user:plainkey2@') },
    ];
    for (const [i, reason] of ['is an invalid header value', 'URL that includes credentials'].entries()) {
      const response = await post(await start({ handler: failing(settings[i]) }));
      const { error } = await response.json() as { error: string };
      expect([response.status, error]).toEqual([500, expect.stringMatching(/^The model call failed(: auth)?\.$/)]);
      const log = inspect((console.error as jest.Mock).mock.calls, { depth: 9 });
      expect(log).toContain(reason);
      expect(log).not.toMatch('plainkey');
      await stop!();
    }
  });

  it('sends CORS headers for the origin that asks, also on a stream', async () => {
    const url = await start({ handler: streams, cors: { origin: ['https://a.example', 'https://b.example'], credentials: true } });
    const headers = { Origin: 'https://b.example' };
    const answers = [await fetch(url, { method: 'OPTIONS', headers }), await post(url, undefined, { headers })];
    for (const response of answers) {
      expect(response.headers.get('access-control-allow-origin')).toBe('https://b.example');
      expect(response.headers.get('access-control-allow-credentials')).toBe('true');
      await response.text();
    }
    expect(answers.map((r) => r.status)).toEqual([204, 200]);
    const other = await post(url, undefined, { headers: { Origin: 'https://evil.example' } });
    expect(other.headers.get('access-control-allow-origin')).toBeNull();
    await other.text();
  });

  it('answers 400 for a body that is not JSON', async () => {
    const response = await post(await start({ handler: streams }), '{"message": ');
    expect(response.status).toBe(400);
  });
});

it('keeps the process when a handler passes on only parts of a streamText() answer that fails', async () => {
  model.setScript(() => ({ status: 401, error: { message: 'bad key' } }));
  const handler = async (input: any) => {
    const { text, usage, textStream } = await viaStreamText()(input);
    return { text, usage, textStream };
  };
  expect(await (await post(await servers.http({ handler }))).text()).toBe('data: [DONE]\n\n');
});

it.each(['http', 'express without express.json()'])('%s: answers 413 for a body that is too long', async (name) => {
  const url = await servers[name]({ handler: streams });
  for (const megabytes of [11, 40]) {
    const response = await post(url, JSON.stringify({ message: 'x'.repeat(megabytes * 1024 * 1024) }));
    expect([response.status, await response.json()]).toEqual([413, { error: expect.stringContaining('exceeds') }]);
  }
  expect((await post(url)).status).toBe(200);
});

it('hono: stops the model when the runtime only cancels the answer', async () => {
  model.setScript([{ chunks: (async function* () { yield 'a'; await new Promise(() => {}); })() }]);
  const app = new (require('hono').Hono)();
  app.post('/chat', createHonoHandler({ handler: streams }));
  const before = model.aborted;
  const response: Response = await app.request('/chat', { method: 'POST', body: '{"message":"hi"}' });
  const reader = response.body!.getReader();
  await reader.read();
  void reader.read();
  await reader.cancel();
  await model.waitForAborts(before + 1);
});

describe('Next.js handlers', () => {
  const handler = async () => ({ textStream: (async function* () { yield 'a'; throw new Error('lost'); })() });
  const cors = { origin: ['https://a.example', 'https://b.example'] };
  /** `res` as the pages router gives it: a Node response with status() and json(). */
  const pages = (config: Parameters<typeof createPagesHandler>[0]) => listen(http.createServer((req, res) => {
    let text = '';
    req.on('data', (part) => { text += part; });
    req.on('end', () => {
      const next = Object.assign(res, {
        status: (code: number) => { res.statusCode = code; return next; },
        json: (body: unknown) => { res.setHeader('Content-Type', 'application/json'); res.end(JSON.stringify(body)); },
      });
      void createPagesHandler(config)(Object.assign(req, { body: text && JSON.parse(text) }), next);
    });
  }));

  it('reports an error in the middle of a stream, in both routers', async () => {
    const route = createRouteHandler({ handler, cors });
    const headers = { Origin: 'https://b.example', 'Content-Type': 'application/json' };
    const response = await route(new Request('http://localhost/api/chat', { method: 'POST', body: '{}', headers }));
    expect(response.headers.get('access-control-allow-origin')).toBe('https://b.example');
    expect(events(await response.text())).toEqual([{ text: 'a' }, { error: 'lost' }]);
    const url = await pages({ handler, cors });
    const page = await post(url, {}, { headers });
    expect(page.headers.get('access-control-allow-origin')).toBe('https://b.example');
    expect(events(await page.text())).toEqual([{ text: 'a' }, { error: 'lost' }]);
  });

  it('streams what agent.stream() gives, and says why a streamText() answer failed, in both routers', async () => {
    const ask = async (config: Parameters<typeof createPagesHandler>[0]) => [
      await createRouteHandler(config)(new Request('http://localhost/', { method: 'POST', body: '{"message":"hi"}' })),
      await post(await pages(config)),
    ];
    const agentStream = async (input: any) => newAgent().stream(input.message);
    for (const response of await ask({ handler: agentStream })) {
      expect(events(await response.text()).map((e) => e.text ?? '').join('')).toBe('one two three');
    }
    await stop!();
    for (const response of await ask({ handler: agentStream, streaming: false })) expect(await response.json()).toEqual({ text: 'one two three' });
    await stop!();
    model.setScript(() => ({ status: 401, error: { message: 'bad key' } }));
    for (const response of await ask({ handler: viaStreamText() })) expect(events(await response.text())).toEqual([{ error: 'The model call failed: auth (status 401).' }]);
  });

  it('stops the agent when the visitor leaves before a JSON answer, in both routers', async () => {
    const log = jest.spyOn(console, 'error').mockImplementation(() => {});
    const seen: AbortSignal[] = [];
    const handler = (input: any, context?: { signal: AbortSignal }) => {
      seen.push(context!.signal);
      return newAgent().chat(input.message, { signal: context!.signal });
    };
    const team = () => new AgentTeam({ agents: [newAgent()], verbose: false });
    for (const config of [{ agent: newAgent() }, { agent: team }, { handler }]) {
      for (const router of ['app', 'pages']) {
        model.setScript([{ chunks: (async function* () { await new Promise(() => {}); })() }]);
        const { aborted, requests: { length } } = model;
        const visitor = new AbortController();
        const init = { method: 'POST', body: '{"message":"hi"}', signal: visitor.signal };
        const answer = router === 'app'
          ? createRouteHandler(config)(new Request('http://localhost/', init))
          : fetch(await pages(config), { ...init, headers: { 'Content-Type': 'application/json' } }).catch((error) => error.name);
        await model.waitForRequests(length + 1);
        visitor.abort();
        await answer;
        await model.waitForAborts(aborted + 1);
        expect(model.requests).toHaveLength(length + 1);
        if (router === 'pages') await stop!();
      }
    }
    expect(seen.map(({ aborted }) => aborted)).toEqual([true, true]);
    expect(log).not.toHaveBeenCalled();
  });

  describe('maxDuration', () => {
    const hang = () => model.setScript([{ chunks: (async function* () { yield 'a'; await new Promise(() => {}); })() }]);
    const body = { message: 'hi' };
    const both = (config: Parameters<typeof createPagesHandler>[0]) => [
      ['app', (async () => createRouteHandler(config)(new Request('http://localhost/', { method: 'POST', body: JSON.stringify(body) })))],
      ['pages', async () => post(await pages(config), body)],
    ] as Array<[string, () => Promise<Response>]>;

    it('answers 504 and stops the agent, in both routers', async () => {
      for (const [, ask] of both({ agent: newAgent(), maxDuration: 0.1 })) {
        hang();
        const before = model.aborted;
        const response = await ask();
        expect([response.status, await response.json()]).toEqual([504, { error: 'No answer within 0.1 seconds' }]);
        await model.waitForAborts(before + 1);
      }
      await stop!();
      const handler = () => new Promise<never>(() => {});
      for (const [, ask] of both({ handler, maxDuration: 0.1 })) expect((await ask()).status).toBe(504);
    });

    it.each([true, 'ui-message'] as const)('ends a stream that has begun with an error (streaming: %s)', async (streaming) => {
      for (const [, ask] of both({ agent: newAgent(), maxDuration: 0.3, streaming })) {
        hang();
        const before = model.aborted;
        const text = await (await ask()).text();
        expect(text).toMatch(/"(content|delta)":"a"/);
        expect(text).toMatch(streaming === true ? 'No answer within 0.3 seconds' : '"type":"error"');
        await model.waitForAborts(before + 1);
      }
    });

    it('leaves an answer in time alone', async () => {
      for (const [, ask] of both({ agent: newAgent(), maxDuration: 20 })) expect(await (await ask()).json()).toMatchObject({ text: 'one two three' });
    });
  });

  it('answers a preflight request, and 400 for a body that is not JSON', async () => {
    const route = createRouteHandler({ handler, cors });
    const asked = await route(new Request('http://localhost/', { method: 'OPTIONS', headers: { Origin: 'https://a.example' } }));
    expect([asked.status, asked.headers.get('access-control-allow-origin')]).toEqual([204, 'https://a.example']);
    expect((await route(new Request('http://localhost/', { method: 'POST', body: '{' }))).status).toBe(400);
  });

  it.each<{ sites: string | string[] }>([{ sites: 'https://a.example' }, { sites: ['https://a.example', 'https://b.example'] }])(
    'takes $sites as the sites that may call', async ({ sites }) => {
      const init = { method: 'OPTIONS', headers: { Origin: 'https://a.example' } };
      const url = await servers.http({ handler, cors: sites });
      for (const answer of [await createRouteHandler({ handler, cors: sites })(new Request('http://localhost/', init)), await fetch(url, init)]) {
        expect(answer.headers.get('access-control-allow-origin')).toBe('https://a.example');
      }
    });
});
