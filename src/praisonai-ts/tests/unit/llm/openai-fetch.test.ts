/**
 * Our requests go out with `fetch`, not through the `openai` package. Programs
 * must not notice: every case here runs through both, against one real server,
 * and has to send the same request and end the same way.
 */
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import OpenAI from 'openai';
import { OpenAIFetchClient, type OpenAIFetchOptions } from '../../../src/llm/openai-fetch';
import { createChat } from '../../../src/llm/chat-request';
import { BaseLLM } from '../../../src/llm';
import { alarm, sleep, until } from '../../helpers/wait';

jest.unmock('openai');

type Handler = (req: http.IncomingMessage, res: http.ServerResponse) => unknown;

const json = (body: unknown, status = 200, headers = {}): Handler => (_req, res) => {
  res.writeHead(status, { 'content-type': 'application/json', 'x-request-id': 'req_1', ...headers });
  res.end(typeof body === 'string' ? body : JSON.stringify(body));
};
const fail = (status: number, error: unknown, headers = {}) => json({ error }, status, headers);
/** Sends the parts one by one; a number waits, 0 only until the last part is on its way, `null` breaks the connection. */
const events = (...parts: Array<string | Buffer | number | null>): Handler => async (_req, res) => {
  res.writeHead(200, { 'content-type': 'text/event-stream' });
  for (const part of parts) {
    if (part === null) return res.destroy();
    if (part === 0) await new Promise(setImmediate);
    else if (typeof part === 'number') await sleep(part);
    else res.write(part);
  }
  res.end();
};
const chunk = (content: string, finish_reason: string | null = null) =>
  `data: ${JSON.stringify({ choices: [{ index: 0, delta: { content }, finish_reason }] })}`;
const DONE = 'data: [DONE]\n\n';
const slowly = Array.from({ length: 50 }, (_, i) => [`${chunk(`${i}`)}\n\n`, 10]).flat();
const inBytes = (text: string) => [...Buffer.from(text)].flatMap((byte) => [Buffer.from([byte]), 0]);

let handler: Handler;
let last: any;
const server = http.createServer(async (req, res) => {
  const seen: any = { method: req.method, url: req.url, headers: req.headers, body: '' };
  last = seen;
  res.on('close', () => { seen.dropped = !res.writableEnded; });
  for await (const part of req) seen.body += part;
  handler(req, res);
});
let baseURL: string;
beforeAll(async () => {
  await new Promise<void>((done) => server.listen(0, '127.0.0.1', done));
  baseURL = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`;
});
afterAll(() => new Promise((done) => { server.close(done); server.closeAllConnections(); }));

const describeError = (error: any) => ({
  kind: error.constructor.name, isAPIError: error instanceof OpenAI.APIError, message: error.message, status: error.status,
  code: error.code, param: error.param, type: error.type, error: error.error, requestID: error.requestID,
  cause: error.cause && `${error.cause.message}: ${error.cause.cause?.code}`,
});

interface Case {
  answer?: Handler;
  client?: OpenAIFetchOptions;
  request?: object;
  stream?: boolean;
  /** When to abort: before the request, when the server has it, or while the answer is being read. */
  abort?: 'before' | 'asked' | 'reading';
  /** Stop reading after this many chunks. */
  leave?: number;
}

async function outcome(Client: any, test: Case, whenAsked?: () => unknown): Promise<any> {
  last = undefined;
  const controller = new AbortController();
  handler = (req, res) => {
    whenAsked?.();
    if (test.abort === 'asked') controller.abort();
    return test.answer?.(req, res);
  };
  const result: any = {};
  try {
    const client = new Client({ apiKey: 'k', baseURL, maxRetries: 0, ...test.client });
    if (test.abort === 'before') controller.abort();
    const params = { model: 'm', messages: [{ role: 'user', content: 'é' }], left_out: undefined, ...(test.stream && { stream: true }) };
    const answer = await client.chat.completions.create(params, { ...test.request, ...(test.abort !== undefined && { signal: controller.signal }) });
    if (test.stream) {
      result.chunks = [];
      for await (const each of answer) {
        if (result.chunks.push(each) === test.leave) break;
        if (test.abort === 'reading') controller.abort();
      }
      // How far it came before the abort is a matter of time.
      if (test.abort) result.chunks = 'some';
    } else Object.assign(result, { answer, requestID: answer?._request_id });
  } catch (error) {
    result.error = describeError(error);
  }
  if (last) await until(() => last.dropped !== undefined, 'the end of the request');
  if (last) {
    const headers = Object.entries(last.headers).filter(([name]) => name !== 'user-agent' && !name.startsWith('x-stainless'));
    result.request = { ...last, headers: Object.fromEntries(headers.sort()) };
  }
  return result;
}

const cases: Record<string, Case> = {
  'an answer': { answer: json({ choices: [{ message: { content: 'ok' } }] }) },
  'headers and query (Azure)': {
    answer: json({}), request: { headers: { 'X-Two': '2' } },
    client: { defaultHeaders: { Authorization: null, 'Api-Key': 'azure', 'x-two': '1' }, defaultQuery: { 'api-version': '2024-10-21' } },
  },
  'an async key': { answer: json({}), client: { apiKey: async () => 'fresh' } },
  'an async key that fails': { client: { apiKey: async () => { throw new Error('vault down'); } } },
  'an async key that is empty': { client: { apiKey: async () => '' } },
  'a base URL that is none': { client: { baseURL: 'nowhere' } },
  'a 400': { answer: fail(400, { message: 'bad', type: 'invalid_request_error', param: 'model', code: 'x' }) },
  ...Object.fromEntries([401, 403, 404, 409, 418, 422, 429, 500].map((status) => [`a ${status}`, { answer: fail(status, { message: 'no' }) }])),
  'an error without a body': { answer: json('', 503) },
  'an error page': { answer: (_req, res) => { res.writeHead(502).end('<h1>Bad gateway</h1>'); } },
  'an answer that is no JSON': { answer: (_req, res) => { res.end('hello'); } },
  'broken JSON': { answer: json('{"a":') },
  'a connection that breaks before the answer': { answer: (req) => req.socket.destroy() },
  'a connection that breaks inside the answer': { answer: async (_req, res) => { json('')(_req, Object.assign(res, { end: () => res.write('{"a"') }) as any); await sleep(10); res.destroy(); } },
  'a server that is not there': { client: { baseURL: 'http://127.0.0.1:1/v1' } },
  'a cancel before the request': { abort: 'before' },
  'a cancel before the answer': { abort: 'asked' },
  'a fetch that throws a string': { client: { fetch: async () => { throw 'native error'; } } },
  'a stream': { stream: true, answer: events(`${chunk('a')}\n\n${chunk('b', 'stop')}\n\n`, DONE) },
  'a stream byte by byte': { stream: true, answer: events(...inBytes(`${chunk('€ 😀')}\n\n${DONE}`)) },
  'a stream with CRLF, byte by byte': { stream: true, answer: events(...inBytes(`${chunk('a')}\r\n\r\n${chunk('b')}\r\n\r\n${DONE}`)) },
  'a stream with CR': { stream: true, answer: events(`${chunk('a')}\r\r`, 5, `${chunk('b')}\r\rdata: [DONE]\r\r`) },
  'comments, ids and event names': { stream: true, answer: events(`: PROCESSING\n\nid: 1\nevent: message\nretry: 5\n${chunk('a')}\n\n:\n\n`, DONE) },
  'data without a space, and in two lines': { stream: true, answer: events('data:{"a":1}\n\ndata: {"choices":\ndata: []}\n\n', DONE) },
  'text after [DONE]': { stream: true, answer: events(`${chunk('a')}\n\n${DONE}${chunk('late')}\n\n`) },
  'a usage chunk': { stream: true, answer: events(`${chunk('a', 'stop')}\n\ndata: {"choices":[],"usage":{"total_tokens":3}}\n\n`, DONE) },
  'an error inside a stream': { stream: true, answer: events(`${chunk('a')}\n\ndata: {"error":{"message":"bad token","code":"bad_token"}}\n\n`, 500) },
  'a stream that ends inside an event': { stream: true, answer: events(`${chunk('a')}\n\ndata: {"choi`) },
  'a stream that breaks': { stream: true, answer: events(`${chunk('a')}\n\n`, 10, null) },
  'an empty stream': { stream: true, answer: events() },
  'a refused stream': { stream: true, answer: fail(429, { message: 'slow down' }, { 'retry-after': '1' }) },
  'a stream left early': { stream: true, answer: events(...slowly), leave: 2 },
  'a cancelled stream': { stream: true, answer: events(...slowly), abort: 'reading' },
};

it.each(Object.entries(cases))('%s: the same as with the package', async (_name, test) => {
  const { error: said, ...expected } = await outcome(OpenAI, test);
  const { error, ...actual } = await outcome(OpenAIFetchClient, test);
  expect(actual).toEqual(expected);
  // Ours says what to do as well, and has the package's error as its cause.
  expect(error).toEqual(said && {
    ...said,
    message: expect.stringContaining(said.message.replace(/\.$/, '')),
    cause: said.cause ?? (/APIUserAbortError|OpenAIError/.test(said.kind) || !error.cause ? undefined : `${said.message}: undefined`),
  });
});

// The package lets the runtime quote the header, and with it the key.
it('a key that no header can hold is named, not quoted', async () => {
  const { error } = await outcome(OpenAIFetchClient, { client: { apiKey: 'secret\nkey' } });
  expect(error.message).toMatch(/"authorization" is an invalid header value.*line break/i);
  expect(error.message).not.toContain('secret');
});

// The package drops what such a server says; here it is the message.
it('an error in another shape names the reason', async () => {
  const { error } = await outcome(OpenAIFetchClient, { answer: json({ detail: 'nope' }, 400) }) as any;
  expect(error).toMatchObject({ kind: 'BadRequestError', status: 400, message: '400 {"detail":"nope"}' });
});

// Of the class it would have with that status, so that `isTransientError` and `instanceof` see what kind it is.
it.each([['server_error', 'InternalServerError', 500], [429, 'RateLimitError', 429]])('an error inside a stream that says it will pass has a status (%s)', async (code, kind, status) => {
  const { error, chunks } = await outcome(OpenAIFetchClient, { stream: true, answer: events(`${chunk('a')}\n\n`, `data: ${JSON.stringify({ error: { message: 'busy', code } })}\n\n`, 500) }) as any;
  expect(error).toMatchObject({ kind, isAPIError: true, status, code, error: { message: 'busy', code } });
  expect(chunks).toHaveLength(1);
});

// Not compared: the package tells a timeout by `instanceof Error`, which jest's sandbox breaks.
it.each([{ client: { timeout: 40 } }, { request: { timeout: 40 } }])('gives up after a timeout (%j)', async (test) => {
  const time = alarm(40);
  const { error, request } = await outcome(OpenAIFetchClient, test, () => time.ring()).finally(time.restore);
  expect(error).toMatchObject({ kind: 'APIConnectionTimeoutError', isAPIError: true, message: expect.stringMatching(/^Request timed out\..*raise the timeout/) });
  expect(request.dropped).toBe(true);
});

it('closes the connection of a stream that is left early or cancelled', async () => {
  for (const test of [cases['a stream left early'], cases['a cancelled stream']]) {
    expect((await outcome(OpenAIFetchClient, test)).request.dropped).toBe(true);
  }
});

it('reads the organisation, the project and the base URL from the environment', async () => {
  const saved = process.env;
  process.env = { ...saved, OPENAI_ORG_ID: 'org_1 ', OPENAI_PROJECT_ID: 'proj_1', OPENAI_BASE_URL: ` ${baseURL}/` };
  try {
    const { request } = await outcome(OpenAIFetchClient, { answer: json({}), client: { baseURL: undefined } });
    expect(request).toMatchObject({ url: '/v1/chat/completions', headers: { 'openai-organization': 'org_1', 'openai-project': 'proj_1' } });
  } finally {
    process.env = saved;
  }
});

it('uses one connection for answers and finished streams, and leaves nothing on a shared signal', async () => {
  const { signal } = new AbortController();
  const add = jest.spyOn(signal, 'addEventListener');
  const remove = jest.spyOn(signal, 'removeEventListener');
  const ports = new Set<number>();
  // Its own server: the other tests left connections behind.
  const fresh = http.createServer((req, res) => { ports.add(req.socket.remotePort!); req.resume().on('end', () => handler(req, res)); });
  await new Promise<void>((done) => fresh.listen(0, '127.0.0.1', done));
  const client = new OpenAIFetchClient({ apiKey: 'k', baseURL: `http://127.0.0.1:${(fresh.address() as AddressInfo).port}/v1` });
  for (const stream of [false, true, false, true]) {
    handler = stream ? events(`${chunk('a', 'stop')}\n\n`, DONE) : json({ choices: [] });
    const answer: any = await createChat(client, { model: 'm', messages: [], stream } as any, { signal });
    if (stream) for await (const _ of answer);
    await sleep(50); // the connection is free once the client has seen the end of the answer
  }
  await new Promise((done) => { fresh.close(done); fresh.closeAllConnections(); });
  expect(ports.size).toBe(1);
  expect(add).toHaveBeenCalledTimes(4);
  expect(remove).toHaveBeenCalledTimes(4);
});

it('leaves the key out of an error, also when the server quotes it', async () => {
  const key = 'k-0123456789';
  for (const answer of [
    ((req, res) => fail(401, { message: `wrong: ${req.headers.authorization}` })(req, res)) as Handler,
    ((req, res) => { res.writeHead(400); res.end(`<p>${req.headers.authorization}</p>`); }) as Handler,
  ]) {
    handler = answer;
    const error: any = await createChat(new OpenAIFetchClient({ apiKey: key, baseURL, maxRetries: 0 } as any), { model: 'm', messages: [] } as any).catch((e: Error) => e);
    expect(error.message).toContain('Bearer [REDACTED]');
    expect(`${error.message} ${error.stack} ${JSON.stringify(error)}`).not.toContain(key);
  }
});

it('BaseLLM sends through a package client that you asked for or supply', async () => {
  handler = json({ choices: [{ message: { content: 'ok' } }] });
  const agents: string[] = [];
  const ask = async (llm: BaseLLM) => { await llm.generate('hi'); agents.push(last.headers['user-agent']); };
  const llm = new BaseLLM({ model: 'm', apiKey: 'k', baseURL });
  await ask(llm);
  expect(await llm.getClient()).toBeInstanceOf(OpenAI);
  await ask(llm);
  class Own extends BaseLLM {
    async getClient() { return new OpenAI({ apiKey: 'own', baseURL }); }
  }
  await ask(new Own({ model: 'm' }));
  expect(last.headers.authorization).toBe('Bearer own');
  expect(agents).toEqual(['praisonai-js', expect.stringMatching(/^OpenAI/), expect.stringMatching(/^OpenAI/)]);
});
