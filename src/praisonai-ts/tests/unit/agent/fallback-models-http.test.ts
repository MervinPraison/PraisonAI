/** `llm: { model, fallbackModels }` against a server where some models are down. */
import { startModelServer, type ModelServer, type ScriptedReply } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';
import { Logger } from '../../../src/utils/logger';

let server: ModelServer;
let warned: jest.SpyInstance;
beforeAll(async () => { server = await startModelServer(); });
afterAll(() => server.close());
beforeEach(() => {
  server.requests.length = 0;
  warned = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
});
afterEach(() => jest.restoreAllMocks());

const DOWN: ScriptedReply = { status: 503, headers: { 'x-should-retry': 'false' } };
const script = (replies: Record<string, ScriptedReply>) => server.setScript((r) => replies[r.body.model] ?? { text: `from ${r.body.model}` });
const make = (config: object = {}, llm: object = {}) => new Agent({
  instructions: 'x', verbose: false, stream: false, apiKey: 'main-key', baseURL: server.url,
  llm: { model: 'main', fallbackModels: ['second', 'third'], ...llm }, ...config,
} as any);
const asked = () => server.requests.map((r) => r.body.model);

it.each([false, true])('asks the next model when one is down (stream: %s)', async (stream) => {
  script({ main: DOWN, second: { status: 404 } });
  const agent = make({ stream });
  await expect(agent.chat('q', { seed: 5 })).resolves.toBe('from third');
  expect(asked()).toEqual(['main', 'second', 'third']);
  expect(server.requests[2].body.seed).toBe(5);
  expect(warned.mock.calls.join()).toMatch(/main is not available .*Trying second/);
  expect(agent.lastStopReason).toBe('completed');

  // The next turn starts with the agent's own model, and remembers this one.
  script({});
  await expect(agent.chat('again')).resolves.toBe('from main');
  expect(server.requests[3].messages.map((m) => m.content)).toEqual(['q', 'from third', 'again'].reduce((all, m) => [...all, m], [expect.stringContaining('x')] as unknown[]));
});

it('retries a model before it leaves it', async () => {
  let failures = 0;
  server.setScript((r) => (r.body.model === 'main' && failures++ < 9 ? { status: 503, headers: { 'retry-after-ms': '1' } } : { text: 'ok' }));
  await make().chat('q');
  expect(asked()).toEqual(['main', 'main', 'main', 'second']);
});

it('does not ask another model about a request that is wrong, a bad key or an empty account', async () => {
  for (const reply of [{ status: 400 }, { status: 401 }, { status: 429, error: { code: 'insufficient_quota' } }]) {
    server.requests.length = 0;
    script({ main: reply });
    await expect(make().chat('q')).rejects.toThrow();
    expect(asked()).toEqual(['main']);
  }
});

it('fails with the last error when every model is down', async () => {
  script({ main: DOWN, second: DOWN, third: { ...DOWN, error: { message: 'third is down' } } });
  await expect(make().chat('q')).rejects.toThrow('third is down');
});

it('continues after the tools that already ran', async () => {
  let runs = 0;
  server.setScript((r, i) => (i === 0 ? { tools: [{ name: 'pay' }] } : r.body.model === 'main' ? DOWN : { text: 'paid' }));
  const agent = make({ tools: [function pay() { runs++; return 'receipt'; }] });
  await expect(agent.chat('pay')).resolves.toBe('paid');
  expect(runs).toBe(1);
  expect(server.requests[2].toolMessages).toHaveLength(1);
});

it('does not give the key and the address to another provider', async () => {
  process.env.ANTHROPIC_API_KEY = 'claude-key';
  process.env.ANTHROPIC_BASE_URL = server.origin;
  try {
    script({ main: DOWN });
    await expect(make({}, { fallbackModels: ['anthropic/claude-haiku-5-5'] }).chat('q')).resolves.toBe('from claude-haiku-5-5');
    expect(server.requests[1].headers['x-api-key']).toBe('claude-key');
    expect(JSON.stringify(server.requests[1].headers)).not.toContain('main-key');
  } finally {
    delete process.env.ANTHROPIC_API_KEY;
    delete process.env.ANTHROPIC_BASE_URL;
  }
});

it('keeps turns that run at the same time apart', async () => {
  let first = true;
  server.setScript((r) => {
    if (r.body.model !== 'main' || !first) return { text: `from ${r.body.model}` };
    first = false;
    return DOWN;
  });
  const agent = make();
  await expect(agent.chat('one')).resolves.toBe('from second');
  await expect(Promise.all([agent.chat('two'), agent.chat('three')])).resolves.toEqual(['from main', 'from main']);
  expect((agent as any).llm).toBe('main');
});

describe('a failure that the server reports inside a stream', () => {
  /** An answer of `events`, for `main`; every other model answers as usual. */
  const inStream = (...events: object[]): typeof fetch => async (url, init) => (JSON.parse(String(init?.body)).model !== 'main' ? fetch(url, init)
    : (mainAsked++, new Response(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''), { headers: { 'content-type': 'text/event-stream', 'retry-after-ms': '1' } })));
  const text = (content: string) => ({ choices: [{ index: 0, delta: { content }, finish_reason: null }] });
  const streaming = (send: typeof fetch, config: object = {}) => make({ stream: true, fetch: send, ...config });
  let mainAsked = 0;
  beforeEach(() => { mainAsked = 0; script({}); });

  it.each([
    { message: 'The server is overloaded', code: 503 },
    { message: 'Slow down', code: 429 },
    { message: 'Slow down', type: 'requests', code: 'rate_limit_exceeded' },
    { message: 'The server had an error', type: 'server_error', code: null },
  ])('moves on to the next model: %j', async (error) => {
    await expect(streaming(inStream({ error })).chat('q')).resolves.toBe('from second');
    expect([mainAsked, ...asked()]).toEqual([1, 'second']);
  });

  it('is tried again first when `retry` is set', async () => {
    const retry = { maxRetries: 2, baseDelay: 0.001, maxDelay: 0.01 };
    await expect(streaming(inStream({ error: { message: 'busy', code: 503 } }), { retry }).chat('q')).resolves.toBe('from second');
    expect(mainAsked).toBe(3);
  });

  it('is thrown once text was shown, and when another try would not help', async () => {
    const shown: string[] = [];
    const agent = streaming(inStream(text('Hel'), text('lo'), { error: { message: 'The server is overloaded', code: 503 } }), { retry: { maxRetries: 2, baseDelay: 0.001 } });
    await expect((async () => { for await (const piece of agent.stream('q')) shown.push(piece); })()).rejects.toMatchObject({ status: 503, partialText: 'Hello' });
    expect(shown).toEqual(['Hel', 'lo']);
    await expect(streaming(inStream({ error: { message: 'No credit', code: 'insufficient_quota', type: 'insufficient_quota' } })).chat('q')).rejects.toMatchObject({ errorCategory: 'billing' });
    await expect(streaming(inStream({ error: { message: 'Bad field', code: 400 } })).chat('q')).rejects.toThrow('Bad field');
    expect([mainAsked, ...asked()]).toEqual([3]);
  });

  it('moves on in the Responses API too, when the model has only begun to think', async () => {
    const thinking = { type: 'response.output_item.added', output_index: 0, item: { type: 'reasoning', id: 'r' } };
    const failed = { type: 'response.failed', response: { error: { code: 'server_error', message: 'busy' } } };
    await expect(make({ stream: true, fetch: inStream(thinking, failed) }, { api: 'responses' }).chat('q')).resolves.toBe('from second');
  });
});

it('says what to do about a whole answer to a request for a stream', async () => {
  const whole = async () => new Response(JSON.stringify({ choices: [{ message: { content: 'hi' }, finish_reason: 'stop' }] }), { headers: { 'content-type': 'application/json' } });
  await expect(make({ stream: true, fetch: whole }).chat('q')).rejects.toThrow('Set stream: false');
});
