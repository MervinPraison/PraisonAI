/**
 * The spending limit of the live tests (tests/live/spending.ts), against local
 * servers. The live tests themselves never run here.
 */
import { startModelServer, type ModelScript, type ModelServer } from '../helpers/http-model-server';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import config from '../../jest.config';
import { pricingOf } from '../../src/cli/features/model-prices';
import { withRetries } from '../../src/llm/retry';
import { cappedFetch, Ledger, MOST_PER_RUN, mostOf, NO_SUCH_MODEL, PROVIDERS, runBudget, type ProviderId } from '../live/spending';

const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'live-spending-'));
afterAll(() => fs.rmSync(folder, { recursive: true, force: true }));

let server: ModelServer;
let file: string;
let number = 0;
beforeEach(async () => {
  server = await startModelServer();
  file = path.join(folder, `${++number}.jsonl`);
});
afterEach(() => server.close());
const serve = (script: ModelScript) => server.setScript(script);

/** Sends what is meant for a provider to the local server. */
const toServer: typeof fetch = (input, init) => {
  const { pathname, search } = new URL(String(input));
  return fetch(`${server.origin}${pathname}${search}`, init);
};
const capped = (budget = MOST_PER_RUN) => {
  const ledger = new Ledger(file, budget);
  return { ledger, send: cappedFetch(toServer, { ledger, test: () => 'a test' }) };
};

type Way = 'openai' | 'responses' | 'anthropic' | 'google';
const WAYS: Way[] = ['openai', 'responses', 'anthropic', 'google'];
const providerOf = (way: Way): ProviderId => (way === 'responses' ? 'openai' : way);

/** A request as the clients of the package send it. */
function request(way: Way, { stream = false, limit = 100, model = PROVIDERS[providerOf(way)].model, more = {} } = {}): [string, RequestInit] {
  const messages = [{ role: 'user', content: 'Hello' }];
  const host = `https://${PROVIDERS[providerOf(way)].host}`;
  const [url, body]: [string, object] = {
    openai: [`${host}/v1/chat/completions`, { model, messages, max_completion_tokens: limit, stream, ...(stream ? { stream_options: { include_usage: true } } : {}) }],
    responses: [`${host}/v1/responses`, { model, input: messages, max_output_tokens: limit, stream }],
    anthropic: [`${host}/v1/messages`, { model, messages, max_tokens: limit, stream }],
    google: [`${host}/v1beta/models/${model}:${stream ? 'streamGenerateContent?alt=sse' : 'generateContent'}`,
      { contents: [{ role: 'user', parts: [{ text: 'Hello' }] }], generationConfig: { maxOutputTokens: limit } }],
  }[way] as [string, object];
  return [url, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ ...body, ...more }) }];
}
const mostFor = (way: Way, sent: RequestInit, limit = 100) => mostOf(providerOf(way), String(sent.body), limit);

describe.each(WAYS)('the cost of an answer (%s)', (way) => {
  it.each([false, true])('is what the provider counted (stream: %s)', async (stream) => {
    serve([{ text: 'one two three', usage: { prompt: 2000, completion: 40 } }]);
    const { ledger, send } = capped();
    const text = await (await send(...request(way, { stream }))).text();
    expect(text).toContain('two');
    const { price } = PROVIDERS[providerOf(way)];
    expect(ledger.total()).toBeCloseTo((2000 * price.input + 40 * price.output) / 1e6, 10);
  });

  it.each<[string, ModelScript, boolean]>([
    ['is refused', () => ({ status: 500 }), false],
    ['loses its connection', () => ({ text: 'one two three', cutAfter: 1 }), true],
    ['says nothing of its cost', () => ({ body: { answer: 'yes' } }), false],
  ])('is the most it can be when the request %s', async (_what, script, stream) => {
    serve(script);
    const { ledger, send } = capped();
    const [url, sent] = request(way, { stream });
    await send(url, sent).then((response) => response.text()).catch(() => undefined);
    expect(server.requests).toHaveLength(1);
    expect(ledger.total()).toBe(mostFor(way, sent));
  });
});

it('counts a cancelled answer with the most it can cost', async () => {
  serve(() => ({ text: 'one two three four', gapMs: 20 }));
  const { ledger, send } = capped();
  const stop = new AbortController();
  const [url, sent] = request('openai', { stream: true });
  const reader = (await send(url, { ...sent, signal: stop.signal })).body!.getReader();
  await reader.read();
  stop.abort();
  await expect((async () => { while (!(await reader.read()).done); })()).rejects.toThrow();
  expect(ledger.total()).toBe(mostFor('openai', sent));
});

it('stops a client that tries again and again', async () => {
  serve(() => ({ status: 503, headers: { 'retry-after-ms': '0' } }));
  const [url, sent] = request('google');
  const budget = mostFor('google', sent) * 3.5;
  const { ledger, send } = capped(budget);
  const failure = await withRetries(async () => {
    const response = await send(url, sent);
    if (!response.ok) throw Object.assign(new Error((await response.json()).error.message), { status: response.status, headers: response.headers });
  }, { maxRetries: 50 }).catch((error) => error);
  expect(failure).toMatchObject({ status: 403, message: expect.stringContaining('The live tests stopped at their limit') });
  expect(server.requests).toHaveLength(3);
  expect(ledger.total()).toBeLessThanOrEqual(budget);
  // Nothing more is sent, not even what would still fit.
  expect((await send(...request('openai', { limit: 1 }))).status).toBe(403);
  expect(server.requests).toHaveLength(3);
});

it('holds for several test files, at once, whatever happens to the requests', async () => {
  let billed = 0;
  let seed = 7;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  serve(({ protocol }, index) => {
    const usage = { prompt: 40 + (index % 60), completion: 1 + (index % 100) };
    const { price } = PROVIDERS[protocol === 'gemini' ? 'google' : protocol === 'anthropic' ? 'anthropic' : 'openai'];
    // At worst, a request that failed is billed as well.
    billed += (usage.prompt * price.input + usage.completion * price.output) / 1e6;
    const text = 'one two three four';
    const ends = [{ text }, { text }, { status: 500 }, { reset: true }, { text, cutAfter: 2 }, { text, finish: 'length' }];
    return { ...ends[Math.floor(random() * ends.length)], usage };
  });
  const budget = 0.02;
  // Each test file has a ledger of its own on the same path.
  const files = [capped(budget), capped(budget), capped(budget)];
  for (let round = 0; round < 20; round++) {
    await Promise.all(files.flatMap(({ send }) => WAYS.map((way) =>
      send(...request(way, { stream: random() < 0.5 })).then((response) => response.text()).catch(() => undefined))));
  }
  const { ledger } = capped(budget);
  expect(ledger.stopped()).toContain('stopped at their limit of $0.02');
  expect(ledger.total()).toBeLessThanOrEqual(budget);
  expect(billed).toBeLessThanOrEqual(ledger.total());
  expect(server.requests.length).toBeGreaterThan(20);
}, 30_000);

it.each<[string, () => [string, RequestInit]]>([
  ['a limit for the answer', () => request('openai', { limit: undefined, more: { max_completion_tokens: undefined } })],
  ['another model', () => request('anthropic', { model: 'claude-opus-5-6' })],
  ['another model of Gemini', () => request('google', { model: 'gemini-4-carbon' })],
  ['another service', () => ['https://api.openai.com/v1/images/generations', request('openai')[1]]],
  ['several answers', () => request('openai', { more: { n: 5 } })],
  ['a tool that the provider runs', () => request('anthropic', { more: { tools: [{ type: 'web_search_20260318', name: 'web_search' }] } })],
  ['such a tool of Gemini', () => request('google', { more: { tools: [{ functionDeclarations: [], googleSearch: {} }] } })],
  ['a dearer service', () => request('openai', { more: { service_tier: 'priority' } })],
  ['a very long text', () => request('anthropic', { more: { system: 'x'.repeat(100_000) } })],
])('does not send a request with a cost it cannot tell: %s', async (_what, made) => {
  const { ledger, send } = capped();
  expect((await send(...made())).status).toBe(403);
  expect(server.requests).toHaveLength(0);
  expect(ledger.total()).toBe(0);
});

it('asks nobody but the three providers, and no model but theirs and one that does not exist', async () => {
  const { send } = capped();
  await expect(send('https://example.com/v1/messages', request('anthropic')[1])).rejects.toThrow('may not ask example.com');
  serve([{ status: 404 }]);
  expect((await send(...request('openai', { model: NO_SUCH_MODEL }))).status).toBe(404);
});

it('can be given less money, never more', () => {
  expect(runBudget('')).toBe(0.25);
  expect(runBudget('0.1')).toBe(0.1);
  expect(runBudget('100')).toBe(0.25);
  expect(() => runBudget('much')).toThrow('LIVE_TEST_BUDGET');
  expect(() => runBudget('-1')).toThrow('LIVE_TEST_BUDGET');
});

it.each(Object.values(PROVIDERS))('has the price of $model that the package has', ({ model, price }) => {
  const { inputCostPer1k, outputCostPer1k } = pricingOf(model);
  expect([inputCostPer1k * 1000, outputCostPer1k * 1000]).toEqual([expect.closeTo(price.input), expect.closeTo(price.output)]);
});

it('is not needed by `npm test`, which leaves the live tests out', () => {
  const live = path.join(__dirname, '..', 'live', 'openai.test.ts').split(path.sep).join('/');
  expect(fs.existsSync(live)).toBe(true);
  expect(config.testPathIgnorePatterns!.some((pattern) => new RegExp(pattern).test(live))).toBe(true);
});
