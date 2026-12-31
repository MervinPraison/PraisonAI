/**
 * How often a failing model call is sent, on every way the SDK reaches a model.
 * Counted at a real local server, because the layers used to multiply.
 */
import { startModelServer, type ModelServer, type ScriptedReply } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';
import { AnthropicProvider, GoogleProvider, OpenAIProvider } from '../../../src/llm/providers';
import { AISDKBackend } from '../../../src/llm/providers/ai-sdk';
import type { LLMProvider } from '../../../src/llm/providers/types';
import { quickBackOff } from '../../helpers/quick-back-off';
import { alarm } from '../../helpers/wait';

const soon = { 'retry-after-ms': '1' };
const messages = [{ role: 'user' as const, content: 'hi' }];
const rateLimited: ScriptedReply = { status: 429, headers: soon };
const noCredit: ScriptedReply = {
  status: 429, headers: soon, error: { type: 'insufficient_quota', code: 'insufficient_quota', message: 'You exceeded your current quota' },
};

let server: ModelServer;
beforeEach(async () => { server = await startModelServer(); });
afterEach(() => server.close());

const clients: Record<string, (settings?: object) => LLMProvider> = {
  openai: (settings) => new OpenAIProvider('m', { apiKey: 'k', baseUrl: server.url, ...settings }),
  anthropic: (settings) => new AnthropicProvider('m', { apiKey: 'k', baseUrl: server.origin, ...settings }),
  google: (settings) => new GoogleProvider('m', { apiKey: 'k', baseUrl: server.geminiUrl, ...settings }),
  'ai-sdk': (settings) => new AISDKBackend('openai/m', { providers: { openai: { apiKey: 'k', baseURL: server.url } }, ...settings }),
};
const calls: Record<string, (client: LLMProvider) => Promise<unknown>> = {
  generateText: (client) => client.generateText({ messages }),
  streamText: async (client) => { for await (const _ of await client.streamText({ messages })); },
  generateObject: (client) => client.generateObject({ messages, schema: { type: 'object', properties: {} } }),
};
const everyCall = Object.keys(clients).flatMap((client) => Object.keys(calls).map((call) => [client, call] as const));
const failure = (call: Promise<unknown>): Promise<any> => call.then(() => { throw new Error('did not fail'); }, (error) => error);

describe.each(everyCall)('%s %s', (client, call) => {
  it('sends a call that keeps failing three times', async () => {
    server.setScript(() => rateLimited);
    const error = await failure(calls[call](clients[client]()));
    expect(server.requests).toHaveLength(3);
    expect(error.status ?? error.statusCode).toBe(429);
  });

  it('sends it once when there is no credit left or retries are off', async () => {
    server.setScript(() => noCredit);
    await failure(calls[call](clients[client]()));
    expect(server.requests).toHaveLength(1);
    server.setScript(() => rateLimited);
    await failure(calls[call](clients[client]({ maxRetries: 0 })));
    expect(server.requests).toHaveLength(2);
  });
});

it.each(everyCall)('%s %s sends a request once when its answer does not come in time', async (client, call) => {
  server.setScript(() => ({ hang: true }));
  const time = alarm(60);
  try {
    const failed = failure(calls[call](clients[client]({ timeout: 60 })));
    await server.waitForRequests(1);
    await time.ring();
    expect((await failed).message).toMatch(/timed out/i);
    expect(server.requests).toHaveLength(1);
  } finally {
    time.restore();
  }
});

it.each(everyCall.filter(([client]) => client === 'openai' || client === 'ai-sdk'))('%s %s waits minutes for an answer unless told otherwise', async (client, call) => {
  const timers = jest.spyOn(globalThis, 'setTimeout');
  server.setScript(() => ({ text: '{}' }));
  await calls[call](clients[client]());
  const limits = timers.mock.calls.map(([, ms]) => ms ?? 0).filter((ms) => ms >= 30_000);
  timers.mockRestore();
  expect(limits).toContain(600_000);
  expect(limits).not.toContain(60_000);
});

it('tries again when the server could not be reached in time', async () => {
  let sent = 0;
  const unreachable = Object.assign(new TypeError('fetch failed'), {
    cause: Object.assign(new Error('Connect Timeout Error'), { code: 'UND_ERR_CONNECT_TIMEOUT' }),
  });
  jest.spyOn(Math, 'random').mockReturnValue(1);
  const provider = new OpenAIProvider('m', { apiKey: 'k', maxRetries: 1, fetch: async () => { sent++; throw unreachable; } });
  await failure(provider.generateText({ messages }));
  expect(sent).toBe(2);
  jest.restoreAllMocks();
});

it.each(Object.keys(clients))('%s recovers from a reset connection', async (client) => {
  const restore = quickBackOff();
  server.setScript([{ reset: true }, { text: 'ok' }]);
  await calls.streamText(clients[client]()).finally(restore);
  expect(server.requests).toHaveLength(2);
});

it.each(['openai', 'anthropic', 'google', 'ai-sdk'])('%s waits as long as the server asks', async (client) => {
  server.setScript([{ status: 429, headers: { 'retry-after': '0.1' } }, { text: 'ok' }]);
  const timers = jest.spyOn(globalThis, 'setTimeout');
  await calls.generateText(clients[client]());
  const asked = timers.mock.calls.map(([, ms]) => ms ?? 0);
  timers.mockRestore();
  expect(server.requests[1].at - server.requests[0].at).toBeGreaterThanOrEqual(95);
  // Our own first back-off is between 375 and 1000 ms.
  expect(asked).toContain(100);
  expect(asked.filter((ms) => ms >= 375 && ms <= 1000)).toEqual([]);
});

describe('an agent with `retry`', () => {
  const agent = (config: object) => new Agent({
    instructions: 'x', apiKey: 'k', baseURL: server.url, verbose: false, retry: { maxRetries: 3, baseDelay: 0.001 }, ...config,
  } as any);
  const ways: Array<[string, () => object]> = [
    ['openai', () => ({ llm: 'gpt-4o-mini' })],
    ['anthropic', () => ({ llm: 'anthropic/m', baseURL: server.origin })],
    ['another provider', () => ({ llm: 'nvidia-nim/meta/m' })],
    ['a client object', () => ({ llm: clients.openai() })],
  ];

  it.each(ways.flatMap(([name, config]) => [true, false].map((stream) => [name, stream, config] as const)))(
    'counts its own tries only: %s, stream %s', async (_name, stream, config) => {
      server.setScript(() => rateLimited);
      await failure(agent({ stream, ...config() }).chat('go'));
      expect(server.requests).toHaveLength(4);
    });

  it.each(ways)('covers the calls beside the answer: %s', async (_name, config) => {
    let failures = 0;
    server.setScript((request) => {
      if (!/critique|reflect/i.test(request.rawBody)) return { text: 'draft' };
      return failures++ < 3 ? rateLimited : { text: '{"reflection":"fine","satisfactory":"yes"}' };
    });
    const a = agent({ stream: false, reflection: { minIterations: 1, maxIterations: 1 }, ...config() });
    expect(await a.chat('go')).toBe('draft');
    expect(failures).toBeGreaterThanOrEqual(4);
  });

  it('lets shouldRetry decide', async () => {
    server.setScript(() => rateLimited);
    await failure(agent({ stream: false, retry: { maxRetries: 3, shouldRetry: () => false } }).chat('go'));
    expect(server.requests).toHaveLength(1);
  });
});
