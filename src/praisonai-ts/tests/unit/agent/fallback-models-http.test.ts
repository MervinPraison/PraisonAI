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
