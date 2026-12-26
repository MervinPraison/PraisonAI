/**
 * What an agent asks outside its main turn (a critique, a plan, a skill review, an answer from its
 * knowledge) goes out like the turn itself: same key, address, `fetch`, ids, budget and trace.
 */
import { startModelServer, type ModelServer, type ScriptedReply } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';
import { registerAuthProvider, resetAuthProviders } from '../../../src/llm/auth';
import { MemoryObservabilityAdapter, setObservabilityAdapter } from '../../../src/observability';

let own: ModelServer;
let fromEnv: ModelServer;
const saved = { ...process.env };
const CRITIQUE = JSON.stringify({ reflection: 'fine', satisfactory: 'yes' });
const DOWN: ScriptedReply = { status: 503, headers: { 'x-should-retry': 'false' } };
const usage = { prompt: 100, completion: 10 };
const isCritique = (body: any) => /satisfactory/.test(JSON.stringify(body));

beforeAll(async () => {
  [own, fromEnv] = await Promise.all([startModelServer(), startModelServer()]);
});
afterAll(() => Promise.all([own.close(), fromEnv.close()]));
beforeEach(() => {
  for (const server of [own, fromEnv]) {
    server.requests.length = 0;
    server.setScript((r) => ({ text: isCritique(r.body) ? CRITIQUE : '1. first', usage }));
  }
  Object.assign(process.env, {
    OPENAI_API_KEY: 'env-openai', OPENAI_BASE_URL: fromEnv.url,
    ANTHROPIC_API_KEY: 'env-claude', ANTHROPIC_BASE_URL: fromEnv.origin,
  });
});
afterEach(() => {
  process.env = { ...saved };
  resetAuthProviders();
});

const seen: string[] = [];
const ownFetch = ((url: any, init: any) => { seen.push(String(url)); return fetch(url, init); }) as typeof fetch;
beforeEach(() => { seen.length = 0; });

const make = (config: object) => new Agent({
  name: 'A', instructions: 'x', verbose: false, stream: false, apiKey: 'own-key', fetch: ownFetch, attribution: true, runId: 'r', ...config,
} as any);
const keyOf = ({ headers }: { headers: any }) => headers['x-api-key'] ?? headers.authorization;

const GPT = 'openai/gpt-4o-mini';
const CLAUDE = 'anthropic/claude-haiku-4-5';

describe.each([
  // The agent's model, the model of the helper, and whether that one is of the same provider.
  [GPT, undefined, true],
  [GPT, 'openai/gpt-4o', true],
  [GPT, CLAUDE, false],
  [CLAUDE, undefined, true],
  [CLAUDE, 'anthropic/claude-sonnet-4-5', true],
  [CLAUDE, GPT, false],
])('an agent on %s with a helper on %s', (llm, helper, same) => {
  const url = () => (llm === GPT ? own.url : own.origin);

  it.each([
    ['a critique', { reflection: { maxIterations: 1, ...(helper && { llm: helper }) } }],
    ['a plan', { planning: helper ?? true }],
  ])('sends %s like the turn', async (name, option) => {
    // The agent's own server may be a gateway, so a critique by an OpenAI model is asked there.
    const stays = same || (helper === GPT && name === 'a critique');
    const adapter = new MemoryObservabilityAdapter();
    setObservabilityAdapter(adapter);
    const agent = make({ llm: { model: llm, maxTokens: 321 }, baseURL: url(), ...option });
    try {
      await agent.chat('q');
    } finally {
      setObservabilityAdapter(null as any);
    }
    const requests = [...own.requests, ...fromEnv.requests];
    expect(own.requests).toHaveLength(stays ? 2 : 1);
    expect(requests).toHaveLength(2);
    const [asked] = requests.filter((r) => (helper ? r.body.model === helper.split('/')[1] : r !== undefined));
    expect(keyOf(asked)).toMatch(stays ? /own-key/ : helper === CLAUDE ? /^env-claude$/ : /env-openai/);
    expect(seen).toHaveLength(2);
    expect(requests.map((r) => r.headers['x-agent-id'])).toEqual(['A', 'A']);
    expect(requests.map((r) => r.body.max_tokens ?? r.body.max_completion_tokens)).toEqual([321, 321]);
    expect(agent.costSummary).toMatchObject({ llmCalls: 2, tokensIn: 200, tokensOut: 20 });
    const spans = adapter.getAllSpans();
    expect(spans.filter((span) => span.kind === 'llm')).toHaveLength(2);
    expect(spans.filter((span) => span.kind === 'agent')).toHaveLength(1);
  });
});

it('gives a helper the key and the address that its provider had before switchModel()', async () => {
  const agent = make({ llm: GPT, baseURL: own.url, reflection: { maxIterations: 1, llm: 'openai/gpt-4o' } });
  agent.switchModel(CLAUDE);
  await agent.chat('q');
  expect(fromEnv.requests.map(keyOf)).toEqual(['env-claude']);
  expect(own.requests.map(keyOf)).toEqual(['Bearer own-key']);
});

it('signs in for a question that comes before the first turn, and not at another provider', async () => {
  registerAuthProvider('plan', () => ({ apiKey: 'signed-in', baseURL: own.url, headers: { 'x-plan': 'secret' } }));
  const agent = make({ llm: GPT, apiKey: undefined, auth: 'plan', knowledge: ['The sky is green.'], reflection: { maxIterations: 1, llm: CLAUDE } });
  await agent.query('What colour is the sky?');
  expect(own.requests.filter((r) => r.path.endsWith('/chat/completions')).map(keyOf)).toEqual(['Bearer signed-in']);
  await agent.chat('q');
  const [critique] = fromEnv.requests.filter((r) => r.protocol === 'anthropic');
  expect(keyOf(critique)).toBe('env-claude');
  expect(critique.headers['x-plan']).toBeUndefined();
});

it('lets a planner have a key, an address and a fetch of its own, and counts what it uses', async () => {
  const urls: string[] = [];
  const planning = {
    llm: 'gpt-4o', apiKey: 'planner-key', baseURL: fromEnv.url, instructions: 'You plan.',
    fetch: ((url: any, init: any) => { urls.push(String(url)); return fetch(url, init); }) as typeof fetch,
  };
  const agent = make({ llm: GPT, baseURL: own.url, planning });
  await agent.chat('q');
  expect(fromEnv.requests.map(keyOf)).toEqual(['Bearer planner-key']);
  expect(fromEnv.requests[0].messages[0]).toEqual({ role: 'system', content: 'You plan.' });
  expect(urls).toHaveLength(1);
  expect(seen).toHaveLength(1);
  expect(agent.costSummary.llmCalls).toBe(2);
});

it('asks a fallback model for a plan, a critique and a skill review', async () => {
  own.setScript((r) => {
    if (r.body.model === 'main') return DOWN;
    if (r.toolNames.includes('look') && r.toolMessages.length === 0) return { tools: [{ name: 'look' }] };
    return { text: isCritique(r.body) ? CRITIQUE : '1. first' };
  });
  const agent = make({
    llm: { model: 'main', fallbackModels: ['second'] }, baseURL: own.url, planning: true, reflection: true, selfImprove: true,
    tools: [function look() { return 'seen'; }],
  });
  await expect(agent.chat('q')).resolves.toBe('1. first');
  const answered = own.requests.filter((r) => r.body.model === 'second');
  // The plan, two rounds of the turn, the critique and the review.
  expect(answered.map((r) => r.toolNames)).toEqual([[], ['look'], ['look'], [], ['skill_manage']]);
});

it('repeats a question as `retry` says, and stops when it is cancelled', async () => {
  let failures = 0;
  own.setScript(() => (failures++ < 2 ? { status: 503 } : { text: 'ok' }));
  const agent = make({ llm: GPT, baseURL: own.url, retry: { maxRetries: 2, baseDelay: 0.001, maxDelay: 0.002 } }) as any;
  const ask = (request: object) => agent.completeOnce([{ role: 'user', content: 'q' }], request);
  await expect(ask({ model: 'openai/gpt-4o' })).resolves.toBe('ok');
  expect(own.requests).toHaveLength(3);

  own.setScript([{ hang: true }]);
  const stop = new AbortController();
  const cancelled = expect(ask({ signal: stop.signal })).rejects.toMatchObject({ code: 'CANCELLED' });
  await own.waitForRequests(4);
  stop.abort();
  await cancelled;
  expect(own.requests).toHaveLength(4);
});

it('an empty answer to a question of its own is no error', async () => {
  own.setScript([{ text: '' }]);
  await expect((make({ llm: GPT, baseURL: own.url }) as any).completeOnce([{ role: 'user', content: 'q' }])).resolves.toBe('');
});

describe.each([GPT, CLAUDE])('a plan of %s that is not whole', (llm) => {
  const url = () => (llm === GPT ? own.url : own.origin);
  const plan = (reply: ScriptedReply) =>
    own.setScript((r) => (/step-by-step plan/.test(JSON.stringify(r.body)) ? reply : { text: 'done' }));

  it.each([['content_filter', 'REFUSED'], ['length', 'TOKEN_LIMIT']])('empty because of %s: the run fails with %s', async (finish, code) => {
    plan({ text: '', finish });
    const agent = make({ llm, baseURL: url(), planning: true });
    await expect(agent.start('go')).rejects.toMatchObject({ code });
    expect(agent.lastStopReason).toBe('error');
    expect(own.requests).toHaveLength(1);
  });

  it('cut at the token limit: goes on, and says so', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    plan({ text: '1. look\n2. wri', finish: 'length' });
    expect(await make({ llm, baseURL: url(), planning: true, verbose: undefined }).start('go')).toBe('done');
    expect(warn.mock.calls.flat().join()).toContain('the plan was cut at the token limit');
    warn.mockRestore();
  });
});
