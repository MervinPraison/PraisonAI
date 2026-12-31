/** `agent.costSummary` and `agent.totalCost`: what an agent's model calls used, on every model path. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { createAnthropic } from '@ai-sdk/anthropic';
import { createGoogleGenerativeAI } from '@ai-sdk/google';
import { Agent } from '../../../src/agent/simple';
import { openaiCompatible } from '../../../src/openai-compatible';

const weather = ({ city }: { city: string }): string => `Sunny in ${city}`;
const usage = { prompt: 100, completion: 20 };
const TURN = [{ tools: [{ name: 'weather', args: { city: 'Paris' } }], usage }, { text: 'It is sunny.', usage }];
const TWO_CALLS = { tokensIn: 200, tokensOut: 40, llmCalls: 2 };
const quiet = { instructions: 'You are a test agent.', verbose: false } as const;

let server: ModelServer;
beforeEach(async () => { server = await startModelServer(TURN); });
afterEach(async () => { jest.restoreAllMocks(); await server.close(); });

const PATHS: Array<[string, () => Record<string, any>]> = [
  ['an OpenAI model name', () => ({ llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url })],
  ['a model of openaiCompatible()', () => ({ llm: openaiCompatible('m', { apiKey: 'test', baseURL: server.url }) })],
  ['a model on NVIDIA NIM', () => ({ llm: 'nvidia-nim/meta/llama-3', apiKey: 'test', baseURL: server.url })],
  ['a local model by name', () => ({ llm: 'ollama/llama3', baseURL: server.url })],
  ['a Claude model name', () => ({ llm: 'anthropic/claude-x', apiKey: 'test', baseURL: server.url })],
  ['a Claude model object', () => ({ llm: createAnthropic({ apiKey: 'test', baseURL: server.url })('claude-x') })],
  ['a Gemini model object', () => ({ llm: createGoogleGenerativeAI({ apiKey: 'test', baseURL: server.geminiUrl })('gemini-x') })],
];

describe.each(PATHS)('with %s', (name, model) => {
  it.each([false, true])('counts every call of a turn (stream: %s)', async (stream) => {
    const agent = new Agent({ ...quiet, ...model(), tools: [weather], stream });
    expect(agent.costSummary).toEqual({ tokensIn: 0, tokensOut: 0, cost: 0, llmCalls: 0 });
    expect(await agent.chat('Weather in Paris?')).toBe('It is sunny.');
    expect(agent.costSummary).toMatchObject(TWO_CALLS);
    // What runs on the own computer is free.
    if (name === 'a local model by name') expect(agent.totalCost).toBe(0);
    else expect(agent.totalCost).toBeGreaterThan(0);
    expect(agent.costSummary.cost).toBe(agent.totalCost);
  });
});

it('adds up over the runs of one agent, at the price of its model', async () => {
  server.setScript(() => ({ text: 'ok', usage: { prompt: 1000, completion: 1000 } }));
  const agent = new Agent({ ...quiet, llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, stream: false });
  await agent.chat('one');
  await agent.chat('two');
  expect(agent.costSummary).toMatchObject({ tokensIn: 2000, tokensOut: 2000, llmCalls: 2 });
  expect(agent.totalCost).toBeCloseTo(2 * 0.00075, 10);
});

it.each([['gpt-4.1', 0.25], ['gpt-4o', 0.5], ['gpt-5.4', 0.1]])('counts what %s read from its cache at %s of the price', async (llm, part) => {
  const cost = async (cached_tokens: number) => {
    const message = { role: 'assistant', content: 'ok' };
    server.setScript([{ body: { choices: [{ index: 0, finish_reason: 'stop', message }], usage: { prompt_tokens: 1e6, completion_tokens: 0, prompt_tokens_details: { cached_tokens } } } }]);
    const agent = new Agent({ ...quiet, llm, apiKey: 'test', baseURL: server.url, stream: false });
    await agent.chat('hi');
    return agent.totalCost;
  };
  expect(await cost(1e6) / await cost(0)).toBeCloseTo(part, 5);
});

it('counts a stream once when the server repeats its usage as it grows', async () => {
  const chunk = (extra: object) => `data: ${JSON.stringify({ id: 'c', object: 'chat.completion.chunk', created: 0, model: 'm', ...extra })}\n\n`;
  const body = [1, 2, 3].map((n) => chunk({
    choices: [{ index: 0, delta: { content: 'a' }, finish_reason: n === 3 ? 'stop' : null }],
    usage: { prompt_tokens: 10, completion_tokens: n, total_tokens: 10 + n },
  })).join('') + 'data: [DONE]\n\n';
  const fetch = (async () => new Response(body, { headers: { 'content-type': 'text/event-stream' } })) as unknown as typeof globalThis.fetch;
  const agent = new Agent({ ...quiet, llm: 'gpt-4o-mini', apiKey: 'test', fetch });
  expect(await agent.chat('hi')).toBe('aaa');
  expect(agent.costSummary).toMatchObject({ tokensIn: 10, tokensOut: 3, llmCalls: 1 });
});

describe('a server that rejects stream_options', () => {
  const vllm = "[{'type': 'extra_forbidden', 'loc': ('body', 'stream_options'), 'msg': 'Extra inputs are not permitted'}]";
  // The openai package hides an error body that has no `error` field.
  const REFUSALS: Array<[string, number, unknown]> = [
    ['as OpenAI does', 400, { error: { message: 'Unrecognized field: stream_options' } }],
    ['as vLLM 0.4.2 does', 400, { object: 'error', message: vllm, type: 'BadRequestError', param: null, code: 400 }],
    ['as FastAPI does', 422, { detail: [{ type: 'extra_forbidden', loc: ['body', 'stream_options'] }] }],
    ['without a reason', 400, {}],
  ];

  it.each(REFUSALS)('%s is asked only once, still answers, and warns only an agent with a budget', async (_how, status, body) => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    server.setScript((request) => request.body.stream_options ? { status, body } : { text: 'ok' });
    const agent = (more = {}) => new Agent({ ...quiet, verbose: true, llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, ...more });
    expect(await agent().chat('one')).toBe('ok');
    expect(await agent({ tools: [weather] }).chat('two')).toBe('ok');
    expect(server.requests.map((r) => Boolean(r.body.stream_options))).toEqual([true, false, false]);
    expect(warn).not.toHaveBeenCalled();
    const capped = agent({ maxBudget: 1 });
    await capped.chat('three');
    await capped.chat('four');
    expect(warn).toHaveBeenCalledTimes(1);
    expect(String(warn.mock.calls[0][0])).toContain('maxBudget');
  });

  it.each(REFUSALS)('%s still answers a model of the AI SDK, and is asked only once', async (_how, status, body) => {
    server.setScript((request) => request.body.stream_options ? { status, body } : { text: 'ok' });
    const agent = new Agent({ ...quiet, llm: 'openai-compatible/m', apiKey: 'test', baseURL: server.url, stream: true });
    expect(await agent.chat('one')).toBe('ok');
    expect(await agent.chat('two')).toBe('ok');
    expect(server.requests.map((r) => Boolean(r.body.stream_options))).toEqual([true, false, false]);
  });

  it('is asked again when the request fails for another, unnamed reason', async () => {
    server.setScript(() => ({ status: 400, body: { message: 'too long' } }));
    const agent = new Agent({ ...quiet, llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url });
    await expect(agent.chat('one')).rejects.toMatchObject({ status: 400 });
    await expect(agent.chat('two')).rejects.toMatchObject({ status: 400 });
    expect(server.requests.map((r) => Boolean(r.body.stream_options))).toEqual([true, false, true, false]);
  });
});

it('takes a provider with private fields', async () => {
  class Own {
    readonly providerId = 'own';
    #name = 'm1';
    get modelId() { return this.#name; }
    async generateText() { return { text: `I am ${this.#name}`, usage: { promptTokens: 5, completionTokens: 2, totalTokens: 7 }, finishReason: 'stop' }; }
    async streamText() { throw new Error('unused'); }
    async generateObject() { throw new Error('unused'); }
  }
  const agent = new Agent({ ...quiet, llm: new Own() as any, stream: false });
  expect(await agent.chat('hi')).toBe('I am m1');
  expect((await agent.getBackend()).modelId).toBe('m1');
  expect(agent.costSummary).toMatchObject({ tokensIn: 5, tokensOut: 2, llmCalls: 1 });
});
