/**
 * What a model read from its cache, and wrote there, counts as read on every version of the AI SDK.
 * The shapes are those of the published packages: `@ai-sdk/anthropic` 1.2.12, 2.0.118, 3.0.150 and 4.0.128,
 * `@ai-sdk/openai` 2.0.146, `@ai-sdk/google` 2.0.116, `@ai-sdk/amazon-bedrock` 3.0.149, and `ai` 5 and 6.
 */
import { startModelServer } from '../../../helpers/http-model-server';
import { createAnthropic } from '@ai-sdk/anthropic';
import { Agent } from '../../../../src/agent/simple';
import { toPraisonUsage } from '../../../../src/llm/providers/ai-sdk/adapter';
import { createAISDKBackend } from '../../../../src/llm/providers/ai-sdk/backend';
import { registerCustomProvider, unregisterCustomProvider } from '../../../../src/llm/providers/ai-sdk/provider-map';

const raw = { input_tokens: 1000, cache_read_input_tokens: 100000, cache_creation_input_tokens: 500, output_tokens: 10 };
const anthropic = { usage: raw, cacheCreationInputTokens: 500, stopSequence: null };
const flat = { inputTokens: 1000, outputTokens: 10, totalTokens: 1010, cachedInputTokens: 100000 };
const all = { promptTokens: 101500, completionTokens: 10, totalTokens: 101510, cachedTokens: 100000, cacheWriteTokens: 500 };

it.each<[string, object, object | undefined, object]>([
  ['Claude, AI SDK 5', flat, { anthropic }, all],
  ['Claude, AI SDK 4', { promptTokens: 1000, completionTokens: 10 }, { anthropic: { cacheCreationInputTokens: 500, cacheReadInputTokens: 100000 } }, all],
  ['Claude, model object of AI SDK 6 and 7',
    { inputTokens: { total: 101500, noCache: 1000, cacheRead: 100000, cacheWrite: 500 }, outputTokens: { total: 10 } }, { anthropic }, all],
  ['Claude, `ai` 6 and 7', { ...flat, inputTokens: 101500, inputTokenDetails: { noCacheTokens: 1000, cacheReadTokens: 100000, cacheWriteTokens: 500 } }, { anthropic }, all],
  ['Claude, package of AI SDK 5 in `ai` 6',
    { ...flat, inputTokenDetails: { noCacheTokens: undefined, cacheReadTokens: 100000, cacheWriteTokens: undefined } }, { anthropic }, all],
  ['Claude, when the cache was added on the way', { ...flat, inputTokens: 101500 }, { anthropic }, all],
  ['Claude without a cache', { inputTokens: 1000, outputTokens: 10, cachedInputTokens: 0 },
    { anthropic: { usage: { input_tokens: 1000, output_tokens: 10 }, cacheCreationInputTokens: null } }, { promptTokens: 1000, completionTokens: 10, totalTokens: 1010 }],
  ['Bedrock, AI SDK 5', flat, { bedrock: { usage: { cacheWriteInputTokens: 500 }, stopSequence: null } }, all],
  ['OpenAI, AI SDK 5', { ...flat, inputTokens: 101000 }, { openai: { responseId: 'r' } },
    { promptTokens: 101000, completionTokens: 10, totalTokens: 101010, cachedTokens: 100000 }],
  ['Gemini, AI SDK 5', { ...flat, inputTokens: 101000 }, { google: { usageMetadata: {} } },
    { promptTokens: 101000, completionTokens: 10, totalTokens: 101010, cachedTokens: 100000 }],
  ['no metadata', { ...flat, inputTokens: 101000 }, undefined, { promptTokens: 101000, completionTokens: 10, totalTokens: 101010, cachedTokens: 100000 }],
])('%s', (_name, usage, metadata, expected) => {
  expect(toPraisonUsage(usage, metadata)).toEqual(expected);
});

/** Claude as `@ai-sdk/anthropic` 2 gives it. */
const claude5: any = {
  specificationVersion: 'v2', provider: 'anthropic.messages', modelId: 'claude-sonnet-4-5', supportedUrls: {},
  doGenerate: async () => ({
    content: [{ type: 'text', text: 'ok' }], finishReason: 'stop', usage: flat, providerMetadata: { anthropic }, warnings: [],
  }),
  doStream: async () => ({
    stream: new ReadableStream({
      start(c) {
        for (const part of [
          { type: 'text-start', id: '0' }, { type: 'text-delta', id: '0', delta: 'ok' }, { type: 'text-end', id: '0' },
          { type: 'finish', finishReason: 'stop', usage: flat, providerMetadata: { anthropic } },
        ]) c.enqueue(part);
        c.close();
      },
    }),
  }),
};

describe.each([false, true])('stream: %s', (stream) => {
  it('stops an agent on Claude at its budget with AI SDK 5', async () => {
    const agent = new Agent({ instructions: 'x', verbose: false, rules: false, stream, model: claude5, maxBudget: 0.1 });
    await expect((async () => { for (let i = 0; i < 10; i++) await agent.chat('q'); })()).rejects.toThrow(/budget/i);
    // $0.035 a call: 1,000 tokens at $3 a million, 100,000 at $0.30, 500 at $3.75 and 10 at $15.
    expect(agent.costSummary).toMatchObject({ llmCalls: 3, tokensIn: 3 * 101500 });
    expect(agent.costSummary.cost).toBeCloseTo(3 * 0.035025, 6);
  });
});

it('counts the same with the package of AI SDK 6 over HTTP', async () => {
  const server = await startModelServer(() => ({
    body: { type: 'message', id: 'm', model: 'claude-sonnet-4-5', role: 'assistant', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: raw },
  }));
  try {
    const model = createAnthropic({ apiKey: 'dummy', baseURL: server.url })('claude-sonnet-4-5');
    const agent = new Agent({ instructions: 'x', verbose: false, rules: false, stream: false, llm: { model, promptCaching: true } });
    await agent.chat('q');
    expect(server.requests[0].rawBody).toContain('"cache_control":{"type":"ephemeral"}');
    expect(agent.costSummary).toMatchObject({ tokensIn: 101500 });
    expect(agent.costSummary.cost).toBeCloseTo(0.035025, 6);
  } finally {
    await server.close();
  }
});

/** Bedrock reads its mark on messages only. */
describe('promptCaching on Bedrock', () => {
  const mark = { bedrock: { cachePoint: { type: 'default' } } };
  let asked: any[];
  const bedrock = (modelId: string): any => ({
    ...claude5, provider: 'amazon-bedrock', modelId,
    doGenerate: async (call: any) => { asked.push(call); return claude5.doGenerate(); },
  });
  const marksOf = () => asked[0].prompt.map(({ role, providerOptions }: any) => [role, providerOptions]);
  beforeEach(() => { asked = []; });
  afterEach(() => { unregisterCustomProvider('test-bedrock'); jest.restoreAllMocks(); });

  it('marks the instructions and the last message for Claude, and says nothing', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    const model = bedrock('us.anthropic.claude-sonnet-4-5-v1:0');
    const agent = new Agent({ instructions: 'x', verbose: false, rules: false, stream: false, llm: { model, promptCaching: true } });
    await agent.chat('one');
    expect(marksOf()).toEqual([['system', expect.objectContaining(mark)], ['user', expect.objectContaining(mark)]]);
    asked = [];
    await agent.chat('two');
    expect(marksOf().map(([role, marks]: any) => [role, Boolean(marks)])).toEqual([['system', true], ['user', false], ['assistant', false], ['user', true]]);
    expect(warn).not.toHaveBeenCalled();
  });

  it('marks nothing for another model there, nor without the setting', async () => {
    for (const llm of [{ model: bedrock('amazon.nova-pro-v1:0'), promptCaching: true }, { model: bedrock('us.anthropic.claude-sonnet-4-5-v1:0') }]) {
      asked = [];
      await new Agent({ instructions: 'x', verbose: false, rules: false, stream: false, llm }).chat('q');
      expect(JSON.stringify(asked[0].prompt)).not.toContain('cachePoint');
    }
  });

  it('also when the model is asked through `ai`', async () => {
    registerCustomProvider('test-bedrock', () => bedrock);
    const backend = createAISDKBackend('test-bedrock/anthropic.claude-sonnet-4-5-v1:0');
    await backend.generateText({ messages: [{ role: 'system', content: 'x' }, { role: 'user', content: 'q' }], promptCaching: true });
    expect(marksOf()).toEqual([['system', expect.objectContaining(mark)], ['user', expect.objectContaining(mark)]]);
  });
});
