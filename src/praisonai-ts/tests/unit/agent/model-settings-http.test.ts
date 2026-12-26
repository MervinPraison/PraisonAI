/** Reasoning effort, token limits, seed and sampling settings, as each provider receives them. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { createOpenAI } from '@ai-sdk/openai';
import { Agent } from '../../../src/agent/simple';
import { Logger } from '../../../src/utils/logger';
import { resetParityNotices, unhonouredOptions } from '../../../src/utils/parity-notice';

// GitHub silences the notices that some of these tests read.
delete process.env.PRAISONAI_PARITY_SILENT;

let server: ModelServer;
beforeAll(async () => { server = await startModelServer(); });
afterAll(() => server.close());
beforeEach(() => {
  server.requests.length = 0;
  server.setScript(() => ({ text: 'ok' }));
});

const make = (config: object) => new Agent({
  instructions: 'x', verbose: false, apiKey: 'test',
  baseURL: JSON.stringify(config).includes('gemini') ? server.geminiUrl : server.url, ...config,
} as any);

describe.each([false, true])('stream: %s', (stream) => {
  const ask = async (config: object, options?: object) => {
    await make({ stream, ...config }).chat('q', undefined, undefined, options);
    return server.requests[server.requests.length - 1].body;
  };

  it('sends Claude an effort, and room to think', async () => {
    expect(await ask({ model: 'anthropic/claude-sonnet-5-5', reasoningEffort: 'high' }))
      .toMatchObject({ output_config: { effort: 'high' }, max_tokens: 20096 });
    expect(await ask({ model: 'anthropic/claude-opus-4-7', reasoningEffort: 'minimal' }))
      .toMatchObject({ thinking: { type: 'adaptive' }, output_config: { effort: 'low' } });
  });

  it('sends older Claude models a number of tokens to think, and no temperature', async () => {
    const body = await ask({ model: 'anthropic/claude-haiku-4-5', reasoningEffort: 'medium' });
    expect(body).toMatchObject({ thinking: { type: 'enabled', budget_tokens: 8000 }, max_tokens: 12096 });
    expect(body).not.toHaveProperty('temperature');
    expect(await ask({ llm: { model: 'anthropic/claude-haiku-4-5', maxTokens: 6000 }, reasoningEffort: 'high' }))
      .toMatchObject({ thinking: { budget_tokens: 3000 }, max_tokens: 6000 });
  });

  it('turns thinking off, or down where Claude cannot stop', async () => {
    expect((await ask({ model: 'anthropic/claude-haiku-5-5', reasoningEffort: 'off' })).thinking).toEqual({ type: 'disabled' });
    expect(await ask({ model: 'anthropic/claude-opus-5-6', reasoningEffort: 'off' })).toMatchObject({ output_config: { effort: 'low' } });
    expect(await ask({ model: 'anthropic/claude-haiku-4-5', reasoningEffort: 'off' })).not.toHaveProperty('thinking');
  });

  it('sends Gemini a level or a number of tokens, and the seed', async () => {
    expect((await ask({ model: 'google/gemini-3.5-flash', reasoningEffort: 'medium' }, { seed: 7 })).generationConfig)
      .toMatchObject({ thinkingConfig: { thinkingLevel: 'medium' }, seed: 7 });
    expect((await ask({ model: 'google/gemini-2.5-flash', reasoningEffort: 'low' })).generationConfig.thinkingConfig).toEqual({ thinkingBudget: 4000 });
    expect((await ask({ model: 'google/gemini-2.5-flash' })).generationConfig).not.toHaveProperty('thinkingConfig');
  });

  it.each([['gemini-3.8-flash', 'low'], ['gemini-4-carbon', 'low'], ['gemini-3.6-flash', 'minimal'], ['gemini-3.5-flash-lite', 'minimal']])(
    'asks %s for the least it can think', async (model, thinkingLevel) => {
      expect((await ask({ model: `google/${model}`, reasoningEffort: 'off' })).generationConfig.thinkingConfig).toEqual({ thinkingLevel });
    });

  it('leaves room for the thinking that Claude 5 does unasked', async () => {
    expect((await ask({ model: 'anthropic/claude-sonnet-5-5' })).max_tokens).toBe(20096);
    expect((await ask({ model: 'anthropic/claude-opus-5-6', reasoningEffort: 'off' })).max_tokens).toBe(8096);
    expect((await ask({ llm: { model: 'anthropic/claude-sonnet-5-5', maxTokens: 300 } })).max_tokens).toBe(300);
    expect((await ask({ model: 'anthropic/claude-haiku-4-5' })).max_tokens).toBe(4096);
  });

  it('says that promptCaching does not reach Claude through a compatible server', async () => {
    resetParityNotices();
    await ask({ llm: { model: 'gpt-6-luna', promptCaching: true } });
    expect(unhonouredOptions()).toEqual([]);
    await ask({ llm: { model: 'claude-sonnet-5-5', promptCaching: true } });
    expect(server.requests[server.requests.length - 1].protocol).toBe('openai');
    expect(unhonouredOptions()).toEqual(['Agent.llm.promptCaching']);
  });

  it('sends GPT-6 the levels it knows', async () => {
    expect((await ask({ model: 'gpt-6-luna', reasoningEffort: 'high' })).reasoning_effort).toBe('high');
    expect((await ask({ model: 'gpt-6-luna', reasoningEffort: 'minimal' })).reasoning_effort).toBe('low');
    expect((await ask({ model: 'gpt-6-luna', reasoningEffort: 'off' })).reasoning_effort).toBe('none');
    expect((await ask({ model: 'gpt-6-sol', reasoningEffort: 'off' })).reasoning_effort).toBe('none');
  });

  it('has only the first GPT-5 think as little as `minimal`', async () => {
    expect((await ask({ model: 'gpt-5', reasoningEffort: 'minimal' })).reasoning_effort).toBe('minimal');
    expect((await ask({ model: 'gpt-5.6', reasoningEffort: 'minimal' })).reasoning_effort).toBe('low');
  });

  it('sends an AI SDK model of OpenAI the same levels', async () => {
    const model = (id: string) => createOpenAI({ apiKey: 'test', baseURL: server.url }).chat(id);
    expect((await ask({ model: model('gpt-6-luna'), reasoningEffort: 'minimal' })).reasoning_effort).toBe('low');
    expect((await ask({ model: model('gpt-5'), reasoningEffort: 'minimal' })).reasoning_effort).toBe('minimal');
    // The package does not know that Luna can stop reasoning, and says so.
    resetParityNotices();
    await ask({ model: model('gpt-6-luna'), reasoningEffort: 'off' });
    expect(unhonouredOptions()).toContain('Agent.llm.reasoningEffort');
  });

  const settings = { maxTokens: 50, topP: 0.3, seed: 9, stopPhrases: 'END', frequencyPenalty: 1, presencePenalty: 0.5 };

  it('sends every setting of llm', async () => {
    expect(await ask({ llm: { model: 'gpt-4o', ...settings, n: 2, logprobs: true } })).toMatchObject({
      max_tokens: 50, top_p: 0.3, seed: 9, stop: ['END'], frequency_penalty: 1, presence_penalty: 0.5, n: 2, logprobs: true,
    });
    expect(await ask({ llm: { model: 'anthropic/claude-haiku-4-5', ...settings } }))
      .toMatchObject({ max_tokens: 50, top_p: 0.3, stop_sequences: ['END'] });
    // Claude refuses a temperature beside `top_p`, so the Agent's own default stays out.
    expect(await ask({ llm: { model: 'anthropic/claude-haiku-4-5', topP: 0.3 } })).not.toHaveProperty('temperature');
    expect((await ask({ llm: { model: 'google/gemini-3.5-flash', ...settings } })).generationConfig).toMatchObject({
      maxOutputTokens: 50, topP: 0.3, seed: 9, stopSequences: ['END'], frequencyPenalty: 1, presencePenalty: 0.5,
    });
  });

  it.each(['gpt-6-luna', 'openai/gpt-6-luna'])('leaves out what %s refuses, and says so', async (model) => {
    resetParityNotices();
    const sent = await ask({ llm: { model, stopPhrases: 'END', n: 2, seed: 9 } });
    expect(sent).toMatchObject({ seed: 9 });
    expect(sent).not.toHaveProperty('stop');
    expect(sent).not.toHaveProperty('n');
    expect(unhonouredOptions()).toContain('Agent.llm.stop');
  });

  it('says that Claude has no seed', async () => {
    resetParityNotices();
    expect(await ask({ model: 'anthropic/claude-sonnet-5-5' }, { seed: 7 })).not.toHaveProperty('seed');
    expect(unhonouredOptions()).toEqual(['Agent.llm.seed']);
  });

  it.each([
    ['anthropic/claude-sonnet-5-5', { topP: 0.5 }, {}],
    ['anthropic/claude-haiku-4-5', { topP: 0.5, temperature: 0 }, { temperature: 0 }],
    ['anthropic/claude-haiku-4-5', { topP: 0.5 }, { top_p: 0.5 }],
  ])('sends %s with %j only what it takes, and says so', async (model, given, sent) => {
    resetParityNotices();
    const { temperature, top_p } = await ask({ llm: { model, ...given } });
    expect({ temperature, top_p }).toEqual({ temperature: undefined, top_p: undefined, ...sent });
    expect(unhonouredOptions()).toEqual('top_p' in sent ? [] : ['Agent.llm.topP']);
  });

  it('prefers the seed of the call', async () => {
    expect((await ask({ llm: { model: 'gpt-4o', seed: 1 } }, { seed: 2 })).seed).toBe(2);
  });

  it('leaves out what a reasoning model refuses, and says so', async () => {
    const warn = jest.spyOn(Logger, 'warn').mockResolvedValue(undefined as any);
    const console_ = jest.spyOn(console, 'warn').mockImplementation(() => {});
    const body = await ask({ llm: { model: `gpt-5-${stream}`, ...settings } });
    expect(body).toMatchObject({ max_completion_tokens: 50, seed: 9 });
    expect(body).not.toHaveProperty('top_p');
    expect(body).not.toHaveProperty('frequency_penalty');
    if (!stream) expect([...warn.mock.calls, ...console_.mock.calls].flat().join(' ')).toMatch(/llm\.top_p/);
    jest.restoreAllMocks();
  });
});

it('gives Claude its thinking back with the tool results', async () => {
  const thinking = { type: 'thinking', thinking: 'I need the time.', signature: 'sig' };
  server.setScript((_request, index) => (index ? { text: 'noon' } : {
    body: { content: [thinking, { type: 'tool_use', id: 't1', name: 'now', input: {} }], stop_reason: 'tool_use', usage: {} },
  }));
  const agent = make({ stream: false, model: 'anthropic/claude-haiku-4-5', reasoningEffort: 'low', tools: [function now() { return 'noon'; }] });
  await expect(agent.chat('time?')).resolves.toBe('noon');
  const [, second] = server.requests;
  expect(second.body.thinking).toEqual({ type: 'enabled', budget_tokens: 4000 });
  expect(second.messages[1].content[0]).toEqual(thinking);
});

it('gives the settings to a model object', async () => {
  const seen: any[] = [];
  const model = {
    providerId: 'mine', modelId: 'm',
    generateText: async (options: any) => { seen.push(options); return { text: 'ok', finishReason: 'stop', usage: {} }; },
    streamText: async () => { throw new Error('unused'); },
    generateObject: async () => { throw new Error('unused'); },
  };
  await make({ stream: false, llm: model, reasoningEffort: 'low' }).chat('q', undefined, undefined, { seed: 3 });
  expect(seen[0]).toMatchObject({ reasoningEffort: 'low', seed: 3 });
});

it('takes the options of a call right after the prompt', async () => {
  const agent = make({ stream: false, model: 'gpt-4o' });
  const answer: string = await agent.chat('q', { seed: 7, temperature: 0.1 });
  expect(answer).toBe('ok');
  expect(server.requests[0].body).toMatchObject({ seed: 7, temperature: 0.1 });
  server.setScript(() => ({ status: 400 }));
  const failed: string | null = await agent.chat('q', { errorsAsNull: true });
  expect(failed).toBeNull();
});

it("says that a model object does not use the agent's address", async () => {
  resetParityNotices();
  const { openai } = await import('../../../src/openai');
  const llm = openai('gpt-4o', { apiKey: 'k', baseURL: server.url });
  new Agent({ instructions: 'x', verbose: false, llm });
  expect(unhonouredOptions()).toEqual([]);
  new Agent({ instructions: 'x', verbose: false, llm, baseURL: 'http://127.0.0.1:9/v1' });
  expect(unhonouredOptions()).toEqual(['Agent.baseURL']);
});

it('says where a model setting written on the Agent belongs', async () => {
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
  make({ model: 'gpt-4o', maxTokens: 10 });
  expect(warn.mock.calls.flat().join(' ')).toContain('llm: { model');
  warn.mockRestore();
});

describe('through the AI SDK', () => {
  const ask = async (config: object) => {
    await new Agent({ instructions: 'x', verbose: false, stream: false, ...config } as any).chat('q', { seed: 7 });
    return server.requests[server.requests.length - 1].body;
  };

  it.each(['object', 'name'])('sends Claude and Gemini their own reasoning fields (model as %s)', async (as) => {
    process.env.PRAISONAI_BACKEND = 'ai-sdk';
    try {
      const { createAnthropic } = await import('@ai-sdk/anthropic');
      const { createGoogleGenerativeAI } = await import('@ai-sdk/google');
      const model = (vendor: string, id: string): object => {
        const baseURL = vendor === 'google' ? server.geminiUrl : server.url;
        if (as === 'name') return { model: `${vendor}/${id}`, baseURL, apiKey: 'test' };
        return { llm: vendor === 'google' ? createGoogleGenerativeAI({ baseURL, apiKey: 'test' })(id) : createAnthropic({ baseURL, apiKey: 'test' })(id) };
      };
      expect(await ask({ ...model('anthropic', 'claude-haiku-4-5'), reasoningEffort: 'low' }))
        .toMatchObject({ thinking: { type: 'enabled', budget_tokens: 4000 } });
      expect(await ask({ ...model('anthropic', 'claude-opus-5-6'), reasoningEffort: 'high' })).toMatchObject({ output_config: { effort: 'high' } });
      expect((await ask({ ...model('google', 'gemini-3.5-flash'), reasoningEffort: 'low' })).generationConfig)
        .toMatchObject({ seed: 7, thinkingConfig: { thinkingLevel: 'low' } });
    } finally {
      delete process.env.PRAISONAI_BACKEND;
    }
  });

  /** A provider with a request format of its own, which signs or answers for the exact body it wrote. */
  const askVendor = async (provider: string, authorization: string, config: object) => {
    const written: string[] = [];
    const { registerCustomProvider, unregisterCustomProvider } = await import('../../../src/llm/providers/ai-sdk/provider-map');
    registerCustomProvider(provider, (options) => (modelId: string) => ({
      specificationVersion: 'v3', provider, modelId, supportedUrls: {},
      doGenerate: async (call: any) => {
        const body = JSON.stringify({ messages: call.prompt, inferenceConfig: { maxTokens: call.maxOutputTokens }, random_seed: call.seed });
        written.push(body);
        await options!.fetch!(`${server.url}/chat/completions`, { method: 'POST', body, headers: { authorization } });
        return { content: [{ type: 'text', text: 'ok' }], finishReason: { unified: 'stop', raw: 'stop' }, usage: { inputTokens: {}, outputTokens: {} }, warnings: [] };
      },
    }));
    try {
      await ask({ apiKey: 'test', ...config });
    } finally {
      unregisterCustomProvider(provider);
    }
    return { written: written[0], sent: server.requests[0].rawBody };
  };

  it.each([
    ['amazon-bedrock', 'AWS4-HMAC-SHA256 Credential=x'], ['amazon-bedrock', 'Bearer x'], ['my-aws', 'AWS4-HMAC-SHA256 Credential=x'],
  ])('sends the body that %s wrote, with "%s"', async (provider, authorization) => {
    const { written, sent } = await askVendor(provider, authorization, {
      llm: { model: `${provider}/m`, seed: 7, maxTokens: 50 }, reasoningEffort: 'high', toolConfig: { parallel: false },
    });
    expect(sent).toBe(written);
    expect(JSON.parse(sent)).toMatchObject({ inferenceConfig: { maxTokens: 50 }, random_seed: 7 });
  });

  it('sends a seed and a token limit once, under the name that the vendor has for them', async () => {
    const { written, sent } = await askVendor('mistral', 'Bearer x', { llm: { model: 'mistral/m', maxTokens: 50 } });
    expect(JSON.parse(sent)).toEqual(JSON.parse(written));
  });

  it('says that Claude 5 takes no topP', async () => {
    process.env.PRAISONAI_BACKEND = 'ai-sdk';
    try {
      resetParityNotices();
      expect(await ask({ llm: { model: 'anthropic/claude-sonnet-5-5', topP: 0.5 }, baseURL: server.url, apiKey: 'test' })).not.toHaveProperty('top_p');
      expect(unhonouredOptions()).toContain('Agent.llm.topP');
    } finally {
      delete process.env.PRAISONAI_BACKEND;
    }
  });
});
