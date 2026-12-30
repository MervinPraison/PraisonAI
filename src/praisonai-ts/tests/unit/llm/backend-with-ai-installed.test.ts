/**
 * Installing the optional `ai` package must not change how an agent talks to
 * OpenAI, Claude or Gemini: those keep the built-in client, with the same
 * requests, unless the AI SDK is asked for.
 */
import { startModelServer, type ModelServer, type ScriptedReply } from '../../helpers/http-model-server';
import { alarm } from '../../helpers/wait';

let server: ModelServer;
const savedEnv = process.env;
const cleanEnv = Object.fromEntries(Object.entries(savedEnv).filter(([name]) => !/^(PRAISONAI|OPENAI|GOOGLE|GEMINI|ANTHROPIC)_/.test(name)));
beforeAll(async () => { server = await startModelServer(); });
beforeEach(() => {
  process.env = { ...cleanEnv };
  server.requests.length = 0;
});
afterAll(async () => {
  process.env = savedEnv;
  await server.close();
});

/** A fresh copy of the SDK, in a project with or without the `ai` package. */
function load(aiInstalled: boolean) {
  jest.resetModules();
  if (aiInstalled) jest.dontMock('ai');
  else jest.doMock('ai', () => { throw Object.assign(new Error("Cannot find module 'ai'"), { code: 'MODULE_NOT_FOUND' }); });
  return {
    Agent: require('../../../src/agent/simple').Agent as typeof import('../../../src/agent/simple').Agent,
    resolver: require('../../../src/llm/backend-resolver') as typeof import('../../../src/llm/backend-resolver'),
    providers: require('../../../src/llm/providers') as typeof import('../../../src/llm/providers'),
    embeddings: require('../../../src/llm/embeddings') as typeof import('../../../src/llm/embeddings'),
  };
}
type Sdk = ReturnType<typeof load>;

const weather = {
  name: 'weather', description: 'Weather', execute: async () => 'sunny',
  parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
};
const outputSchema = { type: 'object', properties: { a: { type: 'string' } }, required: ['a'], additionalProperties: false };
const toolRound: ScriptedReply[] = [{ tools: [{ id: 'call_1', name: 'weather', args: { city: 'Paris' } }] }, { text: 'Sunny.' }];

const MODELS = [
  ['openai/gpt-4o-mini', () => server.url],
  ['anthropic/claude-3-5-sonnet-latest', () => server.url],
  ['google/gemini-3.8-flash', () => server.geminiUrl],
] as const;

const settings = (baseURL: string) => ({ instructions: 'Be brief.', verbose: false, apiKey: 'given-key', baseURL });

const CASES: Record<string, { options: object; call?: object; script: ScriptedReply[] }> = {
  'a plain call': { options: { stream: false }, script: [{ text: 'hello' }] },
  'a stream': { options: { stream: true }, script: [{ text: 'hello' }] },
  tools: { options: { stream: false, tools: [weather] }, script: toolRound },
  'streamed tools': { options: { stream: true, tools: [weather] }, script: toolRound },
  'a forced tool': { options: { stream: false, tools: [weather] }, call: { toolChoice: 'required' }, script: [{ text: 'hello' }] },
  'structured output': { options: { stream: false, outputSchema }, script: [{ text: '{"a":"x"}' }] },
};

/** What every case sends for every model, in one copy of the SDK. */
async function sentBy({ Agent }: Sdk) {
  const sent: Record<string, unknown[]> = {};
  for (const [llm, baseURL] of MODELS) {
    for (const [name, { options, call, script }] of Object.entries(CASES)) {
      server.setScript(script);
      const from = server.requests.length;
      const agent = new Agent({ ...settings(baseURL()), llm, ...options } as any);
      await agent.chat('hi', undefined, undefined, call as any);
      sent[`${llm}: ${name}`] = server.requests.slice(from).map(({ path, body }) => ({ path, body }));
      expect(agent.getBackendSource()).not.toBe('ai-sdk');
      expect(sent[`${llm}: ${name}`]).toHaveLength(script.length);
    }
  }
  return sent;
}

/** What an agent says for providers whose package is not on npm, and for a name nobody knows. */
async function refusals({ Agent }: Sdk) {
  const messages: string[] = [];
  for (const llm of ['zhipu/glm', 'jina/m', 'opnai/m']) {
    const agent = new Agent({ instructions: 'x', verbose: false, stream: false, llm, apiKey: 'k' });
    messages.push(await agent.chat('hi').then(() => 'answered', (error) => error.message));
  }
  return messages;
}

let sdk: Sdk;
let refusedWithout: string[];
let without: Record<string, unknown[]>;
beforeAll(async () => {
  process.env = { ...cleanEnv };
  const bare = load(false);
  expect(await bare.resolver.isAISDKAvailable()).toBe(false);
  without = await sentBy(bare);
  refusedWithout = await refusals(bare);
  sdk = load(true);
});

it('sends the same requests with and without the `ai` package', async () => {
  expect(await sdk.resolver.isAISDKAvailable()).toBe(true);
  expect(await sentBy(sdk)).toEqual(without);
});

it('says what to do about a provider whose package does not exist, with and without `ai`', async () => {
  for (const [zhipu, jina, unknown] of [await refusals(sdk), refusedWithout]) {
    expect(zhipu).toMatch(/'@ai-sdk\/zhipu' is not on npm\. If the service is OpenAI-compatible, pass its baseURL/);
    expect(jina).toMatch(/'@ai-sdk\/jina' is not on npm/);
    expect(unknown).toMatch(/opnai/);
    for (const message of [zhipu, jina, unknown]) expect(message).not.toMatch(/npm install/);
  }
});

it('embeds the same way too', async () => {
  const vector = { data: [{ index: 0, embedding: [1, 2] }], usage: { prompt_tokens: 1, total_tokens: 1 } };
  server.setScript(() => ({ body: vector }));
  await sdk.embeddings.embed('a', { apiKey: 'k', baseUrl: server.url, dimensions: 2 });
  await sdk.embeddings.embed('a', { apiKey: 'k', baseUrl: server.url, dimensions: 2, backend: 'native' });
  expect(server.requests).toHaveLength(2);
  expect(server.requests[0].body).toEqual(server.requests[1].body);
});

it('embeds more texts than fit in one request, and reads plain numbers', async () => {
  const texts = Array.from({ length: 2050 }, (_, i) => String(i));
  server.setScript(({ body }) => ({
    body: {
      data: body.input.map((text: string, index: number) => ({ index, embedding: [Number(text)] })),
      usage: { prompt_tokens: 1, total_tokens: body.input.length },
    },
  }));
  const { embeddings, usage } = await sdk.embeddings.embedMany(texts, { apiKey: 'k', baseUrl: server.url });
  expect(embeddings).toEqual(texts.map((text) => [Number(text)]));
  expect(usage).toEqual({ tokens: 2050 });
  expect(server.requests.map(({ body }) => body.input.length)).toEqual([2048, 2]);
});

describe.each(MODELS)('%s', (llm, baseURL) => {
  it('honours a token limit and a forced tool', async () => {
    server.setScript([{ text: 'hello' }]);
    const { Agent } = sdk;
    await new Agent({ ...settings(baseURL()), llm: { model: llm, maxTokens: 77 }, stream: false, tools: [weather] } as any)
      .chat('hi', undefined, undefined, { toolChoice: 'weather' });
    const { body } = server.requests[0];
    expect(body.max_tokens ?? body.generationConfig.maxOutputTokens).toBe(77);
    expect(body.tool_choice ?? body.toolConfig).toEqual(
      llm.startsWith('openai') ? { type: 'function', function: { name: 'weather' } }
        : llm.startsWith('anthropic') ? { type: 'tool', name: 'weather' }
          : { functionCallingConfig: { mode: 'ANY', allowedFunctionNames: ['weather'] } }
    );
  });

  it('sends requests through a given fetch', async () => {
    server.setScript([{ text: 'hello' }, { text: 'hello' }, { text: '{"a":"x"}' }]);
    const { Agent } = sdk;
    const own = ((url: any, init: any) => {
      const headers = new Headers(init.headers);
      headers.set('x-own', 'yes');
      return fetch(url, { ...init, headers });
    }) as typeof fetch;
    for (const options of [{ stream: false }, { stream: true }, { stream: false, outputSchema }]) {
      await new Agent({ ...settings(baseURL()), llm, fetch: own, ...options } as any).chat('hi');
    }
    expect(server.requests.map((request) => request.headers['x-own'])).toEqual(['yes', 'yes', 'yes']);
  });

  it('uses the AI SDK when it is asked for', async () => {
    const { resolver } = sdk;
    process.env.OPENAI_API_KEY = process.env.ANTHROPIC_API_KEY = process.env.GOOGLE_API_KEY = 'k';
    expect((await resolver.resolveBackend(llm)).source).toBe('native');
    expect(resolver.resolveBackendSync(llm).source).toBe('native');
    expect((await resolver.resolveBackend(llm, { backend: 'ai-sdk' })).source).toBe('ai-sdk');
    process.env.PRAISONAI_BACKEND = 'ai-sdk';
    expect((await resolver.resolveBackend(llm)).source).toBe('ai-sdk');
    expect(resolver.resolveBackendSync(llm).source).toBe('ai-sdk');
  });

  it('uses a provider registered with the AI SDK under that name', async () => {
    const { resolver, providers } = sdk;
    const { unregisterCustomProvider } = require('../../../src/llm/providers/ai-sdk/provider-map');
    providers.registerAISDKCustomProvider(llm.split('/')[0], () => ({}));
    try {
      expect((await resolver.resolveBackend(llm)).source).toBe('ai-sdk');
    } finally {
      unregisterCustomProvider(llm.split('/')[0]);
    }
  });

  it('gives up after `timeout`', async () => {
    server.setScript([{ hang: true }]);
    const { providers } = sdk;
    const provider = providers.createProvider(llm, { apiKey: 'k', baseUrl: baseURL(), timeout: 40, maxRetries: 0 });
    const time = alarm(40);
    const run = expect(provider.generateText({ messages: [{ role: 'user', content: 'hi' }] }))
      // The second is openai 6 in jest, where it does not recognise the abort error.
      .rejects.toThrow(/timed out|connection error/i);
    await server.waitForRequests(1);
    await time.ring();
    time.restore();
    await run;
    await server.waitForAborts(1);
  });
});

describe('which client serves a model', () => {
  it('is the one added with registerProvider, for a name the AI SDK also knows', async () => {
    const { resolver, providers } = sdk;
    class Mine { providerId = 'mine'; constructor(public modelId: string) {} }
    providers.registerProvider('mistral', Mine as any);
    try {
      expect((await resolver.resolveBackend('mistral/m')).provider.providerId).toBe('mine');
      expect(resolver.resolveBackendSync('mistral/m').provider.providerId).toBe('mine');
    } finally {
      providers.unregisterProvider('mistral');
    }
  });

  it('is the AI SDK for a provider without a built-in client, or a name that means one', async () => {
    const { resolver } = sdk;
    expect((await resolver.resolveBackend('mistral/m')).source).toBe('ai-sdk');
    expect((await resolver.resolveBackend('mistral-large', { config: { apiKey: 'k' } })).source).toBe('ai-sdk');
  });

  it('says which key is missing', async () => {
    const { resolver } = sdk;
    const failure = resolver.resolveBackend('anthropic/m');
    await expect(failure).rejects.toThrow(/ANTHROPIC_API_KEY/);
    await expect(failure).rejects.toThrow(expect.objectContaining({ message: expect.not.stringContaining('npm install') }));
  });
});

describe('addresses and keys', () => {
  const messages = [{ role: 'user' as const, content: 'hi' }];

  it.each(['', '/', '/v1', '/v1/'])('takes a Claude address ending in "%s"', async (suffix) => {
    server.setScript([{ text: 'hello' }, { text: 'hello' }]);
    const { providers } = sdk;
    await providers.createProvider('anthropic/m', { apiKey: 'k', baseUrl: server.origin + suffix }).generateText({ messages });
    process.env.ANTHROPIC_BASE_URL = server.origin + suffix;
    await providers.createProvider('anthropic/m', { apiKey: 'k' }).generateText({ messages });
    expect(server.requests.map((request) => request.path)).toEqual(['/v1/messages', '/v1/messages']);
  });

  it.each(['GOOGLE_API_KEY', 'GEMINI_API_KEY', 'GOOGLE_GENERATIVE_AI_API_KEY'])('knows Gemini is available from %s', async (name) => {
    process.env[name] = 'env-key';
    server.setScript([{ text: 'hello' }]);
    const { providers } = sdk;
    expect(providers.isProviderAvailable('gemini')).toBe(true);
    await providers.createProvider('google/m', { baseUrl: server.geminiUrl }).generateText({ messages });
    expect(server.requests[0].headers['x-goog-api-key']).toBe('env-key');
  });
});

describe('options of the built-in clients', () => {
  const options = {
    messages: [{ role: 'user' as const, content: 'hi' }],
    tools: [{ name: 'weather', parameters: weather.parameters }],
  };

  it.each([
    ['none', { type: 'none' }, { functionCallingConfig: { mode: 'NONE' } }],
    ['required', { type: 'any' }, { functionCallingConfig: { mode: 'ANY' } }],
    ['auto', undefined, undefined],
  ] as const)('tool choice %s, whole and streamed', async (toolChoice, claude, gemini) => {
    server.setScript(() => ({ text: 'hello' }));
    const { providers } = sdk;
    for (const [model, baseUrl] of [['anthropic/m', server.url], ['google/m', server.geminiUrl]]) {
      const provider = providers.createProvider(model, { apiKey: 'k', baseUrl });
      await provider.generateText({ ...options, toolChoice });
      for await (const _ of await provider.streamText({ ...options, toolChoice }));
    }
    expect(server.requests.map(({ body }) => body.tool_choice ?? body.toolConfig)).toEqual([claude, claude, gemini, gemini]);
  });

  // https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools#forcing-tool-use
  it('asks for a tool call on Claude models that refuse a forced one', async () => {
    server.setScript(() => ({ text: 'hello' }));
    const send = async (model: string, toolChoice: any, system?: string) => {
      const provider = sdk.providers.createProvider(`anthropic/${model}`, { apiKey: 'k', baseUrl: server.url });
      await provider.generateText({ ...options, toolChoice, messages: [...(system ? [{ role: 'system' as const, content: system }] : []), ...options.messages] });
      return server.requests[server.requests.length - 1].body;
    };
    const named = { type: 'function', function: { name: 'weather' } };
    for (const model of ['claude-sonnet-5-5', 'claude-opus-5-6', 'claude-fable-5-1']) {
      expect((await send(model, 'required')).tool_choice).toBeUndefined();
      const body = await send(model, named, 'Be brief.');
      expect(body.tool_choice).toBeUndefined();
      expect(body.system).toBe('Be brief.\n\nCall the `weather` tool before you answer.');
      expect((await send(model, 'none')).tool_choice).toEqual({ type: 'none' });
    }
    for (const model of ['claude-opus-5', 'claude-haiku-5-5', 'claude-sonnet-4-6', 'claude-sonnet-4-20250514']) {
      expect((await send(model, named, 'Be brief.'))).toMatchObject({ tool_choice: { type: 'tool', name: 'weather' }, system: 'Be brief.' });
    }
  });

  it('sends Gemini the penalties and reports streamed tool calls', async () => {
    server.setScript(() => ({ tools: [{ id: 'call_1', name: 'weather', args: { city: 'Paris' } }] }));
    const { providers } = sdk;
    for (const [model, baseUrl] of [['anthropic/m', server.url], ['google/m', server.geminiUrl]]) {
      const calls: string[] = [];
      const provider = providers.createProvider(model, { apiKey: 'k', baseUrl });
      const stream = await provider.streamText({
        ...options, frequencyPenalty: 0.3, presencePenalty: 0.4, onToolCall: (call) => { calls.push(call.function.name); },
      });
      for await (const _ of stream);
      expect(calls).toEqual(['weather']);
    }
    expect(server.requests[1].body.generationConfig).toMatchObject({ frequencyPenalty: 0.3, presencePenalty: 0.4 });
  });

  it('describes a zod schema to the model as JSON Schema', async () => {
    const { z } = require('zod');
    server.setScript(() => ({ text: '{"a":"x"}' }));
    const { providers } = sdk;
    for (const [model, baseUrl] of [['anthropic/m', server.url], ['google/m', server.geminiUrl]]) {
      const provider = providers.createProvider(model, { apiKey: 'k', baseUrl });
      const { object } = await provider.generateObject({ messages: options.messages, schema: z.object({ a: z.string() }) });
      expect(object).toEqual({ a: 'x' });
    }
    for (const { body } of server.requests) {
      expect(JSON.stringify(body.system ?? body.systemInstruction)).toMatch(/properties/);
      expect(JSON.stringify(body)).not.toMatch(/_def/);
    }
  });
});

it('asks your own server at OPENAI_BASE_URL for a bare name of any vendor, as Agent does', async () => {
  server.setScript(() => ({ text: 'hello' }));
  Object.assign(process.env, { OPENAI_BASE_URL: server.url, OPENAI_API_KEY: 'given-key' });
  const names = ['mistral-small', 'llama-3.3-70b-versatile', 'command-r', 'gpt-6-luna'];
  for (const aiInstalled of [true, false]) {
    const { resolver } = load(aiInstalled);
    for (const model of names) {
      const provider = await resolver.providerFor(model, {});
      expect((await provider.generateText({ messages: [{ role: 'user', content: 'Hi' }] })).text).toBe('hello');
    }
  }
  expect(server.requests.map(({ body }) => body.model)).toEqual([...names, ...names]);
});
