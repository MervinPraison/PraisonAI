/**
 * An explicit apiKey and baseURL reach the wire for every provider, and
 * `ollama/<model>` talks to a local server with no extra package and no key.
 * Everything goes over a real local HTTP server. Provider packages that are not
 * dev dependencies are stood in for with the same export names they ship.
 */
jest.unmock('openai');

import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { Agent } from '../../../src/agent/simple';
import { resolveBackend, resolveBackendSync, isAISDKAvailable } from '../../../src/llm/backend-resolver';
import { registerProvider, unregisterProvider } from '../../../src/llm/providers';
import { createAISDKProvider, getInstallHint, validateProviderApiKey } from '../../../src/llm/providers/ai-sdk/provider-map';
import { AISDK_PROVIDERS } from '../../../src/llm/providers/ai-sdk';
import { resolveLocalServer } from '../../../src/llm/local-server';

// Like the real packages: a create function, and a ready-made instance that
// only knows the vendor's public address and the environment key.
function mockPackage(factoryName: string, instanceName: string) {
  const { createOpenAICompatible } = jest.requireActual('@ai-sdk/openai-compatible');
  const create = (options: any = {}) =>
    createOpenAICompatible({ name: instanceName, baseURL: 'http://public-vendor.invalid/v1', apiKey: 'env-key', ...options });
  return { [factoryName]: create, [instanceName]: create() };
}
jest.mock('@ai-sdk/deepseek', () => mockPackage('createDeepSeek', 'deepseek'), { virtual: true });
jest.mock('@ai-sdk/togetherai', () => mockPackage('createTogetherAI', 'togetherai'), { virtual: true });
jest.mock('@ai-sdk/deepinfra', () => mockPackage('createDeepInfra', 'deepinfra'), { virtual: true });
jest.mock('@openrouter/ai-sdk-provider', () => mockPackage('createOpenRouter', 'openrouter'), { virtual: true });
jest.mock('@ai-sdk/mistral', () => mockPackage('createMistral', 'mistral'), { virtual: true });
// A package with a ready-made instance and no create function.
jest.mock('@ai-sdk/cerebras', () => ({ cerebras: () => ({}) }), { virtual: true });
jest.mock('@ai-sdk/amazon-bedrock', () => ({ createAmazonBedrock: () => () => ({}) }), { virtual: true });
jest.mock('ai/package.json', () => ({
  get version() { return mockAIVersion ?? jest.requireActual('ai/package.json').version; },
}));
let mockAIVersion: string | undefined;

interface Seen { path: string; key: string | undefined; model?: string }
const seen: Seen[] = [];
let server: http.Server;
let origin: string;

beforeAll(async () => {
  server = http.createServer(async (req, res) => {
    let raw = '';
    for await (const part of req) raw += part;
    const body = JSON.parse(raw);
    const path = req.url!.split('?')[0];
    const key = req.headers.authorization?.replace('Bearer ', '') ?? req.headers['x-api-key'] ?? req.headers['x-goog-api-key'];
    seen.push({ path, key: key as string | undefined, model: body.model });
    res.writeHead(200, { 'content-type': 'application/json' });
    if (path.endsWith('/messages')) {
      res.end(JSON.stringify({
        id: 'm', type: 'message', role: 'assistant', model: 'm', stop_reason: 'end_turn', stop_sequence: null,
        content: [{ type: 'text', text: 'hello' }], usage: { input_tokens: 1, output_tokens: 1 },
      }));
    } else if (path.endsWith(':generateContent')) {
      res.end(JSON.stringify({
        candidates: [{ content: { role: 'model', parts: [{ text: 'hello' }] }, finishReason: 'STOP' }],
        usageMetadata: { promptTokenCount: 1, candidatesTokenCount: 1, totalTokenCount: 2 },
      }));
    } else {
      res.end(JSON.stringify({
        id: 'c', object: 'chat.completion', created: 1, model: 'm',
        choices: [{ index: 0, message: { role: 'assistant', content: 'hello' }, finish_reason: 'stop' }],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      }));
    }
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  origin = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

afterAll(() => new Promise<void>((resolve) => {
  server.close(() => resolve());
  server.closeAllConnections();
}));

const savedEnv = process.env;
beforeEach(() => {
  seen.length = 0;
  mockAIVersion = undefined;
  process.env = { ...savedEnv };
  for (const name of Object.keys(process.env)) {
    if (/^(OLLAMA|LM_STUDIO|PRAISONAI|OPENAI|GOOGLE|GEMINI|ANTHROPIC|GROQ|COHERE)_/.test(name)) delete process.env[name];
  }
});
afterAll(() => { process.env = savedEnv; });

const chat = (options: object) =>
  new Agent({ instructions: 'x', verbose: false, stream: false, ...options } as any).chat('hi');

describe('explicit apiKey and baseURL', () => {
  it.each([
    ['anthropic', '/v1', '/v1/messages'],
    ['google', '/v1beta', '/v1beta/models/m:generateContent'],
    ['gemini', '/v1beta', '/v1beta/models/m:generateContent'],
    ['deepseek', '/v1', '/v1/chat/completions'],
    ['togetherai', '/v1', '/v1/chat/completions'],
    ['deepinfra', '/v1', '/v1/chat/completions'],
    ['openrouter', '/v1', '/v1/chat/completions'],
    ['openai-compatible', '/v1', '/v1/chat/completions'],
  ])('%s sends the given key to the given address', async (provider, base, path) => {
    await expect(chat({ llm: `${provider}/m`, apiKey: 'given-key', baseURL: origin + base })).resolves.toBe('hello');
    expect(seen).toEqual([expect.objectContaining({ path, key: 'given-key' })]);
  });

  it.each([
    ['https://api.openai.com/v1', '/v1/responses'],
    ['https://eu.api.openai.com/v1', '/v1/responses'],
    ['https://api.openai.com.gateway.test/v1', '/v1/chat/completions'],
    ['http://gateway.test/v1', '/v1/chat/completions'],
  ])('asks OpenAI itself for Responses and other servers for chat completions: %s', async (baseUrl, path) => {
    const urls: string[] = [];
    const fetch = (async (url: string | URL) => {
      urls.push(String(url));
      return new Response('{"error":{"message":"stop here"}}', { status: 400, headers: { 'content-type': 'application/json' } });
    }) as typeof globalThis.fetch;
    const { provider } = await resolveBackend('openai/gpt-6.2-sol', { backend: 'ai-sdk', config: { apiKey: 'given-key', baseUrl, fetch } });
    await expect(provider.generateText({ messages: [{ role: 'user', content: 'hi' }] })).rejects.toThrow();
    expect(urls).toEqual([new URL(path, baseUrl).href]);
  });

  it('applies to a model name whose provider is inferred', async () => {
    const { provider } = await resolveBackend('mistral-large', { config: { apiKey: 'given-key', baseUrl: `${origin}/v1` } });
    await provider.generateText({ messages: [{ role: 'user', content: 'hi' }] });
    expect(seen).toEqual([{ path: '/v1/chat/completions', key: 'given-key', model: 'mistral-large' }]);
  });

  it('applies through resolveBackendSync', async () => {
    await isAISDKAvailable();
    const { provider, source } = resolveBackendSync('deepseek/m', { config: { apiKey: 'given-key', baseUrl: `${origin}/v1` } });
    expect(source).toBe('ai-sdk');
    await provider.generateText({ messages: [{ role: 'user', content: 'hi' }] });
    expect(seen).toEqual([expect.objectContaining({ key: 'given-key' })]);
  });

  it.each(['GOOGLE_API_KEY', 'GEMINI_API_KEY', 'GOOGLE_GENERATIVE_AI_API_KEY'])('google accepts %s', async (name) => {
    process.env[name] = 'env-google';
    await chat({ llm: 'google/m', baseURL: `${origin}/v1beta` });
    expect(seen).toEqual([expect.objectContaining({ key: 'env-google' })]);
  });

  it('refuses when the package cannot take the options, instead of dropping them', async () => {
    await expect(createAISDKProvider('cerebras', { apiKey: 'k', baseURL: origin })).rejects.toThrow(/apiKey, baseURL cannot be applied/);
    await expect(createAISDKProvider('cerebras')).resolves.toBeDefined();
    await expect(createAISDKProvider('openai-compatible', { apiKey: 'k' })).rejects.toThrow(/needs a baseURL/);
    mockAIVersion = '4.3.19';
    await expect(createAISDKProvider('amazon-bedrock', { apiKey: 'k' })).rejects.toThrow(/AI SDK 5 on \(installed: 4\.3\.19\)/);
    await expect(createAISDKProvider('amazon-bedrock', { baseURL: origin })).resolves.toBeDefined();
  });
});

describe('ollama/ and lm-studio/', () => {
  const llama = [{ path: '/v1/chat/completions', key: 'ollama', model: 'llama3.2' }];

  it('chats through the built-in client with no key and never sends OPENAI_API_KEY', async () => {
    process.env.OPENAI_API_KEY = 'openai-secret';
    process.env.OLLAMA_HOST = origin.replace('http://', '');
    const agent = new Agent({ instructions: 'x', llm: 'ollama/llama3.2', verbose: false, stream: false });
    await expect(agent.chat('hi')).resolves.toBe('hello');
    expect(agent.getBackendSource()).toBe('native');
    expect(seen).toEqual(llama);
  });

  it('is what an agent uses when only OLLAMA_HOST is set', async () => {
    process.env.OLLAMA_HOST = origin;
    await expect(chat({})).resolves.toBe('hello');
    expect(seen).toEqual(llama);
  });

  it.each(['', '/', '/v1', '/api'])('accepts baseURL ending in "%s"', async (suffix) => {
    await expect(chat({ llm: 'ollama/llama3.2', baseURL: origin + suffix })).resolves.toBe('hello');
    expect(seen).toEqual(llama);
  });

  it('works when the AI SDK is asked for, and for LM Studio', async () => {
    process.env.PRAISONAI_BACKEND = 'ai-sdk';
    await expect(chat({ llm: 'ollama/llama3.2', baseURL: origin })).resolves.toBe('hello');
    delete process.env.PRAISONAI_BACKEND;
    process.env.LM_STUDIO_BASE_URL = `${origin}/v1`;
    await expect(chat({ llm: 'lmstudio/m', apiKey: 'given-key' })).resolves.toBe('hello');
    expect(seen).toEqual([...llama, { path: '/v1/chat/completions', key: 'given-key', model: 'm' }]);
    expect(validateProviderApiKey('ollama')).toBe(true);
  });

  it('leaves a provider the caller registered under that name in charge', async () => {
    class Mine {
      providerId = 'mine';
      constructor(public modelId: string) {}
    }
    registerProvider('ollama', Mine as any);
    try {
      const { provider } = await resolveBackend('ollama/x', { backend: 'native' });
      expect(provider.providerId).toBe('mine');
    } finally {
      unregisterProvider('ollama');
    }
    expect((await resolveBackend('ollama/x')).provider.providerId).toBe('ollama');
  });

  it.each([
    [undefined, 'http://127.0.0.1:11434/v1'],
    ['gpu-box', 'http://gpu-box:11434/v1'],
    ['gpu-box:9000', 'http://gpu-box:9000/v1'],
    ['0.0.0.0', 'http://127.0.0.1:11434/v1'],
    ['http://0.0.0.0:9000', 'http://127.0.0.1:9000/v1'],
    [':9000', 'http://127.0.0.1:9000/v1'],
    ['9000', 'http://127.0.0.1:9000/v1'],
    ['[::1]:9000', 'http://[::1]:9000/v1'],
    // A full URL keeps the port of its scheme, as in Python and Ollama itself.
    ['http://gpu-box', 'http://gpu-box/v1'],
    ['https://gateway/ollama/', 'https://gateway/ollama/v1'],
  ])('reads OLLAMA_HOST=%s as %s', (value, expected) => {
    if (value) process.env.OLLAMA_HOST = value;
    expect(resolveLocalServer('ollama').baseURL).toBe(expected);
  });
});

describe('a reflection model of another provider', () => {
  const env = { ...process.env };
  afterEach(() => { process.env = { ...env }; });

  it.each([
    ['anthropic/claude-x', 'env-openai-key'],
    ['openai/gpt-x', 'agent-key'],
  ])('with an agent on %s uses the key %s', async (llm, key) => {
    process.env.OPENAI_API_KEY = 'env-openai-key';
    process.env.OPENAI_BASE_URL = `${origin}/v1`;
    process.env.ANTHROPIC_BASE_URL = `${origin}/v1`;
    seen.length = 0;
    const agent = new Agent({ instructions: 'x', llm, apiKey: 'agent-key', verbose: false, stream: false, reflection: { llm: 'gpt-4o-mini' } } as any);
    await agent.chat('hi');
    const critique = seen.filter((call) => call.model === 'gpt-4o-mini');
    expect(critique.length).toBeGreaterThan(0);
    expect(new Set(critique.map((call) => call.key))).toEqual(new Set([key]));
  });
});

describe('install hints', () => {
  it('names only packages from our own list that exist', async () => {
    expect(getInstallHint('deepseek')).toContain('npm install ai @ai-sdk/deepseek');
    expect(getInstallHint('claude')).toContain('npm install ai @ai-sdk/anthropic');
    for (const id of ['opnai', 'clarifai', '__proto__', 'constructor']) {
      expect(getInstallHint(id)).not.toContain('npm install');
    }
    await expect(resolveBackend('opnai/x', { backend: 'native' })).rejects.toThrow(
      expect.objectContaining({ message: expect.not.stringContaining('npm install') })
    );
    expect(AISDK_PROVIDERS.ollama.package).toBe('@ai-sdk/openai-compatible');
  });
});
