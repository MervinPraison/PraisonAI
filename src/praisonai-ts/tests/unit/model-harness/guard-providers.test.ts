/**
 * allowModelRequests(false) must stop every provider before a socket opens.
 * The trap counts connection attempts of the whole process.
 */
jest.unmock('openai');

import net from 'node:net';
import { allowModelRequests, ModelRequestBlocked, noModelRequests } from '../../../src/model-harness/guard';
import { OpenAIService } from '../../../src/llm/openai';
import { OpenAIProvider } from '../../../src/llm/providers/openai';
import { AnthropicProvider } from '../../../src/llm/providers/anthropic';
import { GoogleProvider } from '../../../src/llm/providers/google';
import { AISDKBackend } from '../../../src/llm/providers/ai-sdk/backend';
import { embed, embedMany } from '../../../src/llm/embeddings';
import { BaseLLM } from '../../../src/llm';
import { MockLanguageModelV3 } from 'ai/test';
import { generateText, streamText } from '../../../src/ai/generate-text';
import { generateObject, streamObject } from '../../../src/ai/generate-object';
import * as aiEmbed from '../../../src/ai/embed';
import { generateImage } from '../../../src/ai/generate-image';
import { generateSpeech, transcribe } from '../../../src/ai/speech';
import { ImageAgent } from '../../../src/agent/image';
import { Agent } from '../../../src/agent/simple';
import type { LLMProvider } from '../../../src/llm/providers/types';

// Accepts and drops every connection. Its port is set before any call runs.
const listener = net.createServer((socket) => socket.destroy());
let origin = '';
const savedBaseUrl = process.env.OPENAI_BASE_URL;
const messages = [{ role: 'user' as const, content: 'hi' }];
const schema = { type: 'object', properties: { a: { type: 'string' } } };

const drain = async (stream: AsyncIterable<unknown>) => { for await (const _ of stream) { /* drain */ } };

const service = () => new OpenAIService('gpt-4o-mini', { apiKey: 'test', baseURL: `${origin}/v1` });
const anthropic = () => new AnthropicProvider('claude-x', { apiKey: 'test', baseUrl: origin });
const google = () => new GoogleProvider('gemini-x', { apiKey: 'test', baseUrl: origin });
const aiSdk = () => new AISDKBackend('anthropic/claude-x', { providers: { anthropic: { apiKey: 'test', baseURL: origin } } });
const openai = () => new OpenAIProvider('gpt-4o-mini', { apiKey: 'test', baseUrl: `${origin}/v1` });

const llm = () => new BaseLLM({ model: 'gpt-4o-mini', apiKey: 'test', baseURL: `${origin}/v1` });

const providerCalls = (name: string, make: () => LLMProvider): Array<[string, () => Promise<unknown>]> => [
  [`${name}.generateText`, () => make().generateText({ messages })],
  [`${name}.streamText`, async () => drain(await make().streamText({ messages }))],
  [`${name}.generateObject`, () => make().generateObject({ messages, schema })],
];

const CALLS: Array<[string, () => Promise<unknown>]> = [
  ['OpenAIService.generateText', () => service().generateText('hi')],
  ['OpenAIService.generateChat', () => service().generateChat(messages)],
  ['OpenAIService.streamText', () => service().streamText('hi', '', 0.7, () => {})],
  ['OpenAIService.streamChat', () => service().streamChat(messages, 0.7, () => {})],
  ['OpenAIService.streamChatWithTools', () => service().streamChatWithTools(messages)],
  ['OpenAIService.chatCompletion', () => service().chatCompletion(messages)],
  ...providerCalls('AnthropicProvider', anthropic),
  ...providerCalls('GoogleProvider', google),
  ...providerCalls('AISDKBackend', aiSdk),
  ...providerCalls('OpenAIProvider', openai),
  ['BaseLLM.generate', () => llm().generate('hi')],
  ['BaseLLM.generateStream', async () => drain(llm().generateStream('hi'))],
  ...(['ai-sdk', 'native', 'auto'] as const).flatMap((backend): Array<[string, () => Promise<unknown>]> => [
    [`embed (${backend})`, () => embed('hi', { backend })],
    [`embedMany (${backend})`, () => embedMany(['hi'], { backend })],
  ]),
  ['ai generateText', () => generateText({ model: 'gpt-4o-mini', prompt: 'hi', maxRetries: 0 })],
  ['ai streamText', async () => drain((await streamText({ model: 'gpt-4o-mini', prompt: 'hi', maxRetries: 0 })).textStream)],
  ['ai generateObject', () => generateObject({ model: 'gpt-4o-mini', prompt: 'hi', schema, maxRetries: 0 })],
  ['ai streamObject', async () => drain((await streamObject({ model: 'gpt-4o-mini', prompt: 'hi', schema, maxRetries: 0 })).partialObjectStream)],
  ['ai embed', () => aiEmbed.embed({ model: 'text-embedding-3-small', value: 'hi', maxRetries: 0 })],
  ['ai embedMany', () => aiEmbed.embedMany({ model: 'text-embedding-3-small', values: ['hi'], maxRetries: 0 })],
  ['ai generateImage', () => generateImage({ model: 'dall-e-3', prompt: 'hi', maxRetries: 0 })],
  ['ImageAgent.generate', () => new ImageAgent().generate({ prompt: 'hi' })],
  ['Agent.chat', () => new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: `${origin}/v1`, verbose: false }).chat('hi')],
];

describe('allowModelRequests(false)', () => {
  let connect: jest.SpyInstance;

  beforeAll(async () => {
    await new Promise<void>((resolve) => listener.listen(0, '127.0.0.1', resolve));
    origin = `http://127.0.0.1:${(listener.address() as net.AddressInfo).port}`;
    process.env.OPENAI_BASE_URL = `${origin}/v1`;
  });
  afterAll(async () => {
    if (savedBaseUrl === undefined) delete process.env.OPENAI_BASE_URL;
    else process.env.OPENAI_BASE_URL = savedBaseUrl;
    await new Promise((resolve) => listener.close(resolve));
  });

  beforeEach(() => {
    connect = jest.spyOn(net.Socket.prototype, 'connect');
    jest.spyOn(console, 'error').mockImplementation(() => {});
    jest.spyOn(console, 'warn').mockImplementation(() => {});
  });
  afterEach(() => {
    allowModelRequests(true);
    jest.restoreAllMocks();
  });

  it.each(CALLS)('blocks %s without opening a socket', async (_name, call) => {
    allowModelRequests(false);
    await expect(call()).rejects.toBeInstanceOf(ModelRequestBlocked);
    expect(connect).not.toHaveBeenCalled();
  });

  it.each<[string, () => Promise<unknown>]>([
    ['generateSpeech', () => generateSpeech({ model: 'tts-1', text: 'hi' })],
    ['transcribe', () => transcribe({ model: 'openai/whisper-1', audio: new Uint8Array(4) })],
  ])('blocks %s before the request', async (_name, call) => {
    // These two always call api.openai.com, so the request itself is replaced.
    const request = jest.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('offline'));
    allowModelRequests(false);
    await expect(call()).rejects.toBeInstanceOf(ModelRequestBlocked);
    expect(request).not.toHaveBeenCalled();
  });

  it.each<[string, (options: any) => Promise<unknown>]>([
    ['generateText', generateText],
    ['streamText', streamText],
  ])('blocks %s with a model object from a provider package', async (_name, call) => {
    const { createOpenAI } = await import('@ai-sdk/openai');
    const model: any = createOpenAI({ apiKey: 'test', baseURL: origin }).chat('gpt-x');
    allowModelRequests(false);
    await expect(call({ model, prompt: 'hi', maxRetries: 0 })).rejects.toBeInstanceOf(ModelRequestBlocked);
    expect(connect).not.toHaveBeenCalled();
  });

  it('leaves a mock model object alone, since tests pass scripted ones', async () => {
    const model: any = new MockLanguageModelV3({
      doGenerate: async () => ({
        content: [{ type: 'text', text: 'scripted' }],
        finishReason: { unified: 'stop', raw: 'stop' },
        usage: { inputTokens: { total: 1 }, outputTokens: { total: 1 } },
        warnings: [],
      }) as any,
    });
    allowModelRequests(false);
    expect((await generateText({ model, prompt: 'hi' })).text).toBe('scripted');
  });

  it('the trap does see a request once the guard is off', async () => {
    const provider = new AnthropicProvider('claude-x', { apiKey: 'test', baseUrl: origin, maxRetries: 0 });
    await expect(provider.generateText({ messages })).rejects.not.toBeInstanceOf(ModelRequestBlocked);
    expect(connect).toHaveBeenCalled();
  });

  it('noModelRequests blocks for its scope only, and names the model and the calling file', async () => {
    const error: unknown = await noModelRequests(() => anthropic().generateText({ messages })).catch((e) => e);
    expect(error).toBeInstanceOf(ModelRequestBlocked);
    expect((error as ModelRequestBlocked).model).toBe('claude-x');
    expect((error as ModelRequestBlocked).callSite).toContain('guard-providers.test.ts');
    expect(connect).not.toHaveBeenCalled();
  });
});
