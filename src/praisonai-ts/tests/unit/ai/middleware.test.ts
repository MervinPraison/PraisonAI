import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { z } from 'zod';
import { Agent } from '../../../src/agent/simple';
import { applyMiddleware, clearCache, createCachingMiddleware, wrapModel, type Middleware, type MiddlewareRequest } from '../../../src/ai/middleware';
import { createOpenAICompatible } from '@ai-sdk/openai-compatible';
import { openai } from '../../../src/openai';

beforeEach(clearCache);

describe('createCachingMiddleware without a keyGenerator', () => {
  let calls = 0;
  const ask = (request: Partial<MiddlewareRequest>) =>
    applyMiddleware([createCachingMiddleware()], { model: 'm', ...request }, async () => ({ text: `answer ${++calls}` }));
  const long = 'x'.repeat(400);
  const params = (shape: object) => ({ look: { description: 'd', parameters: z.object(shape as any) } });

  it.each<[string, Partial<MiddlewareRequest>, Partial<MiddlewareRequest>]>([
    ['the end of a long prompt', { prompt: `${long}1` }, { prompt: `${long}2` }],
    ['a late message', { messages: [{ role: 'user', content: long }, { role: 'user', content: 'a' }] }, { messages: [{ role: 'user', content: long }, { role: 'user', content: 'b' }] }],
    ['the system prompt', { prompt: long, system: 'a' }, { prompt: long, system: 'b' }],
    ['a setting', { prompt: 'p', temperature: 0 }, { prompt: 'p', temperature: 1 }],
    ['the schema of a tool', { prompt: 'p', tools: params({ a: z.string() }) }, { prompt: 'p', tools: params({ a: z.number() }) }],
    ['the model', { prompt: 'p' }, { prompt: 'p', model: 'n' }],
    ['something without a text form', { prompt: 'p', files: new Map([['a', 1]]) }, { prompt: 'p', files: new Map([['a', 2]]) }],
  ])('tells requests apart by %s', async (_, one, other) => {
    const first = await ask(one);
    expect((await ask(other)).text).not.toBe(first.text);
  });

  it('answers the same request from the cache, whatever its key and signal', async () => {
    const request = () => ({ messages: [{ role: 'user', content: long }], tools: params({ a: z.string() }) });
    const first = await ask({ ...request(), apiKey: 'one', signal: new AbortController().signal });
    expect((await ask({ ...request(), apiKey: 'two' })).text).toBe(first.text);
  });
});

describe('wrapModel', () => {
  let server: ModelServer;
  beforeEach(async () => { server = await startModelServer((_, index) => ({ text: `answer ${index}` })); });
  afterEach(() => server.close());
  const model = () => openai('gpt-4o-mini', { apiKey: 'k', baseURL: server.url });
  const quiet = { instructions: 'x', verbose: false };

  it('puts the middleware around the requests of an Agent, streamed or not', async () => {
    const loud: Middleware = {
      name: 'loud',
      transformRequest: (request) => ({ ...request, messages: [...request.messages!, { role: 'user', content: 'be loud' }] }),
      transformResponse: (response) => ({ ...response, text: response.text!.toUpperCase() }),
    };
    const llm = wrapModel(model(), [createCachingMiddleware(), loud]);
    const ask = () => new Agent({ ...quiet, llm }).chat('hi');
    expect(await ask()).toBe('ANSWER 0');
    expect(await ask()).toBe('ANSWER 0');
    expect(server.requests).toHaveLength(1);
    expect(server.requests[0].messages.at(-1)).toMatchObject({ content: 'be loud' });
    expect(server.requests[0].body.model).toBe('gpt-4o-mini');

    const pieces: string[] = [];
    for await (const piece of new Agent({ ...quiet, llm }).stream('hello')) pieces.push(piece);
    expect(pieces.join('')).toBe('ANSWER 1');
  });

  it('keeps the answers of each server apart, also in a storage', async () => {
    const other = await startModelServer(() => ({ text: 'from the other server' }));
    const saved = new Map<string, unknown>();
    const storage = { get: async (key: string) => saved.get(key), set: async (key: string, value: unknown) => { saved.set(key, value); } };
    try {
      for (const options of [{}, { storage }]) {
        const ask = async (llm: any) => (await wrapModel(llm, [createCachingMiddleware(options)])
          .generateText({ messages: [{ role: 'user', content: 'hi' }] })).text;
        const first = await ask(model());
        expect(first).toMatch(/^answer/);
        // The same server gives the same answer, also through a new model object, a copy or a second wrapper.
        expect(await ask(model())).toBe(first);
        expect(await ask(wrapModel(model(), []).withMaxRetries!(0))).toBe(first);
        expect(await ask(openai('gpt-4o-mini', { apiKey: 'k', baseURL: other.url }))).toBe('from the other server');
        // Model objects of the @ai-sdk packages.
        const sdk = (baseURL: string) => createOpenAICompatible({ name: 'own', apiKey: 'k', baseURL })('gpt-4o-mini');
        const second = await ask(sdk(server.url));
        expect(second).toMatch(/^answer/);
        expect(second).not.toBe(first);
        expect(await ask(sdk(server.url))).toBe(second);
        expect(await ask(sdk(other.url))).toBe('from the other server');
      }
    } finally {
      await other.close();
    }
    expect(server.requests).toHaveLength(4);
    expect(other.requests).toHaveLength(4);
  });

  it('tells a middleware the server, without a password in its address', async () => {
    const seen: unknown[] = [];
    const watch: Middleware = { name: 'watch', transformRequest: (request) => { seen.push(request.server); return request; } };
    const llm = wrapModel(openai('gpt-4o-mini', { apiKey: 'k', baseURL: 'http://me:secret-word@127.0.0.1:1/v1' }), [watch]);
    await expect((llm.withMaxRetries!(0)).generateText({ messages: [{ role: 'user', content: 'hi' }] })).rejects.toThrow();
    expect(seen).toEqual(['openai http://[REDACTED]@127.0.0.1:1/v1']);
  });

  it('shares nothing between model objects whose server it cannot see', async () => {
    const own = (text: string) => ({ providerId: 'own', modelId: 'm', generateText: async () => ({ text }) }) as any;
    const ask = async (llm: any) => (await wrapModel(llm, [createCachingMiddleware()]).generateText({ messages: [] })).text;
    const one = own('one');
    expect(await ask(one)).toBe('one');
    one.generateText = async () => ({ text: 'asked again' });
    expect(await ask(one)).toBe('one');
    expect(await ask(own('two'))).toBe('two');
  });

  it('runs tools, reports errors and refuses a model name', async () => {
    const errors: string[] = [];
    const llm = wrapModel(model(), [{ name: 'watch', onError: (error) => { errors.push(error.message); } }]);
    server.setScript([{ tools: [{ name: 'look', args: {} }] }, { text: 'done' }, { status: 400, error: { message: 'bad request' } }]);
    const agent = new Agent({ ...quiet, llm, tools: [function look() { return 'seen'; }] });
    expect(await agent.chat('go')).toBe('done');
    expect(server.requests[1].toolMessages[0].content).toContain('seen');
    await expect(agent.chat('again')).rejects.toThrow('bad request');
    expect(errors).toEqual([expect.stringContaining('bad request')]);
    expect(() => wrapModel('gpt-4o-mini' as any, [])).toThrow(/needs a model object/);
  });
});
