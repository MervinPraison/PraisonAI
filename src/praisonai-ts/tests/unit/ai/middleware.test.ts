import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { z } from 'zod';
import { Agent } from '../../../src/agent/simple';
import { applyMiddleware, clearCache, createCachingMiddleware, wrapModel, type Middleware, type MiddlewareRequest } from '../../../src/ai/middleware';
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
