/** The model server itself: real clients must be able to read every reply it can send. */
import { startModelServer, type ModelServer, type ModelScript } from '../../helpers/http-model-server';
import { streamText, generateText, tool, jsonSchema } from 'ai';
import { createAnthropic } from '@ai-sdk/anthropic';
import { createGoogleGenerativeAI } from '@ai-sdk/google';
import OpenAI from 'openai';

(globalThis as any).AI_SDK_LOG_WARNINGS = false;

let server: ModelServer;
const start = async (script: ModelScript) => (server = await startModelServer(script));
afterEach(() => server?.close());

const ask = { model: 'gpt-4o-mini', messages: [{ role: 'user' as const, content: 'hi' }] };
const client = () => new OpenAI({ apiKey: 'test', baseURL: server.url, maxRetries: 0 });
const collect = async (stream: AsyncIterable<any>) => {
  const chunks: any[] = [];
  for await (const chunk of stream) chunks.push(chunk);
  return {
    text: chunks.map((c) => c.choices[0]?.delta?.content ?? '').join(''),
    finish: chunks.map((c) => c.choices[0]?.finish_reason).filter(Boolean),
    args: chunks.map((c) => c.choices[0]?.delta?.tool_calls?.[0]?.function?.arguments ?? '').join(''),
    usage: chunks.map((c) => c.usage).filter(Boolean),
  };
};

test('OpenAI: JSON, SSE, tool calls, usage and recorded requests', async () => {
  await start([
    { text: 'hello there' },
    { text: 'hello there', tools: [{ name: 'f', args: { a: 1 } }] },
    { chunks: ['a', 'b'], finish: 'length' },
  ]);
  const json = await client().chat.completions.create(ask);
  expect(json.choices[0].message.content).toBe('hello there');
  expect(json.usage?.total_tokens).toBe(120);
  const withTool = await collect(
    await client().chat.completions.create({ ...ask, stream: true, stream_options: { include_usage: true } }),
  );
  expect(withTool).toMatchObject({ text: 'hello there', finish: ['tool_calls'], args: '{"a":1}' });
  expect(withTool.usage).toHaveLength(1);
  const plain = await collect(await client().chat.completions.create({ ...ask, stream: true }));
  expect(plain).toEqual({ text: 'ab', finish: ['length'], args: '', usage: [] });
  expect(server.requests.map((r) => [r.protocol, r.stream, r.messages.length])).toEqual([
    ['openai', false, 1],
    ['openai', true, 1],
    ['openai', true, 1],
  ]);
  expect(server.aborted).toBe(0);
});

test('streamed text keeps every space and line break', async () => {
  for (const text of ['  hello \n\n there \n', '\n one', ' \n ', 'word', '']) {
    await start(() => ({ text }));
    const streamed = await collect(await client().chat.completions.create({ ...ask, stream: true }));
    expect(streamed.text).toBe(text);
    expect((await client().chat.completions.create(ask)).choices[0].message.content).toBe(text);
    await server.close();
  }
});

test('errors, resets, cuts and an empty script reach the client', async () => {
  await start([
    { status: 429, error: { code: 'insufficient_quota', message: 'no credit' }, headers: { 'x-a': 'b' } },
    { reset: true },
    { text: 'one two three', cutAfter: 2 },
    { text: 'one two three', cutAfter: 2, cutWith: 'end' },
    { tools: [{ name: 'f', args: { a: 1 } }], cutInToolArgs: true, cutWith: 'end' },
  ]);
  const stream = async () => collect(await client().chat.completions.create({ ...ask, stream: true }));
  await expect(client().chat.completions.create(ask)).rejects.toMatchObject({ status: 429, code: 'insufficient_quota' });
  await expect(client().chat.completions.create(ask)).rejects.toThrow('Connection error');
  await expect(stream()).rejects.toThrow();
  await expect(stream()).resolves.toMatchObject({ text: 'one two ', finish: [] });
  await expect(stream()).resolves.toMatchObject({ args: '{"a"', finish: [] });
  await expect(client().chat.completions.create(ask)).rejects.toThrow('no scripted reply');
  expect(server.aborted).toBe(0);
});

test('a client that gives up is counted, and close() ends hanging requests', async () => {
  await start(() => ({ hang: true }));
  const abort = new AbortController();
  const dropped = client().chat.completions.create(ask, { signal: abort.signal }).catch((e) => e);
  await server.waitForRequests(1);
  abort.abort();
  await dropped;
  await server.waitForAborts(1);
  expect(server.requests[0].aborted).toBe(true);
  const open = client().chat.completions.create(ask).catch((e) => e);
  await server.waitForRequests(2);
  await server.close();
  expect(await open).toBeInstanceOf(Error);
});

test.each([
  ['anthropic', () => createAnthropic({ apiKey: 'test', baseURL: server.url })('claude-test')],
  ['gemini', () => createGoogleGenerativeAI({ apiKey: 'test', baseURL: server.geminiUrl })('gemini-test')],
] as const)('%s: JSON and SSE with a tool call', async (protocol, model) => {
  const reply = { text: 'hello there', tools: [{ name: 'f', args: { a: 1 } }] };
  await start([reply, reply, { text: 'cut', finish: 'length' }]);
  const options = {
    model: model() as any,
    prompt: 'hi',
    maxRetries: 0,
    tools: { f: tool({ inputSchema: jsonSchema<any>({ type: 'object', properties: { a: { type: 'number' } } }) }) },
  };
  const json = await generateText(options);
  expect([json.text, json.toolCalls[0].input]).toEqual(['hello there', { a: 1 }]);
  const sse = streamText(options);
  expect([await sse.text, (await sse.toolCalls)[0].input]).toEqual(['hello there', { a: 1 }]);
  expect(await streamText(options).finishReason).toBe('length');
  expect(server.requests.map((r) => [r.protocol, r.stream, r.toolNames])).toEqual([
    [protocol, false, ['f']],
    [protocol, true, ['f']],
    [protocol, true, ['f']],
  ]);
});
