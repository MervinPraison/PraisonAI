/**
 * How the model servers people really use end a chat stream. A server that says
 * `[DONE]` has finished its answer, even when it never gives a finish reason.
 */
jest.unmock('openai');

import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { BaseLLM } from '../../../src/llm';
import { OpenAIService } from '../../../src/llm/openai';
import { AISDKBackend } from '../../../src/llm/providers/ai-sdk/backend';
import { AnthropicProvider } from '../../../src/llm/providers/anthropic';
import { GoogleProvider } from '../../../src/llm/providers/google';
import { OpenAIProvider } from '../../../src/llm/providers/openai';

const event = (data: object | string, eol = '\n') =>
  `data: ${typeof data === 'string' ? data : JSON.stringify(data)}${eol}${eol}`;
const text = (content: string, finish_reason: string | null = null) =>
  ({ choices: [{ index: 0, delta: { content }, finish_reason }] });
const finish = (finish_reason: string) => ({ choices: [{ index: 0, delta: {}, finish_reason }] });
const usage = { choices: [], usage: { prompt_tokens: 1, completion_tokens: 2, total_tokens: 3 } };
const call = (index: number | undefined, id: string, name: string, args: string) =>
  ({ choices: [{ index: 0, delta: { tool_calls: [{ index, id, type: 'function', function: { name, arguments: args } }] }, finish_reason: null }] });

const messages = [{ role: 'user' as const, content: 'hi' }];
const answer = event(text('half ')) + event(text('answer'));

let server: http.Server;
let origin = '';
let body = '';
let keepOpen = false;
let contentType = '';
let closed: Promise<void>;
let markClosed: () => void = () => {};

beforeAll(async () => {
  server = http.createServer((req, res) => {
    req.resume();
    res.on('close', () => markClosed());
    req.on('end', () => {
      res.writeHead(200, { 'content-type': contentType });
      if (keepOpen) res.write(body);
      else res.end(body);
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  origin = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});
afterAll(async () => {
  server.closeAllConnections();
  await new Promise((resolve) => server.close(resolve));
});
beforeEach(() => {
  keepOpen = false;
  contentType = 'text/event-stream';
  closed = new Promise((resolve) => { markClosed = resolve; });
  jest.spyOn(console, 'error').mockImplementation(() => {});
  jest.spyOn(console, 'warn').mockImplementation(() => {});
});
afterEach(() => jest.restoreAllMocks());

const service = () => new OpenAIService('local-model', { apiKey: 'test', baseURL: `${origin}/v1` });
const provider = () => new OpenAIProvider('local-model', { apiKey: 'test', baseUrl: `${origin}/v1` });
const calls = (list: any[] | undefined) => list?.map((c) => [c.id, c.function.name, c.function.arguments]);

async function collect(stream: AsyncIterable<any>) {
  const out: { text: string; finishReason?: string; toolCalls?: any[]; usage?: any } = { text: '' };
  for await (const chunk of stream) {
    out.text += chunk.text ?? '';
    out.finishReason = chunk.finishReason ?? out.finishReason;
    out.toolCalls = chunk.toolCalls ?? out.toolCalls;
    out.usage = chunk.usage ?? out.usage;
  }
  return out;
}

const PATHS: Array<[string, () => Promise<string>]> = [
  ['OpenAIService.streamChat', () => service().streamChat(messages, 0.7, () => {})],
  ['OpenAIService.streamChatWithTools', async () => (await service().streamChatWithTools(messages)).content],
  ['OpenAIService.streamText', async () => {
    let out = '';
    await service().streamText('hi', '', 0.7, (t) => { out += t; });
    return out;
  }],
  ['OpenAIProvider', async () => (await collect(await provider().streamText({ messages }))).text],
  ['BaseLLM', async () => {
    let out = '';
    for await (const t of new BaseLLM({ model: 'local-model', apiKey: 'test', baseURL: `${origin}/v1` }).generateStream('hi')) out += t;
    return out;
  }],
];

describe.each(PATHS)('%s', (_name, run) => {
  it.each([
    ['only [DONE]', answer + event('[DONE]')],
    ['[DONE] without a space or a final newline', `${answer}data:[DONE]`],
    ['an empty finish reason, then [DONE]', event(text('half ', '')) + event(text('answer', '')) + event('[DONE]')],
    ['usage, then [DONE]', answer + event(usage) + event('[DONE]')],
    ['CRLF line ends', event(text('half '), '\r\n') + event(text('answer'), '\r\n') + event('[DONE]', '\r\n')],
    ['a comment after [DONE]', `${answer}${event('[DONE]')}: bye\n\n`],
    ['a finish reason and no [DONE]', answer + event(finish('stop'))],
  ])('accepts an answer that ends with %s', async (_how, sent) => {
    body = sent;
    await expect(run()).resolves.toBe('half answer');
  });

  it.each([
    ['nothing', answer],
    ['text that mentions [DONE]', event(text('half ')) + event(text('data: [DONE]'))],
  ])('rejects an answer that ends with %s', async (_how, sent) => {
    body = sent;
    await expect(run()).rejects.toMatchObject({ code: 'INCOMPLETE' });
  });
});

describe('tool calls', () => {
  const both = [['a', 'one', '{"x":1}'], ['b', 'two', '{"y":2}']];

  it('are returned when the stream ends with only [DONE]', async () => {
    body = event(call(0, 'a', 'one', '{"x":1}')) + event(call(1, 'b', 'two', '{"y":2}')) + event('[DONE]');
    const fromService = await service().streamChatWithTools(messages);
    expect(calls(fromService.tool_calls)).toEqual(both);
    expect(fromService.finishReason).toBe('tool_calls');
    const fromProvider = await collect(await provider().streamText({ messages }));
    expect(calls(fromProvider.toolCalls)).toEqual(both);
    expect(fromProvider.finishReason).toBe('tool_calls');
  });

  it.each([['share one index', 0], ['have no index', undefined]])('stay apart when they %s', async (_how, index) => {
    body = event(call(index, 'a', 'one', '{"x":1}')) + event(call(index, 'b', 'two', '{"y":2}')) + event(finish('tool_calls'));
    expect(calls((await service().streamChatWithTools(messages)).tool_calls)).toEqual(both);
  });
});

describe('a tool call whose every piece has another id', () => {
  it('stays one call, as older vLLM releases send it', async () => {
    const piece = (id: string, name: string | undefined, args: string) => event(call(0, id, name as string, args));
    body = piece('a', 'one', '') + piece('b', undefined, '{"x"') + piece('c', undefined, ':1}') + event(finish('tool_calls'));
    const expected = [['a', 'one', '{"x":1}']];
    expect(calls((await service().streamChatWithTools(messages)).tool_calls)).toEqual(expected);
    expect(calls((await collect(await provider().streamText({ messages }))).toolCalls)).toEqual(expected);
  });
});

describe('Anthropic and Google events', () => {
  const anthropic = () => new AnthropicProvider('claude-x', { apiKey: 'test', baseUrl: origin });
  const google = () => new GoogleProvider('gemini-x', { apiKey: 'test', baseUrl: `${origin}/v1beta` });
  const delta = (t: string) => ({ type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: t } });
  const stop = { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 2 } };
  const part = (t: string, finishReason?: string) => ({ candidates: [{ content: { parts: [{ text: t }] }, finishReason }] });

  it('are read without a space after "data:" and without a final newline', async () => {
    const compact = (...events: object[]) => events.map((e) => `data:${JSON.stringify(e)}`).join('\r\n\r\n');
    body = compact(delta('half '), delta('answer'), stop, { type: 'message_stop' });
    expect(await collect(await anthropic().streamText({ messages }))).toMatchObject({ text: 'half answer', finishReason: 'stop' });
    body = compact(part('half '), part('answer', 'STOP'));
    expect(await collect(await google().streamText({ messages }))).toMatchObject({ text: 'half answer', finishReason: 'stop' });
  });

  it('count as finished once Anthropic has given its stop reason', async () => {
    body = event(delta('half ')) + event(delta('answer')) + event(stop);
    expect(await collect(await anthropic().streamText({ messages }))).toMatchObject({ text: 'half answer', finishReason: 'stop' });
  });

  it.each([
    ['Anthropic', () => { body = event(delta('half ')); return anthropic().streamText({ messages }); }],
    ['Google', () => { body = event(part('half ')); return google().streamText({ messages }); }],
    ['OpenAI', () => { body = event(text('half ')); return provider().streamText({ messages }); }],
  ])('leaving a %s stream early closes the connection', async (_name, open) => {
    keepOpen = true;
    for await (const chunk of await open()) {
      if (chunk.text) break;
    }
    await closed;
  });
});

describe('AI SDK', () => {
  const backend = (model: string, id: string) =>
    new AISDKBackend(model, { providers: { [id]: { apiKey: 'test', baseURL: `${origin}/v1` } } });

  const run = (id: string) => backend(`${id}/m`, id).streamText({ messages }).then(collect);

  it.each([
    ['without a finish reason', answer + event('[DONE]')],
    ['with a stop word of its own', answer + event(finish('eos')) + event('[DONE]')],
  ])('accepts an OpenAI-compatible answer %s', async (_how, sent) => {
    body = sent;
    expect(await run('openai-compatible')).toMatchObject({ text: 'half answer', finishReason: 'stop' });
  });

  it('rejects an OpenAI-compatible answer that just stops', async () => {
    body = answer;
    await expect(run('openai-compatible')).rejects.toMatchObject({ code: 'INCOMPLETE', partialText: 'half answer' });
  });
});

describe('a token sink that throws', () => {
  // `EPIPE` is also how a broken connection to the model looks.
  const broken = Object.assign(new Error('the browser has gone'), { code: 'EPIPE' });
  const onToken = () => { throw broken; };

  it.each([
    ['streamText', () => service().streamText('hi', '', 0.7, onToken)],
    ['streamChat', () => service().streamChat(messages, 0.7, onToken)],
    ['streamChatWithTools', () => service().streamChatWithTools(messages, 0.7, [], onToken)],
  ])('gives its own error back from %s', async (_, run) => {
    body = answer + event(finish('stop')) + event('[DONE]');
    await expect(run()).rejects.toBe(broken);
    expect(broken).not.toHaveProperty('partialText');
  });
});

describe('structured answers at the token limit', () => {
  const generate = {
    openai: () => provider().generateObject({ messages, schema: {} }),
    anthropic: () => new AnthropicProvider('claude-x', { apiKey: 'test', baseUrl: origin }).generateObject({ messages, schema: {} }),
    google: () => new GoogleProvider('gemini-x', { apiKey: 'test', baseUrl: `${origin}/v1beta` }).generateObject({ messages, schema: {} }),
  };
  const reply = {
    openai: (t: string) => ({ choices: [{ message: { content: t }, finish_reason: 'length' }] }),
    anthropic: (t: string) => ({ content: [{ type: 'text', text: t }], stop_reason: 'max_tokens' }),
    google: (t: string) => ({ candidates: [{ content: { parts: [{ text: t }] }, finishReason: 'MAX_TOKENS' }] }),
  };

  it.each(['openai', 'anthropic', 'google'] as const)('%s returns a whole object and rejects a cut one', async (name) => {
    contentType = 'application/json';
    body = JSON.stringify(reply[name]('{"a":1}'));
    expect((await generate[name]()).object).toEqual({ a: 1 });
    for (const cut of ['{"a":{"b":1},"c":[1', '']) {
      body = JSON.stringify(reply[name](cut));
      await expect(generate[name]()).rejects.toMatchObject({ code: 'TOKEN_LIMIT' });
    }
  });
});
