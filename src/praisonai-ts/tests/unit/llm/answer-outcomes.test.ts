/**
 * A cut, cancelled, length-limited or failed answer must never look like a
 * finished one, on any provider path. Runs against a real local HTTP server.
 */
jest.unmock('openai');

import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { OpenAIService } from '../../../src/llm/openai';
import { OpenAIProvider } from '../../../src/llm/providers/openai';
import { AnthropicProvider } from '../../../src/llm/providers/anthropic';
import { GoogleProvider } from '../../../src/llm/providers/google';
import { AISDKBackend } from '../../../src/llm/providers/ai-sdk/backend';
import { quickBackOff } from '../../helpers/quick-back-off';

type Mode = 'ok' | 'end' | 'reset' | 'length' | 'error' | 'hang' | 'http500' | 'emptyLength';

let mode: Mode = 'ok';
let failuresLeft = 0;
let requests: Array<{ url: string; headers: http.IncomingHttpHeaders }> = [];
let server: http.Server;
let origin = '';

/** The SSE lines of one protocol: text pieces, a finish, and an error event. */
const PROTOCOLS = {
  openai: {
    text: (t: string) => [{ id: 'c', object: 'chat.completion.chunk', choices: [{ index: 0, delta: { content: t }, finish_reason: null }] }],
    finish: (reason: string) => [{ id: 'c', object: 'chat.completion.chunk', choices: [{ index: 0, delta: {}, finish_reason: reason }] }],
    error: { error: { message: 'Overloaded', type: 'server_error' } },
    reasons: { stop: 'stop', length: 'length' },
  },
  anthropic: {
    start: [
      { type: 'message_start', message: { id: 'm', type: 'message', role: 'assistant', model: 'x', content: [], stop_reason: null, usage: { input_tokens: 1, output_tokens: 0 } } },
      { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
    ],
    text: (t: string) => [{ type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: t } }],
    finish: (reason: string) => [
      { type: 'content_block_stop', index: 0 },
      { type: 'message_delta', delta: { stop_reason: reason }, usage: { output_tokens: 2 } },
      { type: 'message_stop' },
    ],
    error: { type: 'error', error: { type: 'overloaded_error', message: 'Overloaded' } },
    reasons: { stop: 'end_turn', length: 'max_tokens' },
  },
  google: {
    text: (t: string) => [{ candidates: [{ content: { role: 'model', parts: [{ text: t }] } }] }],
    finish: (reason: string) => [{ candidates: [{ content: { role: 'model', parts: [] }, finishReason: reason }] }],
    error: { error: { code: 503, message: 'Overloaded', status: 'UNAVAILABLE' } },
    reasons: { stop: 'STOP', length: 'MAX_TOKENS' },
  },
};

beforeAll(async () => {
  server = http.createServer((req, res) => {
    req.resume();
    req.on('end', () => {
      requests.push({ url: req.url ?? '', headers: req.headers });
      const protocol = req.url!.includes('/chat/completions') ? PROTOCOLS.openai
        : req.url!.includes('/messages') ? PROTOCOLS.anthropic : PROTOCOLS.google;
      if (mode === 'http500' && failuresLeft-- > 0) {
        res.writeHead(500, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: { message: 'Try again' } }));
        return;
      }
      res.writeHead(200, { 'content-type': 'text/event-stream' });
      const send = (events: object[]) => {
        for (const e of events) {
          const type = (e as { type?: string }).type;
          res.write(`${type ? `event: ${type}\n` : ''}data: ${JSON.stringify(e)}\n\n`);
        }
      };
      if ('start' in protocol) send(protocol.start);
      if (mode !== 'emptyLength') {
        send(protocol.text('half '));
        send(protocol.text('answer'));
      }
      if (mode === 'hang') return;
      if (mode === 'reset') { setTimeout(() => res.destroy(), 20); return; }
      if (mode === 'end') { res.end(); return; }
      if (mode === 'error') { send([protocol.error]); res.end(); return; }
      send(protocol.finish(mode === 'length' || mode === 'emptyLength' ? protocol.reasons.length : protocol.reasons.stop));
      res.end(protocol === PROTOCOLS.openai ? 'data: [DONE]\n\n' : undefined);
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
  mode = 'ok';
  requests = [];
  jest.spyOn(console, 'error').mockImplementation(() => {});
  jest.spyOn(console, 'warn').mockImplementation(() => {});
});
afterEach(() => jest.restoreAllMocks());

interface Outcome { text: string; finishReason?: string }
type Run = (onToken: (t: string) => void, signal?: AbortSignal) => Promise<Outcome>;

const messages = [{ role: 'user' as const, content: 'hi' }];

function openai(onFinish?: (reason: string) => void) {
  return new OpenAIService('gpt-4o-mini', { apiKey: 'test', baseURL: `${origin}/v1`, onFinish });
}

function fromChunks(make: () => { streamText: AnthropicProvider['streamText'] }): Run {
  return async (onToken, signal) => {
    let text = '';
    let finishReason: string | undefined;
    for await (const chunk of await make().streamText({ messages, signal })) {
      if (chunk.text) { text += chunk.text; onToken(chunk.text); }
      finishReason = chunk.finishReason ?? finishReason;
    }
    return { text, finishReason };
  };
}

const PATHS: Array<[string, Run]> = [
  ['OpenAIService.streamChat', async (onToken, signal) => {
    let finishReason: string | undefined;
    const text = await openai((r) => { finishReason = r; }).streamChat(messages, 0.7, onToken, signal);
    return { text, finishReason };
  }],
  ['OpenAIService.streamChatWithTools', async (onToken, signal) => {
    const r = await openai().streamChatWithTools(messages, 0.7, undefined, onToken, undefined, undefined, signal);
    return { text: r.content, finishReason: r.finishReason };
  }],
  ['OpenAIService.streamText', async (onToken, signal) => {
    let text = '';
    let finishReason: string | undefined;
    await openai((r) => { finishReason = r; }).streamText('hi', '', 0.7, (t) => { text += t; onToken(t); },
      undefined, undefined, undefined, signal);
    return { text, finishReason };
  }],
  ['OpenAIProvider', fromChunks(() => new OpenAIProvider('gpt-4o-mini', { apiKey: 'test', baseUrl: `${origin}/v1` }))],
  ['AnthropicProvider', fromChunks(() => new AnthropicProvider('claude-x', { apiKey: 'test', baseUrl: origin }))],
  ['GoogleProvider', fromChunks(() => new GoogleProvider('gemini-x', { apiKey: 'test', baseUrl: `${origin}/v1beta` }))],
  ['AISDKBackend', fromChunks(() => new AISDKBackend('anthropic/claude-x', {
    providers: { anthropic: { apiKey: 'test', baseURL: `${origin}/v1` } },
  }))],
];

const rejection = async (p: Promise<unknown>): Promise<any> => {
  try { return { resolvedWith: await p }; } catch (e) { return e; }
};

describe.each(PATHS)('%s', (_name, run) => {
  it('returns a finished answer', async () => {
    expect(await run(() => {})).toEqual({ text: 'half answer', finishReason: 'stop' });
  });

  it('reports an answer cut at the token limit as length', async () => {
    mode = 'length';
    expect(await run(() => {})).toEqual({ text: 'half answer', finishReason: 'length' });
  });

  it.each(['end', 'reset'] as const)('rejects a stream that stops early (%s)', async (how) => {
    mode = how;
    const error = await rejection(run(() => {}));
    expect(error).toBeInstanceOf(Error);
    expect(error).toMatchObject({ code: 'INCOMPLETE', partialText: 'half answer' });
  });

  it('rejects a cancelled answer as cancelled', async () => {
    mode = 'hang';
    const controller = new AbortController();
    let seen = '';
    const error = await rejection(run((t) => {
      seen += t;
      if (seen === 'half answer') setTimeout(() => controller.abort(), 5);
    }, controller.signal));
    expect(error).toBeInstanceOf(Error);
    expect(error).toMatchObject({ name: 'AbortError', code: 'CANCELLED', partialText: 'half answer' });
  });

  it('rejects with the provider message when the provider fails mid-answer', async () => {
    mode = 'error';
    const error = await rejection(run(() => {}));
    expect(error).toBeInstanceOf(Error);
    expect(error.message).toContain('Overloaded');
    expect(['INCOMPLETE', 'CANCELLED']).not.toContain(error.code);
    expect(error.partialText).toBe('half answer');
  });
});

describe('text-only calls', () => {
  it('streamChat says why there is no answer instead of returning an empty string', async () => {
    mode = 'emptyLength';
    expect(await rejection(openai().streamChat(messages, 0.7, () => {}))).toMatchObject({ code: 'TOKEN_LIMIT' });
  });
});

describe('a cancelled request before any answer', () => {
  it.each(PATHS)('%s rejects as cancelled', async (_name, run) => {
    const controller = new AbortController();
    controller.abort();
    expect(await rejection(run(() => {}, controller.signal))).toMatchObject({ name: 'AbortError', code: 'CANCELLED' });
    expect(requests).toHaveLength(0);
  });
});

describe('opening a stream', () => {
  it.each(PATHS.filter(([name]) => name === 'AnthropicProvider' || name === 'GoogleProvider'))('%s retries a failed open', async (_name, run) => {
    quickBackOff();
    mode = 'http500';
    failuresLeft = 2;
    expect((await run(() => {})).text).toBe('half answer');
    expect(requests).toHaveLength(3);
  });

  it('stops waiting to retry when the caller cancels', async () => {
    mode = 'http500';
    failuresLeft = 9;
    const controller = new AbortController();
    // The wait before the next try has no end here, so only the cancel can end the call.
    const start = setTimeout;
    const timers = jest.spyOn(globalThis, 'setTimeout').mockImplementation(((run: () => void, ms?: number, ...args: []) => {
      if (ms === undefined || ms < 375 || ms > 1000) return start(run, ms, ...args);
      start(() => controller.abort(), 5);
      return start(() => undefined, 2 ** 31 - 1).unref();
    }) as typeof setTimeout);
    const provider = new AnthropicProvider('claude-x', { apiKey: 'test', baseUrl: origin });
    expect(await rejection(provider.generateText({ messages, signal: controller.signal }))).toMatchObject({ code: 'CANCELLED' });
    timers.mockRestore();
    expect(requests).toHaveLength(1);
  });
});

describe('GoogleProvider', () => {
  it('sends the key in a header and never in the address', async () => {
    const google = new GoogleProvider('gemini-x', { apiKey: 'test-key', baseUrl: `${origin}/v1beta`, maxRetries: 0 });
    for await (const _ of await google.streamText({ messages })) { /* drain */ }
    await google.generateText({ messages }).catch(() => {});
    await google.generateObject({ messages, schema: {} }).catch(() => {});
    expect(requests).toHaveLength(3);
    for (const request of requests) {
      expect(request.headers['x-goog-api-key']).toBe('test-key');
      expect(request.url).not.toContain('test-key');
    }
  });

  it.each([
    [{ candidates: [{ finishReason: 'PROHIBITED_CONTENT' }] }, 'content_filter'],
    [{ promptFeedback: { blockReason: 'SAFETY' } }, 'content_filter'],
    [{ candidates: [{ finishReason: 'MALFORMED_FUNCTION_CALL' }] }, 'error'],
  ])('does not report %j as a normal stop', async (body, expected) => {
    jest.spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(new Response(JSON.stringify(body), { status: 200 }))
      .mockResolvedValueOnce(new Response(`data: ${JSON.stringify(body)}\n\n`, { status: 200 }));
    const google = new GoogleProvider('gemini-x', { apiKey: 'test' });
    expect((await google.generateText({ messages })).finishReason).toBe(expected);
    const reasons: unknown[] = [];
    for await (const chunk of await google.streamText({ messages })) reasons.push(chunk.finishReason);
    expect(reasons).toEqual([expected]);
  });
});
