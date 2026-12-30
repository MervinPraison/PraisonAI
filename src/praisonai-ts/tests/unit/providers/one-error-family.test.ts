/**
 * A model call that fails, fails in the same way with every provider: an
 * `LLMError` that names the provider and the model, says whether to try again
 * and what to do, and holds the original.
 */
import { startModelServer, type ModelServer, type ScriptedReply } from '../../helpers/http-model-server';
import { inspect } from 'node:util';
import OpenAI from 'openai';
import { createOpenAI } from '@ai-sdk/openai';
import { LLMError, PraisonAIError } from '../../../src/errors';
import { toModelError } from '../../../src/llm/model-error';
import { Agent } from '../../../src/agent/simple';
import { AnthropicProvider, GoogleProvider, OpenAIProvider } from '../../../src/llm/providers';
import { AISDKBackend, AISDKError } from '../../../src/llm/providers/ai-sdk';
import { isProviderSupported } from '../../../src/llm/providers/ai-sdk/provider-map';
import { AISDKModelProvider } from '../../../src/llm/providers/ai-sdk/model-object';
import type { LLMProvider } from '../../../src/llm/providers/types';

const KEY = 'sk-test-0123456789abcdefghij';
const messages = [{ role: 'user' as const, content: 'hi' }];

let server: ModelServer;
beforeEach(async () => { server = await startModelServer(); });
afterEach(() => server.close());

interface Way {
  provider: string;
  model: string;
  client(url?: string, settings?: object): LLMProvider;
}
const at = (url?: string) => ({ url: url ?? server.url, origin: url ?? server.origin, gemini: url ?? server.geminiUrl });
const ways: Record<string, Way> = {
  'OpenAI chat': {
    provider: 'openai', model: 'gpt-4o-mini',
    client: (url, more) => new OpenAIProvider('gpt-4o-mini', { apiKey: KEY, baseUrl: at(url).url, maxRetries: 0, ...more }),
  },
  'OpenAI Responses': {
    provider: 'openai', model: 'gpt-6-sol',
    client: (url, more) => new OpenAIProvider('gpt-6-sol', { apiKey: KEY, baseUrl: at(url).url, api: 'responses', maxRetries: 0, ...more }),
  },
  Claude: {
    provider: 'anthropic', model: 'claude-opus-4-8',
    client: (url, more) => new AnthropicProvider('claude-opus-4-8', { apiKey: KEY, baseUrl: at(url).origin, maxRetries: 0, ...more }),
  },
  Gemini: {
    provider: 'google', model: 'gemini-3.5-flash',
    client: (url, more) => new GoogleProvider('gemini-3.5-flash', { apiKey: KEY, baseUrl: at(url).gemini, maxRetries: 0, ...more }),
  },
  'AI SDK model object': {
    provider: 'openai', model: 'gpt-4o-mini',
    client: (url) => new AISDKModelProvider(createOpenAI({ apiKey: KEY, baseURL: at(url).url }).chat('gpt-4o-mini') as any).withMaxRetries(0),
  },
  'AI SDK backend': {
    provider: 'openai', model: 'gpt-4o-mini',
    client: (url, more) => new AISDKBackend('openai/gpt-4o-mini', { providers: { openai: { apiKey: KEY, baseURL: at(url).url } }, maxRetries: 0, ...more }),
  },
};
const calls: Record<string, (client: LLMProvider) => Promise<unknown>> = {
  generateText: (client) => client.generateText({ messages }),
  streamText: async (client) => { for await (const _ of await client.streamText({ messages })); },
  generateObject: (client) => client.generateObject({ messages, schema: { type: 'object', properties: {} } }),
};
const everyCall = Object.keys(ways).flatMap((way) => Object.keys(calls).map((call) => [way, call] as const));

const failure = (call: Promise<unknown>): Promise<any> => call.then(() => { throw new Error('did not fail'); }, (error) => error);

function expectFamily(error: any, { provider, model }: Way): void {
  expect(error).toBeInstanceOf(LLMError);
  expect(error).toBeInstanceOf(PraisonAIError);
  // By its tag: the runtime's own errors come from outside jest's sandbox.
  expect(Object.prototype.toString.call(error)).toBe('[object Error]');
  expect(error).toMatchObject({ provider, modelName: model });
  expect(error.cause).toBeDefined();
  // Nowhere the key: not in the text, not in the stack, not in the original.
  let current: any = error;
  for (let depth = 0; current && depth < 5; depth++, current = current.cause) {
    expect(`${current.message} ${current.stack} ${JSON.stringify(current)} ${current.responseBody}`).not.toContain(KEY);
  }
}

const failures: Array<[string, ScriptedReply, { retry: boolean; category: string; advice: RegExp }]> = [
  ['401', { status: 401, error: { message: `Incorrect API key provided: ${KEY}` } }, { retry: false, category: 'auth_permanent', advice: /check your [\w-]+ API key/i }],
  ['403', { status: 403, error: { message: 'No access' } }, { retry: false, category: 'auth', advice: /key may use/ }],
  ['404', { status: 404, error: { message: 'No such model' } }, { retry: false, category: 'model_not_found', advice: /check the model name/i }],
  ['429', { status: 429, error: { message: 'Slow down' } }, { retry: true, category: 'rate_limit', advice: /wait and try again/i }],
  ['400', { status: 400, error: { message: 'Bad field' } }, { retry: false, category: 'format_error', advice: /Bad field/ }],
  ['500', { status: 500, error: { message: 'Oops' } }, { retry: true, category: 'overloaded', advice: /try again later/i }],
  ['400 for a request that is too long', { status: 400, error: { message: 'The input token count (2000000) exceeds the maximum number of tokens allowed' } },
    { retry: false, category: 'context_overflow', advice: /send less text/i }],
];

describe.each(everyCall)('%s %s', (way, call) => {
  const { [way]: used } = ways;

  it.each(failures)('%s', async (_name, reply, { retry, category, advice }) => {
    server.setScript(() => reply);
    const error = await failure(calls[call](used.client()));
    expectFamily(error, used);
    expect(error).toMatchObject({ status: reply.status, isRetryable: retry, errorCategory: category });
    expect(error.message).toMatch(advice);
  });

  it('a connection that fails', async () => {
    const gone = await startModelServer();
    await gone.close();
    const error = await failure(calls[call](used.client(gone.url)));
    expectFamily(error, used);
    expect(error.status).toBeUndefined();
    expect([error.message, error.isRetryable]).toEqual([error.message, true]);
    expect(error.message).toMatch(/check the network/i);
  });

  it('content refused', async () => {
    server.setScript(() => ({ text: '', finish: 'content_filter' }));
    const outcome = calls[call](used.client());
    // A text answer says so in its finish reason; a structured one has nothing to give.
    if (call !== 'generateObject') return void await outcome;
    const error = await failure(outcome);
    expect(error).toBeInstanceOf(LLMError);
    expect(error).toMatchObject({ provider: used.provider, modelName: used.model, isRetryable: false, message: expect.stringMatching(/refused to answer/) });
  });
});

// A model object has its own time limits.
it.each(everyCall.filter(([way]) => way !== 'AI SDK model object'))('%s %s: a time-out', async (way, call) => {
  server.setScript(() => ({ hang: true }));
  const error = await failure(calls[call](ways[way].client(undefined, { timeout: 60 })));
  expectFamily(error, ways[way]);
  expect(error).toMatchObject({ isRetryable: true, errorCategory: 'idle_timeout', message: expect.stringMatching(/timed out.*raise the timeout/i) });
});

it.each(Object.keys(ways))('%s: a stream that is cut short', async (way) => {
  server.setScript(() => ({ chunks: ['one ', 'two ', 'three'], cutAfter: 2 }));
  const error = await failure(calls.streamText(ways[way].client()));
  expect(error).toBeInstanceOf(LLMError);
  expect(error).toMatchObject({ provider: ways[way].provider, modelName: ways[way].model, code: 'INCOMPLETE', isRetryable: true });
});

it('an error keeps the class it had before', async () => {
  server.setScript(() => ({ status: 429, error: { code: 'slow', message: 'Slow down' } }));
  const openai = await failure(calls.generateText(ways['OpenAI chat'].client()));
  expect(openai).toBeInstanceOf(OpenAI.RateLimitError);
  expect(openai).toBeInstanceOf(OpenAI.APIError);
  expect(openai).toMatchObject({ status: 429, code: 'slow', name: 'Error' });
  expect(await failure(calls.generateText(ways['AI SDK backend'].client()))).toBeInstanceOf(AISDKError);
  const object = await failure(calls.generateText(ways['AI SDK model object'].client()));
  expect(object).toMatchObject({ name: 'AI_APICallError', statusCode: 429, status: 429 });
  // Not every error is one of ours.
  expect(new OpenAI.APIError(500, undefined, 'x', undefined)).not.toBeInstanceOf(LLMError);
  expect(new LLMError('x')).not.toBeInstanceOf(AISDKError);
});

it.each(Object.keys(ways))('%s: a password in the address stays out of the error', async (way) => {
  const url = server.url.replace('://', '://user:hunter22@');
  let current = await failure(calls.generateText(ways[way].client(url)));
  expect(current).toBeInstanceOf(LLMError);
  for (; current; current = current.cause) expect(`${current.message} ${current.stack}`).not.toContain('hunter22');
});

/** A key that looks like none, so that only its owner knows it. */
const ODD_KEY = 'Zx9oddKeyWithoutPrefix42Q';
/** All that a program prints of an error: with console.log(), as JSON, and what it reads itself. */
function printed(error: any): string {
  let all = `${error} ${inspect(error, { depth: 10 })} ${JSON.stringify(error)} ${JSON.stringify(error.toDict?.())}`;
  for (let current = error; current; current = current.cause) all += ` ${current.message} ${current.stack}`;
  return all;
}

describe.each(Object.keys(ways))('%s', (way) => {
  const { [way]: used } = ways;
  const withKey = (client: (typeof used)['client'], settings: object = {}): LLMProvider => {
    if (way === 'AI SDK model object') return new AISDKModelProvider(createOpenAI({ apiKey: ODD_KEY, baseURL: server.url, ...settings }).chat('gpt-4o-mini') as any).withMaxRetries(0);
    if (way === 'AI SDK backend') return new AISDKBackend('openai/gpt-4o-mini', { providers: { openai: { apiKey: ODD_KEY, baseURL: server.url, ...settings } }, maxRetries: 0 });
    return client(undefined, { apiKey: ODD_KEY, ...settings });
  };

  it.each(['generateText', 'streamText'])('%s: a key that the server repeats is nowhere to be seen', async (call) => {
    server.setScript(() => ({
      status: 401, headers: { 'x-echo': `Bearer ${ODD_KEY}` },
      body: { error: { message: `Wrong: ${ODD_KEY}`, type: ODD_KEY, param: ODD_KEY, code: 'wrong', seen: { header: `Bearer ${ODD_KEY}` } } },
    }));
    const error = await failure(calls[call](withKey(used.client)));
    expect(error).toMatchObject({ status: 401, message: expect.stringContaining('Wrong: [REDACTED]') });
    expect(printed(error)).not.toContain(ODD_KEY);
  });

  it('nor one in an error that comes inside a stream', async () => {
    const error = await failure(calls.streamText(withKey(used.client, { fetch: async (url: any) => {
      const said = { message: `Wrong: ${ODD_KEY}`, code: 'wrong' };
      const event = /messages/.test(url) ? { type: 'error', error: said } : /responses/.test(url) ? { type: 'response.failed', response: { error: said } } : { error: said };
      return new Response(`data: ${JSON.stringify(event)}\n\n`, { headers: { 'content-type': 'text/event-stream' } });
    } })));
    expect(error).toBeInstanceOf(LLMError);
    expect(error.message).toContain('[REDACTED]');
    expect(printed(error)).not.toContain(ODD_KEY);
  });

  it('nor in what an own fetch throws, which JSON cannot always hold', async () => {
    const thrown: any = Object.assign(new Error('no route'), { data: { sent: 1n } });
    const error = await failure(calls.generateText(withKey(used.client, { fetch: async (url: any, init: any) => {
      const request: any = { url, headers: init.headers };
      throw Object.assign(thrown, { request: Object.assign(request, { itself: request }) });
    } })));
    expect(error).toBeInstanceOf(LLMError);
    expect(error.message).toContain('no route');
    expect(printed(error)).not.toContain(ODD_KEY);
    // Not printed, but there for who asks.
    expect(thrown.request.headers).toBeDefined();
  });

  it.each([
    [429, { message: 'Send it as Bearer abcdef123456', code: 'slow' }, true],
    [400, { message: 'See https://help.example.com', contact: 'help@example.com', code: 'bad' }, false],
  ])('taking a key out of a %i leaves the rest of the error whole', async (status, said, retry) => {
    server.setScript(() => ({ status, body: { error: said } }));
    const error = await failure(calls.generateText(used.client()));
    expect(error).toMatchObject({ status, isRetryable: retry, message: expect.stringContaining(said.message.replace('abcdef123456', '[REDACTED]')) });
    if (way.startsWith('OpenAI')) expect(error).toMatchObject({ code: said.code, error: { code: said.code } });
  });

  it('what a server says in a form of its own is in the message', async () => {
    server.setScript(() => ({ status: 400, body: { error: 'the model has not been pulled' } }));
    expect((await failure(calls.generateText(used.client()))).message).toContain('has not been pulled');
    server.setScript(() => ({ status: 502, body: `<html>${'x'.repeat(5000)}</html>` }));
    const { message } = await failure(calls.generateText(used.client()));
    expect(message).toMatch(/502|Bad Gateway/);
    expect(message.length).toBeLessThan(1200);
  });

  it.each([
    ['a page', '<html>Log in</html>', 'text/html', /Log in/],
    ['a page that says it is JSON', '<html>Log in</html>', 'application/json', /Log in/],
    ['an error', JSON.stringify({ error: { message: 'Upstream died', code: 502 } }), 'application/json', /Upstream died/],
  ])('status 200 with %s is an error that shows it', async (_what, body, type, shown) => {
    const error = await failure(calls.generateText(withKey(used.client, { fetch: async () => new Response(body, { headers: { 'content-type': type } }) })));
    expect(error).toBeInstanceOf(LLMError);
    expect(error).toMatchObject({ provider: used.provider, modelName: used.model, message: expect.stringMatching(shown) });
  });

  // Claude and Gemini are asked for JSON, where a lone text is an empty answer.
  it.each([
    ['text/plain', `Not for ${ODD_KEY}`],
    ...(way.startsWith('OpenAI') ? [['application/json', `"Not for ${ODD_KEY}"`]] : []),
  ])('status 200 with a text (%s) is an error with the same words as other errors', async (type, body) => {
    const error = await failure(calls.generateText(withKey(used.client, { fetch: async () => new Response(body, { headers: { 'content-type': type } }) })));
    expect(error).toBeInstanceOf(LLMError);
    expect(printed(error)).not.toContain(ODD_KEY);
    if (!way.startsWith('AI SDK')) expect(error.message).toContain('Not for [REDACTED]');
  });

  if (way.startsWith('OpenAI')) it('the part of a long text that is shown has the same words too', async () => {
    const error = await failure(calls.generateText(withKey(used.client, { fetch: async () => new Response(`${'x'.repeat(185)}${ODD_KEY}`) })));
    expect(printed(error)).not.toContain(ODD_KEY.slice(0, 8));
  });

  if (way.startsWith('OpenAI')) {
    it.each([['rate_limit_exceeded', 429], ['server_error', 500], ['server_is_overloaded', 503]])('status 200 with the error %s is tried again', async (code, status) => {
      server.setScript(() => ({ body: { error: { code, message: 'Not now' } } }));
      const error = await failure(calls.generateText(used.client(undefined, { maxRetries: 1 })));
      expect(error).toMatchObject({ status, isRetryable: true, message: expect.stringContaining('Not now') });
      expect(server.requests).toHaveLength(2);
    });
  }

  // The packages of the AI SDK read the stream themselves, and drop what is no event.
  if (!way.startsWith('AI SDK')) {
    it.each([
      ['a page', '<html>\n\n<p>Log in</p>\n</html>', 'text/html', { message: expect.stringMatching(/did not send an answer of a model but "<html>[^]*Log in/), isRetryable: false }],
      ['a page after a comment', ': wait\n\n<html>Log in</html>', 'text/event-stream', { message: expect.stringMatching(/Log in/), isRetryable: false }],
      ['an error', JSON.stringify({ error: { message: 'Upstream died', code: 502 } }, null, 2), 'application/json', { message: expect.stringMatching(/Upstream died/), status: 502, isRetryable: true }],
      ['an error in words', '{"error":{"message":"Busy","type":"overloaded_error"}}', 'application/json', { message: expect.stringMatching(/Busy/), errorCategory: 'overloaded', isRetryable: true }],
    ])('a stream that is %s is an error that shows it', async (_what, body, type, expected) => {
      const error = await failure(calls.streamText(withKey(used.client, { fetch: async () => new Response(body, { headers: { 'content-type': type } }) })));
      expect(error).toBeInstanceOf(LLMError);
      expect(error).toMatchObject({ provider: used.provider, modelName: used.model, ...expected });
    });

    it.each(['', ': wait\n\n', 'event: ping\n\n'])('a stream that ends after %j is still one that was cut', async (body) => {
      const error = await failure(calls.streamText(withKey(used.client, { fetch: async () => new Response(body, { headers: { 'content-type': 'text/event-stream' } }) })));
      expect(error).toMatchObject({ code: 'INCOMPLETE' });
    });
  }

  it('an answer that is cut off is a lost connection', async () => {
    const http = await import('node:http');
    const cutting = http.createServer((_req, res) => {
      res.writeHead(200, { 'content-type': 'application/json', 'content-length': '500' });
      res.write('{"id":', () => res.destroy());
    });
    await new Promise<void>((done) => cutting.listen(0, '127.0.0.1', done));
    const error = await failure(calls.generateText(used.client(`http://127.0.0.1:${(cutting.address() as any).port}`)));
    cutting.close();
    expectFamily(error, used);
    expect(error).toMatchObject({ isRetryable: true, message: expect.stringMatching(/connection to the model was lost/) });
  });

  it('an address that is none, with a password in it', async () => {
    const error = await failure(calls.generateText(withKey(used.client, { baseUrl: 'htp//bob:hunter22@nowhere', baseURL: 'htp//bob:hunter22@nowhere' })));
    expect(error).toBeInstanceOf(LLMError);
    expect(printed(error)).not.toContain('hunter22');
  });

  it('is printed with its original only once', async () => {
    server.setScript(() => ({ status: 400, error: { message: 'No', type: 'only-once' } }));
    expect((inspect(await failure(calls.generateText(used.client()))).match(/type: 'only-once'/g) ?? []).length).toBeLessThanOrEqual(2);
  });
});

it('a status of 500 counts before the words', async () => {
  server.setScript(() => ({ status: 500, error: { message: 'Could not check the API key: billing service timed out' } }));
  expect(await failure(calls.generateText(ways.Claude.client()))).toMatchObject({ errorCategory: 'overloaded', isRetryable: true });
});

it('a key with a line break is an LLMError too', async () => {
  for (const way of ['OpenAI chat', 'OpenAI Responses', 'Claude', 'Gemini']) {
    const error = await failure(calls.generateText(ways[way].client(undefined, { apiKey: `first\n${ODD_KEY}` })));
    expect(error).toBeInstanceOf(LLMError);
    expect(error).toMatchObject({ errorCategory: 'auth', message: expect.stringMatching(/line break/) });
    expect(printed(error)).not.toContain(ODD_KEY);
  }
  expect(server.requests).toHaveLength(0);
});

it('a wrong key at an own address names the setting', async () => {
  server.setScript(() => ({ status: 401, error: { message: 'Wrong key' } }));
  const { message } = await failure(calls.generateText(ways['OpenAI chat'].client()));
  expect(message).toMatch(/Check your openai-compatible API key: the apiKey option, or OPENAI_API_KEY \(/);
});

it('an error can be written down', async () => {
  server.setScript(() => ({ status: 404, error: { message: 'No such model' } }));
  const error = await failure(calls.generateText(ways['OpenAI chat'].client()));
  expect(error.toDict()).toMatchObject({ error_category: 'model_not_found', is_retryable: false });
});

it.each([
  ['openai/gpt-4o-mini', 'openai', () => server.url],
  ['anthropic/claude-opus-4-8', 'anthropic', () => server.origin],
  ['google/gemini-3.5-flash', 'google', () => server.geminiUrl],
])('an Agent on %s throws the same', async (llm, provider, baseURL) => {
  server.setScript(() => ({ status: 401, error: { message: 'Wrong key' } }));
  for (const stream of [false, true]) {
    const agent = new Agent({ instructions: 'x', llm, apiKey: KEY, baseURL: baseURL(), stream, verbose: false });
    const error = await failure(agent.chat('hi'));
    expect(error).toBeInstanceOf(LLMError);
    expect(error).toMatchObject({ status: 401, isRetryable: false, modelName: llm.split('/')[1] });
    expect([provider, 'openai-compatible']).toContain(error.provider);
  }
});

it.each([
  ['openai/gpt-4o-mini', () => server.url],
  ['anthropic/claude-opus-4-8', () => server.origin],
  ['google/gemini-3.5-flash', () => server.geminiUrl],
])('a printed Agent on %s has neither the key nor the password of its address', async (llm, baseURL) => {
  server.setScript(() => ({ text: 'ok' }));
  const agent = new Agent({
    instructions: 'x', verbose: false, apiKey: ODD_KEY, baseURL: baseURL().replace('://', '://bob:hunter22@'),
    llm, fetch: (url: any, init: any) => fetch(String(url).replace('bob:hunter22@', ''), init),
  });
  expect(await agent.chat('hi')).toBe('ok');
  expect(`${inspect(agent, { depth: 10 })} ${JSON.stringify(agent)}`).not.toMatch(/hunter22|Zx9odd/);
});

it('says what a refusal means when the provider only calls it "Error"', async () => {
  server.setScript(() => ({ status: 429, error: { type: 'rate_limit_error', message: 'Error' } }));
  const failure = await ways.Claude.client().generateText({ messages }).catch((error) => error);
  expect(failure.message).toBe('anthropic answered 429 and gave no reason. Wait and try again, send fewer requests at a time, or set fallbackModels.');
});

describe('a model of an open family that OpenAI does not have', () => {
  const missing = Object.assign(new Error('The model does not exist'), { status: 404 });
  const advice = (model: string, provider = 'openai', url?: string) => toModelError(Object.assign(new Error(missing.message), missing), { provider, model, url }).message;

  it.each(['llama3.2', 'qwen3', 'phi4', 'gemma3'])('%s: name the provider too', (model) => {
    expect(advice(model, 'openai', 'https://api.openai.com/v1')).toContain(`OpenAI has no "${model}". Name the provider too, such as "ollama/${model}" or "groq/${model}".`);
  });

  it('offers only providers that there are', () => {
    expect(advice('kimi-k2')).toContain('"openrouter/moonshotai/kimi-k2", or set baseURL to the address of Moonshot.');
    for (const provider of ['ollama', 'groq', 'openrouter']) expect(isProviderSupported(provider)).toBe(true);
  });

  it('leaves other names, and a server of your own, as they were', () => {
    expect(advice('gpt-99')).toContain('Check the model name "gpt-99".');
    expect(advice('llama3.2', 'openai-compatible', 'http://localhost:8000/v1')).toContain('Check the model name "llama3.2" and the address http://localhost:8000/v1.');
  });
});
