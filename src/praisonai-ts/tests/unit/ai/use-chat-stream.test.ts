/**
 * What `useChat` of the AI SDK makes of our streams: each chunk goes through the
 * schema and the message reader inside the installed `ai` package.
 */
import { EventEmitter } from 'node:events';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import {
  DefaultChatTransport,
  lastAssistantMessageIsCompleteWithToolCalls,
  readUIMessageStream,
  uiMessageChunkSchema,
  type UIMessage,
} from 'ai';
import { startModelServer, type ModelScript, type ModelServer } from '../../helpers/http-model-server';
import { createOpenAI } from '@ai-sdk/openai';
import { Agent } from '../../../src/agent/simple';
import { AgentTeam } from '../../../src/agent/team';
import { streamText } from '../../../src/ai/generate-text';
import { createPagesHandler, createRouteHandler } from '../../../src/ai/nextjs';
import { pipeUIMessageStreamToResponse, toUIMessageStreamResponse } from '../../../src/ai/ui-message';
import { reportUnhandledRejections } from '../../helpers/unhandled-rejections';

const chunksOf = (body: string) => body.split('\n\n').filter(Boolean).map(line => line.slice('data: '.length));

/** Every chunk, after checking it with ai's own schema. */
async function checked(response: Response): Promise<any[]> {
  const lines = chunksOf(await response.text());
  expect(lines.pop()).toBe('[DONE]');
  const chunks = lines.map(line => JSON.parse(line));
  for (const value of chunks) {
    expect(await uiMessageChunkSchema().validate!(value)).toMatchObject({ success: true });
  }
  return chunks;
}

describe('the useChat format', () => {
  let server: ModelServer;
  let logged: jest.SpyInstance;
  beforeEach(async () => {
    server = await startModelServer();
    logged = jest.spyOn(console, 'error').mockImplementation(() => {});
  });
  afterEach(async () => {
    jest.restoreAllMocks();
    await server.close();
  });

  const agent = (script: ModelScript, extra: object = {}) => {
    server.setScript(script);
    return new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'dummy', baseURL: server.url, verbose: false, ...extra });
  };
  const user = (text: string): UIMessage => ({ id: text, role: 'user', parts: [{ type: 'text', text }] });

  /** One round of `useChat`: its own transport, and the message it would show. */
  async function chat(handler: (request: Request) => Promise<Response>, messages: UIMessage[]) {
    const stream = await new DefaultChatTransport({
      api: 'http://localhost/api/chat',
      fetch: async (url, init) => handler(new Request(url as string, init)),
    }).sendMessages({ chatId: 'c', messageId: undefined, trigger: 'submit-message', abortSignal: undefined, messages });
    let message: UIMessage | undefined;
    let error: unknown;
    for await (const state of readUIMessageStream({ stream, onError: (e) => { error = e; } })) message = state;
    return { parts: message?.parts ?? [], message, error };
  }
  const textOf = (parts: any[]) => parts.filter(part => part.type === 'text').map(part => part.text).join('|');

  function weather({ city }: { city: string }) {
    if (city === 'Atlantis') throw new Error('no such city');
    return { city, sky: 'clear' };
  }
  const askWeather = [
    { text: 'Let me look.', tools: [{ name: 'weather', args: { city: 'Paris' } }, { name: 'weather', args: { city: 'Atlantis' } }] },
    { text: 'Clear in Paris.' },
  ];
  const weatherTool = {
    type: 'function' as const,
    function: { name: 'weather', description: 'w', parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] } },
  };
  const withTools = () => ({ tools: [weatherTool], toolFunctions: { weather: async (args: any) => weather(args) } });

  it('carries text, tool calls, results and tool errors, each in its step', async () => {
    const POST = createRouteHandler({ agent: agent(askWeather, withTools()), streaming: 'ui-message' });
    const { parts, message, error } = await chat(POST, [user('Weather?')]);
    expect(error).toBeUndefined();
    expect(parts.map(part => part.type)).toEqual(
      ['step-start', 'text', 'tool-weather', 'tool-weather', 'step-start', 'text']);
    expect(parts[2]).toMatchObject({ state: 'output-available', input: { city: 'Paris' }, output: '{"city":"Paris","sky":"clear"}' });
    expect(parts[3]).toMatchObject({ state: 'output-error', input: { city: 'Atlantis' }, errorText: expect.stringContaining('no such city') });
    expect(textOf(parts)).toBe('Let me look.|Clear in Paris.');
    // Or a page that sends tool results back by itself would ask again, for ever.
    expect(lastAssistantMessageIsCompleteWithToolCalls({ messages: [message!] })).toBe(false);
  });

  it('takes keys out of the text of a tool error', async () => {
    const chunks = await checked(toUIMessageStreamResponse(agent(
      [{ tools: [{ name: 'weather', args: { city: 'Paris' } }] }, { text: 'Sorry.' }],
      { tools: [weatherTool], toolFunctions: { weather: async () => { throw new Error('refused https://w.example/?key=abc123456789'); } } },
    ).streamEvents('go')));
    const { errorText } = chunks.find(chunk => chunk.type === 'tool-output-error')!;
    expect(errorText).toContain('refused https://w.example/?key=[REDACTED]');
  });

  it.each([true, false])('every chunk passes the schema (stream: %s)', async (stream) => {
    const chunks = await checked(toUIMessageStreamResponse(agent(askWeather, { ...withTools(), stream }).streamEvents('go')));
    expect(chunks[0]).toEqual({ type: 'start' });
    expect(chunks.at(-1)).toEqual({ type: 'finish' });
    expect(chunks.filter(chunk => chunk.type === 'text-delta').map(chunk => chunk.delta).join('')).toContain('Clear in Paris.');
  });

  it('takes agent.stream() too', async () => {
    const response = toUIMessageStreamResponse(agent([{ text: 'Hello there' }]).stream('go'));
    expect(response.headers.get('x-vercel-ai-ui-message-stream')).toBe('v1');
    expect(await checked(response)).toEqual([
      { type: 'start' }, { type: 'start-step' }, { type: 'text-start', id: 'text-1' },
      { type: 'text-delta', id: 'text-1', delta: 'Hello ' }, { type: 'text-delta', id: 'text-1', delta: 'there' },
      { type: 'text-end', id: 'text-1' }, { type: 'finish-step' }, { type: 'finish' },
    ]);
  });

  it('continues the conversation that useChat sends', async () => {
    const POST = createRouteHandler({ agent: agent([{ text: 'Ada' }]), streaming: 'ui-message' });
    const earlier: UIMessage = { id: 'a', role: 'assistant', parts: [{ type: 'step-start' }, { type: 'text', text: 'Hi Ada' }] };
    await chat(POST, [user('I am Ada'), earlier, user('Who am I?')]);
    expect(server.requests[0].messages.slice(1).map(message => message.content)).toEqual(['I am Ada', 'Hi Ada', 'Who am I?']);
  });

  it('never shows an answer that a guardrail had rejected', async () => {
    const guarded = agent([{ text: 'bad' }, { text: 'good' }], {
      maxGuardrailRetries: 1, guardrails: (text: string) => ({ status: text === 'good' ? 'passed' : 'failed', message: 'no' }) as any,
    });
    const { parts } = await chat(createRouteHandler({ agent: guarded, streaming: 'ui-message' }), [user('go')]);
    expect(textOf(parts)).toBe('good');
  });

  it('shows the structured answer of an agent with tools, not the draft before it', async () => {
    const script = [askWeather[0], { text: 'It is clear.' }, { text: '{"sky":"clear"}' }];
    const outputSchema = { type: 'object', properties: { sky: { type: 'string' } }, required: ['sky'], additionalProperties: false };
    const POST = createRouteHandler({ agent: agent(script, { ...withTools(), outputSchema }), streaming: 'ui-message' });
    const { parts } = await chat(POST, [user('Weather?')]);
    expect(textOf(parts)).toBe('Let me look.|{"sky":"clear"}');
  });

  it('does not log a visitor who left while a tool ran as an error', async () => {
    const visitor = new AbortController();
    // Named as Node's own reason is, which jest's realm does not take for an Error.
    const left = Object.assign(new Error('This operation was aborted'), { name: 'AbortError' });
    const slow = async () => { visitor.abort(left); return new Promise(() => {}); };
    const own = agent(askWeather, { ...withTools(), toolFunctions: { weather: slow } });
    await toUIMessageStreamResponse(own.streamEvents('go', { signal: visitor.signal })).text();
    expect(logged.mock.calls.filter(([text]) => String(text).startsWith('Chat stream error'))).toEqual([]);
  });

  it.each(['sequential', 'parallel'] as const)('shows the tool calls and the answer of a team (%s)', async (process) => {
    const worker = () => agent((request) => {
      const body = request.body as { messages: any[] };
      const said = JSON.stringify(body.messages);
      if (!said.includes('Look it up')) return { text: 'Take an umbrella.' };
      return body.messages.some(message => message.role === 'tool') ? { text: 'Clear.' } : askWeather[0];
    }, withTools());
    const team = new AgentTeam({ agents: [worker(), worker()], tasks: ['Look it up', 'Advise'], process, verbose: false });
    const { parts, error } = await chat(createRouteHandler({ agent: team, streaming: 'ui-message' }), [user('Weather?')]);
    expect(error).toBeUndefined();
    expect(parts.filter(part => part.type === 'tool-weather')).toHaveLength(2);
    expect(textOf(parts)).toBe('Take an umbrella.');
  });

  it('reports a team that ended without an answer', async () => {
    const result = { status: 'failed' as const, text: '', tasks: [], error: 'The plan was rejected.' };
    const response = toUIMessageStreamResponse((async function* () { yield { type: 'finish', text: '', result }; })());
    expect(await checked(response)).toEqual([{ type: 'error', errorText: 'An error occurred.' }]);
  });

  it('reports a failure without its details, which go to the console', async () => {
    const failing = () => agent(() => ({ status: 400, error: { message: 'secret detail' } }));
    const { error } = await chat(createRouteHandler({ agent: failing(), streaming: 'ui-message' }), [user('go')]);
    expect(String(error)).toContain('An error occurred.');
    expect(logged.mock.calls.flat().join()).toContain('secret detail');
    for (const source of [failing().stream('go'), failing().streamEvents('go')]) {
      expect(await checked(toUIMessageStreamResponse(source, { onError: e => `Sorry: ${(e as Error).message}` })))
        .toEqual([{ type: 'error', errorText: expect.stringMatching(/^Sorry: .*secret detail/) }]);
    }
  });

  it('takes the result of streamText(), as a handler or directly', async () => {
    server.setScript(() => ({ text: 'Hey' }));
    const handler = () => streamText({ model: createOpenAI({ apiKey: 'dummy', baseURL: server.url }).chat('m') as any, prompt: 'x' });
    const { parts } = await chat(createRouteHandler({ handler, streaming: 'ui-message' }), [user('go')]);
    expect(textOf(parts)).toBe('Hey');
    expect((await checked(toUIMessageStreamResponse(await handler()))).map(chunk => chunk.type)).toContain('text-delta');
    const plain = createRouteHandler({ handler: async () => 'just text', streaming: 'ui-message' });
    expect(textOf((await chat(plain, [user('go')])).parts)).toBe('just text');
  });

  it('sends chunks that are already in the format as they are', async () => {
    const own = [{ type: 'text-start', id: 'answer' }, { type: 'text-delta', id: 'answer', delta: 'x' }, { type: 'text-end', id: 'answer' }];
    expect(await checked(toUIMessageStreamResponse((async function* () { yield* own; })()))).toEqual(own);
  });

  it('leaves the other formats alone', async () => {
    const ask = async (streaming: boolean) => (await createRouteHandler({ agent: agent([{ text: 'Hi' }]), streaming })(
      new Request('http://localhost', { method: 'POST', body: JSON.stringify({ messages: [user('go')] }) }),
    )).text();
    expect(await ask(true)).toBe('data: {"type":"text","content":"Hi"}\n\ndata: {"type":"done"}\n\n');
    expect(await ask(false)).toBe('{"text":"Hi","response":"Hi"}');
  });

  describe('over Node.js responses', () => {
    let site: http.Server;
    let respond: (req: any, res: any) => unknown;
    let url: string;
    beforeEach(async () => {
      site = http.createServer((req, res) => {
        let raw = '';
        req.on('data', part => { raw += part; }).on('end', () => {
          const next = Object.assign(res, {
            status: (code: number) => { res.statusCode = code; return next; },
            json: (value: unknown) => res.end(JSON.stringify(value)),
          });
          respond(Object.assign(req, { body: JSON.parse(raw) }), next);
        });
      });
      await new Promise<void>(resolve => site.listen(0, '127.0.0.1', resolve));
      url = `http://127.0.0.1:${(site.address() as AddressInfo).port}`;
    });
    afterEach(async () => {
      site.closeAllConnections();
      await new Promise(resolve => site.close(resolve));
    });
    const post = (signal?: AbortSignal) =>
      fetch(url, { method: 'POST', body: JSON.stringify({ messages: [user('go')] }), signal });

    it.each<[string, () => typeof respond]>([
      ['createPagesHandler', () => createPagesHandler({ agent: agent([{ text: 'Hi' }]), streaming: 'ui-message' })],
      ['pipeUIMessageStreamToResponse', () => (_req, res) =>
        pipeUIMessageStreamToResponse(agent([{ text: 'Hi' }]).streamEvents('go'), res)],
    ])('%s sends the same stream', async (_name, make) => {
      respond = make();
      const response = await post();
      expect(response.headers.get('content-type')).toBe('text/event-stream');
      expect((await checked(response)).map(chunk => chunk.type)).toEqual(
        ['start', 'start-step', 'text-start', 'text-delta', 'text-end', 'finish-step', 'finish']);
    });

    it('createPagesHandler tells the visitor that the answer failed', async () => {
      respond = createPagesHandler({ agent: agent(() => ({ status: 400, error: { message: 'secret detail' } })), streaming: 'ui-message' });
      expect(await checked(await post())).toEqual([{ type: 'error', errorText: 'An error occurred.' }]);
    });

    it.each<[string, (quiet: Agent) => typeof respond]>([
      ['a route', quiet => async (req, res) => {
        const reader = (await createRouteHandler({ agent: quiet, streaming: 'ui-message' })(
          new Request('http://localhost', { method: 'POST', body: JSON.stringify(req.body) }))).body!.getReader();
        res.flushHeaders();
        res.on('close', () => { void reader.cancel(); });
        await reader.read();
      }],
      ['a page', quiet => createPagesHandler({ agent: quiet, streaming: 'ui-message' })],
    ])('%s stops the silent model when the visitor leaves, and logs nothing', async (_name, make) => {
      respond = make(agent(() => ({ hang: true })));
      const visitor = new AbortController();
      const asked = post(visitor.signal).catch(() => {});
      await server.waitForRequests(1);
      visitor.abort();
      await server.waitForAborts(1);
      await asked;
      await new Promise(resolve => setTimeout(resolve, 20));
      expect(logged).not.toHaveBeenCalled();
    });
  });
});

describe('A response that cannot be written to', () => {
  it.each(['works', 'throws'])('is ended or destroyed, and the program goes on: end() %s', async (end) => {
    let left = false;
    async function* events() {
      try {
        yield { type: 'text', delta: 'Hi' };
        yield { type: 'text', delta: 'there' };
      } finally {
        left = true;
      }
    }
    const response = { write: jest.fn(() => { throw new Error('write after end'); }), end: jest.fn(), destroy: jest.fn() };
    if (end === 'throws') response.end.mockImplementation(() => { throw new Error('no end'); });
    else response.end.mockImplementation(() => { Object.assign(response, { writableEnded: true }); });
    pipeUIMessageStreamToResponse(events() as any, response);
    await reportUnhandledRejections();
    expect(response.write).toHaveBeenCalled();
    expect(left).toBe(true);
    expect(response.end).toHaveBeenCalledTimes(1);
    expect(response.destroy).toHaveBeenCalledTimes(end === 'throws' ? 1 : 0);
  });
});
