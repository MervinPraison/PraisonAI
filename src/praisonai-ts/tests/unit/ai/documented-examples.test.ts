/**
 * The examples documented for `praisonai/ai`, run through the real `ai` package
 * with a scripted model. A mocked `generateText` is what hid their failures.
 */
import { EventEmitter } from 'node:events';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { MockLanguageModelV3, convertArrayToReadableStream } from 'ai/test';
import { z } from 'zod';
import { generateText, streamText } from '../../../src/ai/generate-text';
import { createAgentLoop } from '../../../src/ai/agent-loop';
import { createPagesHandler, createRouteHandler } from '../../../src/ai/nextjs';
import { Agent } from '../../../src/agent/simple';

jest.unmock('openai');

const usage = { inputTokens: { total: 10, noCache: 10 }, outputTokens: { total: 5, text: 5 } };
const callTool = (toolCallId = 'c1') => ({
  content: [
    { type: 'text', text: 'Looking.' },
    { type: 'tool-call', toolCallId, toolName: 'getWeather', input: '{"city":"Paris"}' },
  ],
  finishReason: { unified: 'tool-calls', raw: 'tool_calls' }, usage, warnings: [],
});
const say = (text: string) => ({
  content: [{ type: 'text', text }], finishReason: { unified: 'stop', raw: 'stop' }, usage, warnings: [],
});

/** A model that answers with `script`, one entry per request, repeating the last. */
function scripted(...script: any[]): any {
  const seen: any[] = [];
  const next = (options: any) => { seen.push(options); return script[Math.min(seen.length, script.length) - 1]; };
  const model = new MockLanguageModelV3({
    doGenerate: async (options: any) => next(options),
    doStream: async (options: any) => {
      const reply = next(options);
      return {
        stream: convertArrayToReadableStream<any>([
          { type: 'stream-start', warnings: [] },
          ...reply.content.flatMap((part: any) => part.type === 'text'
            ? [{ type: 'text-start', id: 't' }, { type: 'text-delta', id: 't', delta: part.text }, { type: 'text-end', id: 't' }]
            : [part]),
          { type: 'finish', finishReason: reply.finishReason, usage },
        ]),
      };
    },
  });
  return Object.assign(model, { seen });
}

const weather = {
  description: 'Get weather for a city',
  parameters: z.object({ city: z.string() }),
  execute: async ({ city }: any) => `Weather in ${city}: 20°C`,
};
const weatherJson = {
  description: 'Get weather for a city',
  parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
  execute: async ({ city }: any) => ({ city, temperature: 20 }),
};

describe('generateText', () => {
  it.each([['zod', weather], ['JSON', weatherJson]])('answers after a tool call (%s schema)', async (_kind, tool) => {
    const model = scripted(callTool(), say('It is 20C'));
    const steps: any[] = [];
    const onFinish = jest.fn();
    const result = await generateText({
      model, prompt: 'What is the weather in Paris?', tools: { getWeather: tool }, maxSteps: 5,
      onStepFinish: step => { steps.push(step); }, onFinish,
    });

    expect(result.text).toBe('It is 20C');
    expect(model.seen).toHaveLength(2);
    expect(model.seen[0].tools[0].inputSchema.properties).toEqual({ city: { type: 'string' } });
    expect(result.toolCalls[0].args).toEqual({ city: 'Paris' });
    expect(JSON.stringify(result.toolResults[0].result)).toContain('Paris');
    expect(result.usage).toMatchObject({ promptTokens: 20, completionTokens: 10, totalTokens: 30 });
    expect(steps[0]).toMatchObject({ text: 'Looking.', usage: { promptTokens: 10 }, toolCalls: [{ args: { city: 'Paris' } }] });
    expect(onFinish.mock.calls[0][0]).toMatchObject({ text: 'It is 20C', usage: { promptTokens: 20 } });
    expect(result.responseMessages.length).toBeGreaterThan(0);
  });

  it('stops at maxSteps', async () => {
    const model = scripted(callTool());
    await generateText({ model, prompt: 'x', tools: { getWeather: weather }, maxSteps: 3 });
    expect(model.seen).toHaveLength(3);
  });

  it('accepts the documented message shapes', async () => {
    const model = scripted(say('ok'));
    await generateText({
      model,
      messages: [
        { role: 'system', content: 'Be brief' },
        { role: 'user', content: [{ type: 'image', image: new Uint8Array([1, 2]), mimeType: 'image/png' }] },
        { role: 'assistant', content: '', toolCalls: [{ type: 'tool-call', toolCallId: 'a', toolName: 'f', args: { x: 1 } }] },
        { role: 'tool', toolCallId: 'a', content: [{ type: 'tool-result', toolCallId: 'a', toolName: 'f', result: { y: 2 } }] },
        // What convertToModelMessages() returns.
        { role: 'assistant', content: '', toolCalls: [{ id: 'b', type: 'function', function: { name: 'g', arguments: '{"z":3}' } } as any] },
        { role: 'tool', toolCallId: 'b', content: 'plain' },
        { role: 'user', content: 'go' },
      ],
    });
    const { prompt } = model.seen[0];
    expect(prompt[0]).toMatchObject({ role: 'system', content: 'Be brief' });
    expect(prompt[1].content[0]).toMatchObject({ type: 'file', mediaType: 'image/png' });
    expect(prompt[2].content[0]).toMatchObject({ toolName: 'f', input: { x: 1 } });
    expect(prompt[3].content[0].output).toEqual({ type: 'json', value: { y: 2 } });
    expect(prompt[4].content[0]).toMatchObject({ toolName: 'g', input: { z: 3 } });
    expect(prompt[5].content[0]).toMatchObject({ toolName: 'g', output: { type: 'text', value: 'plain' } });
  });
});

describe('streamText', () => {
  it('streams past a tool call and reports the documented fields', async () => {
    const chunks: any[] = [];
    const result = await streamText({
      model: scripted(callTool(), say('It is 20C')), prompt: 'x', tools: { getWeather: weather }, maxSteps: 5,
      onChunk: chunk => { chunks.push(chunk); },
    });
    let text = '';
    for await (const piece of result.textStream) text += piece;
    expect(text).toBe('Looking.It is 20C');
    expect(chunks.find(chunk => chunk.type === 'text-delta').textDelta).toBe('Looking.');
    expect((await result.toolCalls)[0].args).toEqual({ city: 'Paris' });
    expect(await result.usage).toMatchObject({ promptTokens: 20 });
    expect(await result.steps).toHaveLength(2);
  });

  it('fullStream parts and toDataStreamResponse match their types', async () => {
    const options = { prompt: 'x', tools: { getWeather: weather }, maxSteps: 5 };
    const parts: any[] = [];
    for await (const part of (await streamText({ ...options, model: scripted(callTool(), say('B')) })).fullStream) parts.push(part);
    expect(parts.find(part => part.type === 'tool-result').toolResult).toEqual({
      toolCallId: 'c1', toolName: 'getWeather', result: 'Weather in Paris: 20°C',
    });
    const response = (await streamText({ model: scripted(say('C')), prompt: 'x' })).toDataStreamResponse();
    expect(await response.text()).toContain('"C"');
  });
});

describe('createAgentLoop', () => {
  it('finishes a run that uses a tool', async () => {
    const model = scripted(callTool(), say('It is 20C'));
    const result = await createAgentLoop({
      model, system: 'You are a helpful assistant', tools: { getWeather: weatherJson }, maxSteps: 5,
    }).run('Weather in Paris?');
    expect(result).toMatchObject({ text: 'It is 20C', totalUsage: { promptTokens: 20, completionTokens: 10, totalTokens: 30 } });
    expect(model.seen[1].prompt.map((message: any) => message.role)).toEqual(['system', 'user', 'assistant', 'tool']);
  });

  it('tells the model about a rejected and a failing call', async () => {
    const model = scripted(callTool('c1'), callTool('c2'), say('Sorry'));
    const execute = jest.fn(async () => { throw new Error('boom'); });
    const result = await createAgentLoop({
      model, tools: { getWeather: { ...weather, execute } }, onToolCall: async call => call.toolCallId !== 'c1',
    }).run('x');
    expect(result.text).toBe('Sorry');
    expect(execute).toHaveBeenCalledTimes(1);
    expect(result.steps[0].toolResults).toEqual([expect.objectContaining({ isError: true, result: expect.stringMatching(/rejected/) })]);
    expect(JSON.stringify(model.seen[2].prompt)).toContain('boom');
  });

  it('ends when an answer without tool calls was cut short', async () => {
    const model = scripted({ ...say('Half an ans'), finishReason: { unified: 'length', raw: 'length' } });
    expect((await createAgentLoop({ model }).run('x')).finishReason).toBe('length');
    expect(model.seen).toHaveLength(1);
  });

  it('hands its abort signal to the model and the tools, and asks nothing more once it aborts', async () => {
    const stop = new AbortController();
    const model = scripted(callTool(), say('too late'));
    let given: AbortSignal | undefined;
    const execute = async (_: unknown, options?: { abortSignal?: AbortSignal }) => { given = options?.abortSignal; stop.abort(); return 'x'; };
    const run = createAgentLoop({ model, tools: { getWeather: { ...weather, execute } }, abortSignal: stop.signal }).run('x');
    await expect(run).rejects.toThrow();
    expect(given?.aborted).toBe(true);
    expect(model.seen).toHaveLength(1);
  });
});

describe('createRouteHandler', () => {
  const bodies: any[] = [];
  let server: http.Server;
  let agent: Agent;

  beforeAll(async () => {
    server = http.createServer((req, res) => {
      let raw = '';
      req.on('data', chunk => { raw += chunk; });
      req.on('end', () => {
        const body = JSON.parse(raw);
        bodies.push(body);
        const base = { id: 'c', created: 1, model: body.model };
        if (!body.stream) {
          res.writeHead(200, { 'content-type': 'application/json' });
          return res.end(JSON.stringify({ ...base, object: 'chat.completion', choices: [{ index: 0, message: { role: 'assistant', content: 'Hello' }, finish_reason: 'stop' }] }));
        }
        res.writeHead(200, { 'content-type': 'text/event-stream' });
        for (const [delta, finish_reason] of [[{ content: 'Hel' }, null], [{ content: 'lo' }, null], [{}, 'stop']]) {
          res.write(`data: ${JSON.stringify({ ...base, object: 'chat.completion.chunk', choices: [{ index: 0, delta, finish_reason }] })}\n\n`);
        }
        res.end('data: [DONE]\n\n');
      });
    });
    await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
    agent = new Agent({
      instructions: 'You are a helpful assistant.', llm: 'gpt-4o-mini', apiKey: 'test', verbose: false,
      baseURL: `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`,
    });
  });
  afterAll(async () => {
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  });
  beforeEach(() => { bodies.length = 0; });

  const post = (handler: (request: Request) => Promise<Response>, body: unknown) =>
    handler(new Request('http://localhost/api/chat', { method: 'POST', body: JSON.stringify(body) }));

  it('answers with an agent, as the page does', async () => {
    const response = await post(createRouteHandler({ agent }), { message: 'Hi' });
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({ text: 'Hello', response: 'Hello' });
  });

  it('gives every request its own conversation', async () => {
    const POST = createRouteHandler({ agent });
    await post(POST, { message: 'first visitor' });
    await post(POST, { messages: [
      { role: 'user', content: 'mine' },
      { role: 'assistant', parts: [{ type: 'text', text: 'yes' }] },
      { role: 'system', content: 'new rules' },
      { role: 'user', content: 'and now?' },
    ] });
    expect(bodies[1].messages.slice(1).map((message: any) => message.content)).toEqual(['mine', 'yes', 'and now?']);
    expect(agent.getHistory()).toEqual([]);
  });

  it('streams events the documented client can read', async () => {
    const response = await post(createRouteHandler({ agent, streaming: true }), { message: 'Hi' });
    const events = (await response.text()).trim().split('\n\n').map(line => JSON.parse(line.slice('data: '.length)));
    expect(events).toEqual([{ type: 'text', content: 'Hel' }, { type: 'text', content: 'lo' }, { type: 'done' }]);
  });

  describe('when the visitor leaves while the model is silent', () => {
    let silent: http.Server;
    let quiet: Agent;
    let asked: Promise<void>;
    let closed: Promise<string>;
    const soon = (what: Promise<string>) =>
      Promise.race([what, new Promise<string>(resolve => setTimeout(resolve, 20_000, 'still running').unref())]);

    beforeEach(async () => {
      jest.spyOn(console, 'error').mockImplementation(() => {}); // the agent logs a cancelled run
      let onAsked: () => void;
      let onClosed: (value: string) => void;
      asked = new Promise(resolve => { onAsked = resolve; });
      closed = new Promise(resolve => { onClosed = resolve; });
      silent = http.createServer((req, res) => {
        res.writeHead(200, { 'content-type': 'text/event-stream' });
        res.flushHeaders();
        res.on('close', () => onClosed('stopped'));
        req.resume().on('end', () => onAsked());
      });
      await new Promise<void>(resolve => silent.listen(0, '127.0.0.1', resolve));
      quiet = new Agent({
        instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', verbose: false,
        baseURL: `http://127.0.0.1:${(silent.address() as AddressInfo).port}/v1`,
      });
    });
    afterEach(async () => {
      jest.restoreAllMocks();
      silent.closeAllConnections();
      await new Promise(resolve => silent.close(resolve));
    });

    it('createRouteHandler stops the model request at once', async () => {
      const response = await post(createRouteHandler({ agent: quiet, streaming: true }), { message: 'Hi' });
      const reader = response.body!.getReader();
      reader.read().catch(() => {});
      await asked;
      void reader.cancel();
      expect(await soon(closed)).toBe('stopped');
    });

    it('createRouteHandler stops it too when the host only aborts the request', async () => {
      const visitor = new AbortController();
      const response = await createRouteHandler({ agent: quiet, streaming: true })(new Request('http://localhost/api/chat', {
        method: 'POST', body: JSON.stringify({ message: 'Hi' }), signal: visitor.signal,
      }));
      const text = response.text().catch(() => '');
      await asked;
      visitor.abort();
      expect(await soon(closed)).toBe('stopped');
      await text;
    });

    it('createPagesHandler stops the model request at once', async () => {
      const res = Object.assign(new EventEmitter(), { setHeader: jest.fn(), write: jest.fn(), end: jest.fn() });
      const handled = createPagesHandler({ agent: quiet, streaming: true })({ method: 'POST', body: { message: 'Hi' } }, res);
      await asked;
      res.emit('close');
      expect(await soon(closed)).toBe('stopped');
      await handled;
      expect(res.write).not.toHaveBeenCalled();
    });

    it("still follows the agent's own signal", async () => {
      const shutdown = new AbortController();
      (quiet as any).signal = shutdown.signal;
      const response = await post(createRouteHandler({ agent: quiet, streaming: true }), { message: 'Hi' });
      const text = response.text();
      await asked;
      shutdown.abort();
      expect(await soon(closed)).toBe('stopped');
      expect(await text).toContain('"type":"error"');
    });
  });

  it('answers 400 when there is no message, and refuses a config without an agent or handler', async () => {
    expect((await post(createRouteHandler({ agent }), {})).status).toBe(400);
    expect(() => createRouteHandler({})).toThrow(/agent/);
  });

  it('still takes a handler, streaming or not', async () => {
    const handler = async () => streamText({ model: scripted(say('Hey')), prompt: 'x' });
    expect(await (await post(createRouteHandler({ handler }), {})).text()).toBe('data: {"text":"Hey"}\n\ndata: [DONE]\n\n');
    expect(await (await post(createRouteHandler({ handler, streaming: false }), {})).json()).toMatchObject({ text: 'Hey', usage: { promptTokens: 10 } });
  });

  it('createPagesHandler takes an agent too', async () => {
    const json = jest.fn();
    await createPagesHandler({ agent })({ method: 'POST', body: { message: 'Hi' } }, { status: () => ({ json }) });
    expect(json).toHaveBeenCalledWith({ text: 'Hello', response: 'Hello' });
  });

  it('createPagesHandler asks Next.js not to compress a stream, which would hold it back until the end', async () => {
    const res = { setHeader: jest.fn(), write: jest.fn(), end: jest.fn() };
    await createPagesHandler({ agent, streaming: true })({ method: 'POST', body: { message: 'Hi' } }, res);
    expect(res.setHeader).toHaveBeenCalledWith('Cache-Control', expect.stringContaining('no-transform'));
    expect(res.write).toHaveBeenCalledTimes(3);
  });
});

describe('enableDevTools', () => {
  let warn: jest.SpyInstance;
  beforeEach(() => {
    jest.resetModules();
    jest.spyOn(console, 'log').mockImplementation(() => {});
    warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
  });
  afterEach(() => {
    jest.restoreAllMocks();
    jest.dontMock('@ai-sdk/devtools');
    jest.dontMock('ai');
    delete process.env.AI_SDK_DEVTOOLS_PORT;
  });

  it('records through model middleware (devtools for ai 6), and stops when disabled', async () => {
    const recorded = jest.fn();
    jest.doMock('@ai-sdk/devtools', () => ({
      devToolsMiddleware: () => ({
        specificationVersion: 'v3',
        wrapGenerate: ({ doGenerate }: any) => { recorded(); return doGenerate(); },
      }),
    }), { virtual: true });
    const devtools = await import('../../../src/ai/devtools');
    const text = await import('../../../src/ai/generate-text');
    await devtools.enableDevTools({ enabled: true });
    expect(devtools.getDevToolsUrl()).toBe('http://localhost:4983');
    await text.generateText({ model: scripted(say('a')), prompt: 'x' });
    await devtools.disableDevTools();
    await text.generateText({ model: scripted(say('b')), prompt: 'x' });
    expect(recorded).toHaveBeenCalledTimes(1);
  });

  it('registers telemetry once (devtools for ai 7), and stops when disabled', async () => {
    const onStart = jest.fn();
    const registerTelemetry = jest.fn();
    jest.doMock('@ai-sdk/devtools', () => ({ DevToolsTelemetry: () => ({ onStart }), devToolsMiddleware: jest.fn() }), { virtual: true });
    jest.doMock('ai', () => ({ registerTelemetry }));
    const { enableDevTools, disableDevTools, isDevToolsEnabled } = await import('../../../src/ai/devtools');
    await enableDevTools({ enabled: true });
    const [integration] = registerTelemetry.mock.calls[0];
    expect(isDevToolsEnabled()).toBe(true);
    expect(integration.onStart).toBe(onStart);
    await disableDevTools();
    expect(integration.onStart).toBeUndefined();
    await enableDevTools({ enabled: true });
    expect(integration.onStart).toBe(onStart);
    expect(registerTelemetry).toHaveBeenCalledTimes(1);
  });

  it('says so when nothing was enabled', async () => {
    jest.doMock('@ai-sdk/devtools', () => ({}), { virtual: true });
    const { enableDevTools, isDevToolsEnabled } = await import('../../../src/ai/devtools');
    await enableDevTools();
    await enableDevTools({ enabled: true });
    expect(isDevToolsEnabled()).toBe(false);
    expect(warn.mock.calls.map(call => call[0])).toEqual([
      expect.stringMatching(/not recording/), expect.stringMatching(/not recording/),
    ]);
  });
});
