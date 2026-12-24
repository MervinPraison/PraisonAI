/**
 * Which OpenAI models take tools on Chat Completions, as OpenAI documents it.
 * The rule and its sources are in OPENAI_CHAT_TOOL_RULES (src/llm/openai.ts).
 */
jest.unmock('openai');

import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { OpenAIService, openaiSamplingParams } from '../../../src/llm/openai';

const tools = [{ type: 'function' as const, function: { name: 'add', description: 'add', parameters: { type: 'object', properties: {} } } }];
const messages = [{ role: 'user' as const, content: 'hi' }];

const NEEDS_NONE = ['gpt-6-sol', 'openai/gpt-6-sol', 'gpt-6-luna'];
const RESPONSES_ONLY = ['gpt-6-astra', 'gpt-6.1-sol', 'gpt-6.1-terra', 'gpt-6.2-sol', 'gpt-6.2-astra', 'gpt-6.3-astra'];

describe('tools on Chat Completions', () => {
  let server: http.Server;
  let baseURL: string;
  let bodies: any[] = [];
  /** Refuses a request the way OpenAI does. */
  let refuse: (body: any) => string | undefined = () => undefined;
  let refusalStatus: (body: any) => number = () => 400;

  beforeAll(async () => {
    server = http.createServer((req, res) => {
      let raw = '';
      req.on('data', (d) => { raw += d; });
      req.on('end', () => {
        const body = JSON.parse(raw);
        bodies.push(body);
        const refusal = refuse(body);
        if (refusal) {
          res.writeHead(refusalStatus(body), { 'content-type': 'application/json' });
          res.end(JSON.stringify({ error: { message: refusal, type: 'invalid_request_error', param: /reasoning_effort/.test(refusal) ? 'reasoning_effort' : null } }));
          return;
        }
        if (body.stream) {
          res.writeHead(200, { 'content-type': 'text/event-stream' });
          res.end(`data: ${JSON.stringify({ choices: [{ index: 0, delta: { content: 'ok' }, finish_reason: 'stop' }] })}\n\ndata: [DONE]\n\n`);
          return;
        }
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }] }));
      });
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    baseURL = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`;
  });
  afterAll(async () => {
    server.closeAllConnections();
    await new Promise((resolve) => server.close(resolve));
  });
  beforeEach(() => {
    bodies = [];
    refuse = () => undefined;
    refusalStatus = () => 400;
    jest.spyOn(console, 'error').mockImplementation(() => {});
  });
  afterEach(() => jest.restoreAllMocks());

  it.each(NEEDS_NONE)('%s gets reasoning_effort "none" with tools, and only then', (model) => {
    const openai = 'https://api.openai.com/v1';
    expect(openaiSamplingParams(model, 0.7, true, false, openai)).toEqual({ reasoning_effort: 'none' });
    expect(openaiSamplingParams(model, 0.7, true)).toEqual({ reasoning_effort: 'none' });
    expect(openaiSamplingParams(model, 0.7, false, false, openai)).toEqual({});
  });

  it.each(['gpt-5', 'gpt-5.4', 'gpt-5.5', 'gpt-5.5-pro', 'gpt-5.6-sol', 'o3-mini', 'gpt-4o-mini'])('%s is sent without an effort', (model) => {
    expect(openaiSamplingParams(model, 0.7, true)).not.toHaveProperty('reasoning_effort');
  });

  it('keeps the reasoning of a model that is served through a gateway', async () => {
    await new OpenAIService('openai/gpt-6-sol', { apiKey: 'test', baseURL }).generateChat(messages, 0.7, tools);
    expect(bodies[0]).not.toHaveProperty('reasoning_effort');
  });

  const refusal = (body: any) => body.tools && body.reasoning_effort !== 'none'
    ? `Function tools with reasoning_effort are not supported for ${body.model} in /v1/chat/completions. To use function tools, use /v1/responses or set reasoning_effort to 'none'.`
    : undefined;

  it.each([
    ['generateChat', 'gpt-5.6-sol', (s: OpenAIService) => s.generateChat(messages, 0.7, tools)],
    ['streamChatWithTools', 'gpt-5.6-terra', (s: OpenAIService) => s.streamChatWithTools(messages, 0.7, tools)],
  ])('%s asks again without reasoning when the server refuses it with tools, once per model', async (_name, model, run) => {
    refuse = refusal;
    for (let i = 0; i < 2; i++) {
      expect((await run(new OpenAIService(model, { apiKey: 'test', baseURL }))).content).toBe('ok');
    }
    expect(bodies.map((b) => b.reasoning_effort)).toEqual([undefined, 'none', 'none']);
  });

  it('reports the first refusal when the model does not take "none" either', async () => {
    refuse = (body) => refusal(body) ?? (body.tools && "Unsupported value: 'reasoning_effort' does not support 'none' with this model.");
    const service = new OpenAIService('gpt-6.3-astra', { apiKey: 'test', baseURL });
    await expect(service.generateChat(messages, 0.7, tools)).rejects.toThrow(/use \/v1\/responses/);
    expect(bodies).toHaveLength(2);
  });

  it.each([
    [401, 'Incorrect API key provided'],
    [400, 'This model has a maximum context length of 10 tokens'],
  ])('reports a %s of the second request that has nothing to do with "none"', async (status, message) => {
    refuse = (body) => refusal(body) ?? message;
    refusalStatus = (body) => (body.reasoning_effort === 'none' ? status : 400);
    const service = new OpenAIService('gpt-5.4-second-error', { apiKey: 'test', baseURL });
    await expect(service.generateChat(messages, 0.7, tools)).rejects.toMatchObject({ status, message: expect.stringContaining(message) });
    expect(bodies).toHaveLength(2);
  });

  it.each(RESPONSES_ONLY)('%s with tools fails before any request, naming the Responses API', async (model) => {
    const fetchSpy = jest.fn();
    const service = new OpenAIService(model, { apiKey: 'test', baseURL: 'https://api.openai.com/v1', fetch: fetchSpy as any });
    await expect(service.generateChat(messages, 0.7, tools)).rejects.toThrow(/Responses API/);
    await expect(service.streamChatWithTools(messages, 0.7, tools)).rejects.toThrow(/Responses API/);
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it('leaves the same models alone behind another base URL, and without tools', async () => {
    const service = new OpenAIService('gpt-6.2-sol', { apiKey: 'test', baseURL });
    await service.generateChat(messages, 0.7, tools);
    await service.generateChat(messages);
    expect(bodies).toHaveLength(2);
    expect(bodies[0]).not.toHaveProperty('reasoning_effort');
  });
});
