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

const NEEDS_NONE = [
  'gpt-5.5', 'gpt-5.5-2026-04-23', 'gpt-5.6', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-5.6-luna', 'gpt-6-sol', 'openai/gpt-6-sol', 'gpt-6-luna',
];
const RESPONSES_ONLY = ['gpt-6-astra', 'gpt-6.1-sol', 'gpt-6.1-terra', 'gpt-6.2-sol', 'gpt-6.2-astra', 'gpt-6.3-astra'];

describe('tools on Chat Completions', () => {
  let server: http.Server;
  let baseURL: string;
  let bodies: any[] = [];

  beforeAll(async () => {
    server = http.createServer((req, res) => {
      let raw = '';
      req.on('data', (d) => { raw += d; });
      req.on('end', () => {
        const body = JSON.parse(raw);
        bodies.push(body);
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
    jest.spyOn(console, 'error').mockImplementation(() => {});
  });
  afterEach(() => jest.restoreAllMocks());

  it.each(NEEDS_NONE)('%s gets reasoning_effort "none" with tools, and only then', async (model) => {
    const service = new OpenAIService(model, { apiKey: 'test', baseURL });
    await service.generateChat(messages, 0.7, tools);
    await service.streamChatWithTools(messages, 0.7, tools);
    await service.generateChat(messages);
    expect(bodies.map((b) => b.reasoning_effort)).toEqual(['none', 'none', undefined]);
    expect(bodies.map((b) => 'temperature' in b)).toEqual([false, false, false]);
  });

  it.each(['gpt-5', 'gpt-5.4', 'gpt-5.5-pro', 'o3-mini', 'gpt-4o-mini'])('%s is sent without an effort', (model) => {
    expect(openaiSamplingParams(model, 0.7, true)).not.toHaveProperty('reasoning_effort');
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
