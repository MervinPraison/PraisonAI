/**
 * maxTokens / reasoningEffort / seed / parallel over a real socket.
 *
 * These options are added to the JSON body after the OpenAI client has built
 * the request. A fake `fetch` never checks that headers and body still agree,
 * so this suite sends every case to a real local HTTP server.
 */
process.env.PRAISONAI_PARITY_SILENT = '1';

jest.unmock('openai');

import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { Agent, type SimpleAgentConfig } from '../../../src/agent/simple';

interface Seen { body: any; contentLength?: string; bytes: number; headers: http.IncomingHttpHeaders }

const seen: Seen[] = [];
let server: http.Server;
let baseURL: string;

beforeAll(async () => {
  server = http.createServer((req, res) => {
    const parts: Buffer[] = [];
    req.on('data', (part) => parts.push(part));
    req.on('end', () => {
      const raw = Buffer.concat(parts);
      const body = JSON.parse(raw.toString('utf8'));
      seen.push({ body, contentLength: req.headers['content-length'], bytes: raw.length, headers: req.headers });
      if (req.url === '/v1/messages') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({
          id: 'm', type: 'message', role: 'assistant', model: body.model, stop_reason: 'end_turn', stop_sequence: null,
          content: [{ type: 'text', text: 'Hi' }], usage: { input_tokens: 1, output_tokens: 1 },
        }));
      } else if (body.stream) {
        res.writeHead(200, { 'content-type': 'text/event-stream' });
        res.end(
          'data: {"choices":[{"index":0,"delta":{"content":"Hi"}}]}\n\n' +
          'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
        );
      } else {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({
          id: 'c', object: 'chat.completion', created: 0, model: body.model,
          choices: [{ index: 0, message: { role: 'assistant', content: 'Hi' }, finish_reason: 'stop' }],
        }));
      }
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  baseURL = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`;
});

afterAll(async () => {
  server.closeAllConnections?.();
  await new Promise((resolve) => server.close(resolve));
});

beforeEach(() => { seen.length = 0; });

type Case = [name: string, config: Partial<SimpleAgentConfig>, chat: Record<string, unknown>, expected: Record<string, unknown>];

const mini = { model: 'gpt-4o-mini', maxTokens: 50 };
const cases: Case[] = [
  ['no option', { model: 'gpt-4o-mini' }, {}, {}],
  ['llm.maxTokens', { llm: mini }, {}, { max_tokens: 50 }],
  ['reasoningEffort', { model: 'gpt-5-mini', reasoningEffort: 'low' }, {}, { reasoning_effort: 'low' }],
  ['toolConfig.parallel', { model: 'gpt-4o-mini', toolConfig: { parallel: true }, tools: [function now() { return 1; }] }, {}, { parallel_tool_calls: true }],
  ['chat seed', { model: 'gpt-4o-mini' }, { seed: 7 }, { seed: 7 }],
  ['own fetch + maxTokens', { llm: mini, fetch: (url, init) => fetch(url, init) }, {}, { max_tokens: 50 }],
];

describe.each([false, true])('request options over real HTTP (stream: %s)', (stream) => {
  it.each(cases)('%s', async (_name, config, chat, expected) => {
    const agent = new Agent({ instructions: 'x', verbose: false, stream, apiKey: 'test', baseURL, ...config });

    let text = '';
    // Non-ASCII, so a length counted in characters would be wrong too.
    if (stream) for await (const token of agent.stream('héllo ✓', chat as any)) text += token;
    else text = await agent.chat('héllo ✓', undefined, undefined, chat as any);

    expect(text).toBe('Hi');
    expect(seen).toHaveLength(1);
    expect(seen[0].body).toMatchObject(expected);
    if (seen[0].contentLength !== undefined) expect(Number(seen[0].contentLength)).toBe(seen[0].bytes);
    expect(seen[0].headers.authorization).toBe('Bearer test');
    expect(seen[0].headers['content-type']).toBe('application/json');
  });
});

it('leaves parallel_tool_calls out of a request without tools, which OpenAI would refuse', async () => {
  const agent = new Agent({
    instructions: 'x', verbose: false, stream: false, apiKey: 'test', baseURL, llm: mini, toolConfig: { parallel: true },
  });

  await expect(agent.chat('hi')).resolves.toBe('Hi');
  expect(seen[0].body).toMatchObject({ max_tokens: 50 });
  expect(seen[0].body).not.toHaveProperty('parallel_tool_calls');
});

it('sends Anthropic only the options its API knows', async () => {
  const agent = new Agent({
    instructions: 'x', verbose: false, stream: false, apiKey: 'test', baseURL,
    llm: { model: 'anthropic/claude-sonnet-5-5', maxTokens: 50 }, reasoningEffort: 'low', toolConfig: { parallel: true },
  });

  await expect(agent.chat('hi', undefined, undefined, { seed: 7 })).resolves.toBe('Hi');
  expect(Object.keys(seen[0].body).sort()).toEqual(['max_tokens', 'messages', 'model', 'output_config', 'system']);
  expect(seen[0].body).toMatchObject({ max_tokens: 50, output_config: { effort: 'low' } });
});

it.each(['chat', 'start'] as const)('%s(prompt, options) sends the options and stops with their signal', async (method) => {
  const agent = new Agent({ instructions: 'x', verbose: false, stream: false, apiKey: 'test', baseURL, model: 'gpt-4o-mini' });
  const run = (prompt: string, options: object) => (method === 'chat' ? agent.chat(prompt, options) : agent.start(prompt, options));

  await expect(run('Go on from {{previous}}', { seed: 7, previousResult: 'step one' })).resolves.toBe('Hi');
  expect(seen[0].body).toMatchObject({ seed: 7 });
  expect(JSON.stringify(seen[0].body.messages)).toContain('Go on from step one');

  await expect(run('hi', { signal: AbortSignal.abort() })).rejects.toThrow('cancelled');
  expect(seen).toHaveLength(1);
});

it('takes a list with one user message, as the vision page shows it', async () => {
  const agent = new Agent({ instructions: 'x', verbose: false, stream: false, apiKey: 'test', baseURL, model: 'gpt-4o-mini' });

  await agent.chat([{ role: 'user', content: [{ type: 'text', text: 'What is this?' }, { type: 'image', url: 'https://example.com/a.jpg' }] }]);
  expect(seen[0].body.messages.at(-1)).toEqual({
    role: 'user',
    content: [{ type: 'text', text: 'What is this?' }, { type: 'image_url', image_url: { url: 'https://example.com/a.jpg' } }],
  });
});
