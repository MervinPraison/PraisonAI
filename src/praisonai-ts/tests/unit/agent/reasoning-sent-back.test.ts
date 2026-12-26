/**
 * DeepSeek and Kimi think before each message, and refuse the next request of a
 * chat with tools unless every earlier message comes back with its
 * `reasoning_content`. The server here checks that, as theirs do.
 */
import { mkdtempSync, rmSync } from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Agent } from '../../../src/agent/simple';

const weather = { name: 'weather', description: 'w', parameters: { type: 'object', properties: {} }, execute: () => 'sun' };
const requests: any[] = [];
/** Some servers count the calls of each reply from zero. */
let idOf = (thought: number) => `call_${thought}`;
let server: http.Server;
let url: string;

beforeAll(async () => {
  let thoughts = 0;
  server = http.createServer((req, res) => {
    let raw = '';
    req.on('data', (piece) => { raw += piece; });
    req.on('end', () => {
      const body = JSON.parse(raw);
      requests.push(body);
      const earlier = body.messages.filter((each: any) => each.role === 'assistant');
      if (body.tools && earlier.some((each: any) => typeof each.reasoning_content !== 'string')) {
        res.writeHead(400, { 'content-type': 'application/json' });
        return res.end(JSON.stringify({ error: { message: 'The `reasoning_content` in the thinking mode must be passed back to the API.' } }));
      }
      const asks = body.messages.at(-1).role === 'user';
      const thought = `thought ${++thoughts}`;
      const calls = [{ index: 0, id: idOf(thoughts), type: 'function', function: { name: 'weather', arguments: '{}' } }];
      const said = asks ? { content: null, tool_calls: calls } : { content: 'sunny' };
      const base = { id: 'c', created: 1, model: body.model };
      const finish_reason = asks ? 'tool_calls' : 'stop';
      if (!body.stream) {
        res.writeHead(200, { 'content-type': 'application/json' });
        return res.end(JSON.stringify({ ...base, object: 'chat.completion', choices: [{ index: 0, message: { role: 'assistant', reasoning_content: thought, ...said }, finish_reason }] }));
      }
      res.writeHead(200, { 'content-type': 'text/event-stream' });
      const send = (delta: object, finish: string | null = null) =>
        res.write(`data: ${JSON.stringify({ ...base, object: 'chat.completion.chunk', choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`);
      send({ role: 'assistant', content: null, reasoning_content: thought.slice(0, 4) });
      send({ reasoning_content: thought.slice(4) });
      send(said);
      send({}, finish_reason);
      res.end('data: [DONE]\n\n');
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`;
});
afterAll(() => { server.closeAllConnections(); server.close(); });
beforeEach(() => { requests.length = 0; });

it.each(['deepseek-flash', 'openai/deepseek-flash', 'nvidia-nim/moonshotai/kimi'].flatMap((llm) => [[llm, false], [llm, true]] as const))(
  'sends the reasoning of %s back with its messages, stream %s', async (llm, stream) => {
    const agent = new Agent({ instructions: 'x', verbose: false, llm, stream, apiKey: 'k', baseURL: url, tools: [weather] } as any);
    expect(await agent.chat('Weather?')).toBe('sunny');
    expect(await agent.chat('And tomorrow?')).toBe('sunny');
    const sent = requests[3].messages.filter((each: any) => each.role === 'assistant');
    expect(sent.map((each: any) => each.reasoning_content)).toEqual([0, 1, 2].map(() => expect.stringMatching(/^thought \d+$/)));
    expect(new Set(sent.map((each: any) => each.reasoning_content)).size).toBe(3);
  });

it('sends DeepSeek an empty one for a restored chat', async () => {
  const seen: any[] = [];
  const agent = new Agent({
    instructions: 'x', verbose: false, stream: false, llm: 'deepseek-flash', apiKey: 'k', baseURL: 'https://api.deepseek.com', tools: [weather],
    fetch: (_url: unknown, init: any) => { seen.push(JSON.parse(init.body)); return fetch(`${url}/chat/completions`, init); },
  } as any);
  agent.setHistory([{ role: 'user', content: 'hi' }, { role: 'assistant', content: 'hello' }]);
  expect(await agent.chat('Weather?')).toBe('sunny');
  expect(seen[0].messages.find((each: any) => each.role === 'assistant')).toMatchObject({ content: 'hello', reasoning_content: '' });
});

it('sends it back in a durable run too, when the server gives all calls one id', async () => {
  const before = idOf;
  const dir = mkdtempSync(join(tmpdir(), 'reasoning-'));
  idOf = () => 'call_0';
  try {
    const agent = new Agent({ instructions: 'x', verbose: false, llm: 'deepseek-flash', stream: false, apiKey: 'k', baseURL: url, tools: [weather], durable: true, journalPath: join(dir, 'journal.db') } as any);
    for (const question of ['Weather?', 'And tomorrow?', 'And then?']) expect(await agent.chat(question)).toBe('sunny');
    const asked = requests[5].messages.filter((each: any) => each.tool_calls);
    expect(asked.map((each: any) => each.tool_calls[0].id)).toEqual(['call_0', 'call_0', 'call_0']);
    expect(asked.map((each: any) => each.reasoning_content)).toEqual(asked.map(() => expect.stringMatching(/^thought \d+$/)));
  } finally {
    idOf = before;
    rmSync(dir, { recursive: true, force: true });
  }
});
