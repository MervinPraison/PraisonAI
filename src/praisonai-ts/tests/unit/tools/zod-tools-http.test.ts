/**
 * Zod tools seen from the other side: what an Agent really sends to the model
 * over HTTP, on every turn, and that the schema is converted once per tool.
 */
jest.unmock('openai');

import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { z as z3 } from 'zod';
import { Agent } from '../../../src/agent/simple';
import { OpenAIProvider } from '../../../src/llm/providers/openai';
import { BaseTool, createTool, tool } from '../../../src/tools';

const flavours: Array<[string, any]> = [['zod 3', z3]];
try {
  flavours.push(['zod 4', require('zod/v4')]);
} catch {
  // zod before 3.25 has no zod 4 inside
}

let server: http.Server;
let baseURL: string;
let requests: any[];
let replies: any[];

beforeEach(async () => {
  requests = [];
  replies = [];
  server = http.createServer((req, res) => {
    let body = '';
    req.on('data', chunk => { body += chunk; });
    req.on('end', () => {
      requests.push(JSON.parse(body));
      const message = replies.shift() ?? { role: 'assistant', content: 'done' };
      res.setHeader('content-type', 'application/json');
      res.end(JSON.stringify({
        id: 'x', object: 'chat.completion', created: 0, model: 'test',
        choices: [{ index: 0, message, finish_reason: message.tool_calls ? 'tool_calls' : 'stop' }],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      }));
    });
  });
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  baseURL = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`;
});

afterEach(async () => {
  server.closeAllConnections();
  await new Promise(resolve => server.close(resolve));
});

const callOf = (name: string, args: unknown) => ({
  role: 'assistant',
  content: null,
  tool_calls: [{ id: 'call_1', type: 'function', function: { name, arguments: JSON.stringify(args) } }],
});

describe.each(flavours)('an Agent with a %s tool', (_name, z) => {
  const args = { place: { city: 'Paris' }, unit: 'C' };
  const expected = {
    type: 'object',
    properties: {
      place: { type: 'object', properties: { city: { type: 'string', description: 'City name' } }, required: ['city'] },
      unit: { type: 'string', enum: ['C', 'F'], default: 'C' },
      note: { type: 'string' },
    },
    required: ['place'],
  };
  let reads: number;
  const schema = () => {
    reads = 0;
    return z.object({
      place: z.lazy(() => {
        reads += 1; // runs whenever something converts the schema
        return z.object({ city: z.string().describe('City name') });
      }),
      unit: z.enum(['C', 'F']).default('C'),
      note: z.string().optional(),
    });
  };

  const kinds: Array<[string, (run: (input: any) => any) => any]> = [
    ['tool()', run => tool({ name: 'weather', description: 'w', parameters: schema(), execute: run })],
    ['createTool()', run => createTool({ name: 'weather', description: 'w', parameters: schema(), run })],
    ['a BaseTool class', run => {
      class Weather extends BaseTool {
        name = 'weather';
        description = 'w';
        parameters = schema();
        run(input: any) { return run(input); }
      }
      return new Weather();
    }],
  ];

  it.each(kinds)('sends the full schema on every turn and converts it once: %s', async (_kind, make) => {
    const run = jest.fn(() => 'sunny');
    const agent = new Agent({
      instructions: 'test', llm: 'gpt-4o-mini', apiKey: 'test', baseURL, stream: false, verbose: false,
      tools: [make(run)],
    } as any);
    const readsAtStart = reads;
    replies = [callOf('weather', args), callOf('weather', args)];

    expect(await agent.chat('one')).toBe('done');
    await agent.chat('two');

    expect(requests).toHaveLength(4);
    for (const request of requests) {
      expect(request.tools).toHaveLength(1);
      expect(request.tools[0].function.parameters).toEqual(expected);
    }
    expect(run.mock.calls.map((call: any[]) => call[0])).toEqual([args, args]);
    expect(readsAtStart).toBeGreaterThan(0);
    // zod 3 reads z.lazy() again to check the arguments of each call.
    expect(reads - readsAtStart).toBeLessThanOrEqual(run.mock.calls.length);
  });

  it('generateObject() sends a zod schema as JSON Schema', async () => {
    replies = [{ role: 'assistant', content: '{"place":{"city":"Paris"}}' }];
    const provider = new OpenAIProvider('gpt-4o-mini', { apiKey: 'test', baseUrl: baseURL });
    const { object } = await provider.generateObject({ messages: [{ role: 'user', content: 'x' }], schema: schema() });

    expect(object).toEqual({ place: { city: 'Paris' } });
    expect(requests[0].response_format.json_schema).toEqual({ name: 'response', schema: expected, strict: false });
  });
});

it('sends the inputSchema of a tool object, as MCP clients give it', async () => {
  const inputSchema = { type: 'object', properties: { a: { type: 'number' } }, required: ['a'] };
  const agent = new Agent({
    instructions: 'test', llm: 'gpt-4o-mini', apiKey: 'test', baseURL, stream: false, verbose: false,
    tools: [{ name: 'double', description: 'd', inputSchema, execute: async ({ a }: any) => a * 2 }],
  } as any);
  replies = [callOf('double', { a: 2 })];

  await agent.chat('go');
  expect(requests[0].tools[0].function.parameters).toEqual(inputSchema);
  expect(requests[1].messages.at(-1)).toMatchObject({ role: 'tool', content: '4' });
});
