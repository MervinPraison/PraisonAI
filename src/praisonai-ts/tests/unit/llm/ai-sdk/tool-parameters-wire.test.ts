/**
 * Tool schema and arguments on the wire, through the installed AI SDK and a
 * real local HTTP server. AI SDK 4 reads a tool's `parameters`, 5 and later read
 * `inputSchema`; a tool that carries only the first reaches the model with no
 * inputs and then runs with `{}`.
 */
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { Agent } from '../../../../src/agent/simple';
import { fromAISDKResult, toAISDKTools } from '../../../../src/llm/providers/ai-sdk';

const PARAMETERS = {
  type: 'object',
  description: 'Where and when',
  properties: {
    city: { type: 'string', description: 'City name' },
    days: { type: 'integer', minimum: 1 },
    place: { $ref: '#/$defs/place' },
  },
  required: ['city', 'place'],
  additionalProperties: false,
  $defs: { place: { type: 'object', properties: { lat: { type: 'number' } }, required: ['lat'] } },
};
const ARGS = { city: 'São Paulo', days: 3, place: { lat: -23.5 } };

const bodies: any[] = [];
let server: http.Server;
let origin: string;

function anthropicEvents(body: any): object[] {
  const answered = JSON.stringify(body.messages).includes('tool_result');
  const block = answered
    ? { start: { type: 'text', text: '' }, delta: { type: 'text_delta', text: 'Sunny.' } }
    : {
        start: { type: 'tool_use', id: 'toolu_1', name: 'forecast', input: {} },
        delta: { type: 'input_json_delta', partial_json: JSON.stringify(ARGS) },
      };
  return [
    { type: 'message_start', message: { id: 'm', type: 'message', role: 'assistant', model: 'claude', content: [], stop_reason: null, stop_sequence: null, usage: { input_tokens: 1, output_tokens: 1 } } },
    { type: 'content_block_start', index: 0, content_block: block.start },
    { type: 'content_block_delta', index: 0, delta: block.delta },
    { type: 'content_block_stop', index: 0 },
    { type: 'message_delta', delta: { stop_reason: answered ? 'end_turn' : 'tool_use', stop_sequence: null }, usage: { output_tokens: 2 } },
    { type: 'message_stop' },
  ];
}

function anthropicMessage(body: any) {
  const answered = JSON.stringify(body.messages).includes('tool_result');
  return {
    id: 'm', type: 'message', role: 'assistant', model: 'claude', stop_sequence: null,
    content: answered
      ? [{ type: 'text', text: 'Sunny.' }]
      : [{ type: 'tool_use', id: 'toolu_1', name: 'forecast', input: ARGS }],
    stop_reason: answered ? 'end_turn' : 'tool_use',
    usage: { input_tokens: 1, output_tokens: 1 },
  };
}

beforeAll(async () => {
  server = http.createServer(async (req, res) => {
    let raw = '';
    for await (const part of req) raw += part;
    const body = JSON.parse(raw);
    bodies.push(body);
    if (body.stream) {
      res.writeHead(200, { 'content-type': 'text/event-stream' });
      res.end(anthropicEvents(body).map((e: any) => `event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`).join(''));
    } else {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify(anthropicMessage(body)));
    }
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  origin = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

afterAll(() => new Promise<void>((resolve) => {
  server.close(() => resolve());
  server.closeAllConnections();
}));

const savedBackend = process.env.PRAISONAI_BACKEND;
beforeEach(() => {
  bodies.length = 0;
  process.env.PRAISONAI_BACKEND = 'ai-sdk';
});
afterEach(() => {
  if (savedBackend === undefined) delete process.env.PRAISONAI_BACKEND;
  else process.env.PRAISONAI_BACKEND = savedBackend;
});

describe('tool parameters through the AI SDK', () => {
  it.each([true, false])('sends the full schema and runs the tool with the exact arguments (stream: %s)', async (stream) => {
    const received: unknown[] = [];
    const agent = new Agent({
      instructions: 'Weather',
      llm: 'anthropic/claude-sonnet-5-5',
      apiKey: 'test-key',
      baseURL: `${origin}/v1`,
      verbose: false,
      stream,
      tools: [{
        name: 'forecast',
        description: 'Get the forecast',
        parameters: PARAMETERS,
        execute: async (args: unknown) => { received.push(args); return 'sunny'; },
      }],
    });

    await expect(agent.chat('Weather?')).resolves.toBe('Sunny.');
    expect(agent.getBackendSource()).toBe('ai-sdk');
    expect(bodies).toHaveLength(2);
    expect(bodies[0].tools).toHaveLength(1);
    expect(bodies[0].tools[0]).toMatchObject({ name: 'forecast', input_schema: PARAMETERS });
    expect(received).toEqual([ARGS]);
    expect(JSON.stringify(bodies[1].messages)).toContain(JSON.stringify(ARGS));
  });

  it('gives each tool the field every AI SDK major reads', async () => {
    const { forecast } = await toAISDKTools([{ name: 'forecast', parameters: PARAMETERS }]);
    // `parameters` is AI SDK 4, `inputSchema` is 5 and later.
    expect(forecast.parameters.jsonSchema).toEqual(PARAMETERS);
    expect(forecast.inputSchema.jsonSchema).toEqual(PARAMETERS);
  });

  it('reads tool call arguments from `args` (4) and `input` (5+)', () => {
    for (const field of ['args', 'input']) {
      const result = fromAISDKResult({
        toolCalls: [{ toolCallId: 'c1', toolName: 'forecast', [field]: ARGS } as any],
      });
      expect(JSON.parse(result.toolCalls![0].function.arguments)).toEqual(ARGS);
    }
  });
});
