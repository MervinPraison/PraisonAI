import { describe, it, expect, afterEach, jest } from '@jest/globals';
import { AnthropicProvider } from '../../../src/llm/providers/anthropic';
import type { StreamChunk } from '../../../src/llm/providers/types';

function sseResponse(events: ReadonlyArray<{ type: string } & Record<string, unknown>>): Response {
  const body = events.map((e) => `event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`).join('');
  return new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
}

async function streamToolCall(partials: string[]) {
  jest.spyOn(globalThis, 'fetch').mockResolvedValue(
    sseResponse([
      { type: 'message_start', message: { usage: { input_tokens: 10, output_tokens: 1 } } },
      { type: 'content_block_start', index: 0, content_block: { type: 'tool_use', id: 'toolu_1', name: 'get_time', input: {} } },
      ...partials.map((partial_json) => ({ type: 'content_block_delta', index: 0, delta: { type: 'input_json_delta', partial_json } })),
      { type: 'content_block_stop', index: 0 },
      { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 5 } },
      { type: 'message_stop' },
    ]),
  );

  const provider = new AnthropicProvider('claude-test', { apiKey: 'test-key' });
  const stream = await provider.streamText({ messages: [{ role: 'user', content: 'what time is it?' }] });
  const chunks: StreamChunk[] = [];
  for await (const chunk of stream) {
    chunks.push(chunk);
  }
  return chunks[chunks.length - 1].toolCalls?.[0];
}

describe('AnthropicProvider streamText tool arguments', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it.each([
    ['no input_json_delta', []],
    ['an empty input_json_delta', ['']],
  ])('reports an empty object for a tool without parameters (%s)', async (_label, partials) => {
    const call = await streamToolCall(partials);
    expect(call?.function.arguments).toBe('{}');
  });

  it('keeps the accumulated arguments of a tool with parameters', async () => {
    const call = await streamToolCall(['', '{"zone":', '"UTC"}']);
    expect(call?.function.arguments).toBe('{"zone":"UTC"}');
  });
});
