import { describe, it, expect, afterEach, jest } from '@jest/globals';
import { AnthropicProvider } from '../../../src/llm/providers/anthropic';
import type { StreamChunk } from '../../../src/llm/providers/types';

function sseResponse(events: ReadonlyArray<{ type: string } & Record<string, unknown>>): Response {
  const body = events.map((e) => `event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`).join('');
  return new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
}

describe('AnthropicProvider streamText usage', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('reports usage once with input tokens from message_start and cumulative output tokens', async () => {
    jest.spyOn(globalThis, 'fetch').mockResolvedValue(
      sseResponse([
        { type: 'message_start', message: { usage: { input_tokens: 25, output_tokens: 1 } } },
        { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
        { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'Hi' } },
        { type: 'content_block_stop', index: 0 },
        { type: 'message_delta', delta: {}, usage: { output_tokens: 3 } },
        { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 15 } },
        { type: 'message_stop' },
      ]),
    );

    const provider = new AnthropicProvider('claude-test', { apiKey: 'test-key' });
    const stream = await provider.streamText({ messages: [{ role: 'user', content: 'hi' }] });
    const chunks: StreamChunk[] = [];
    for await (const chunk of stream) {
      chunks.push(chunk);
    }
    expect(chunks).toEqual([
      { text: 'Hi' },
      { finishReason: 'stop', usage: { promptTokens: 25, completionTokens: 15, totalTokens: 40 } },
    ]);
  });
});
