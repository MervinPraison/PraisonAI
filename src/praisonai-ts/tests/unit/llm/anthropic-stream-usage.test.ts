import { describe, it, expect, afterEach } from '@jest/globals';
import { AnthropicProvider } from '../../../src/llm/providers/anthropic';

function sseResponse(events: any[]): Response {
  const body = events.map((e) => `event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`).join('');
  return new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
}

describe('AnthropicProvider streamText usage', () => {
  const realFetch = global.fetch;
  afterEach(() => {
    global.fetch = realFetch;
  });

  it('reports input tokens from message_start and totals them with output tokens', async () => {
    global.fetch = (async () =>
      sseResponse([
        { type: 'message_start', message: { usage: { input_tokens: 25, output_tokens: 1 } } },
        { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
        { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'Hi' } },
        { type: 'content_block_stop', index: 0 },
        { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 15 } },
        { type: 'message_stop' },
      ])) as any;

    const provider = new AnthropicProvider('claude-test', { apiKey: 'test-key' });
    const stream = await provider.streamText({ messages: [{ role: 'user', content: 'hi' }] });
    let usage: any;
    for await (const chunk of stream) {
      if (chunk.usage) usage = chunk.usage;
    }
    expect(usage).toEqual({ promptTokens: 25, completionTokens: 15, totalTokens: 40 });
  });
});
