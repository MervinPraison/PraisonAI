import { describe, it, expect, afterEach, jest } from '@jest/globals';
import { AnthropicProvider } from '../../../src/llm/providers/anthropic';
import type { StreamChunk } from '../../../src/llm/providers/types';

const cases: Array<[string, string]> = [
  ['refusal', 'content_filter'],
  ['model_context_window_exceeded', 'length'],
  ['max_tokens', 'length'],
  ['tool_use', 'tool_calls'],
  ['end_turn', 'stop'],
  ['stop_sequence', 'stop'],
];

describe('AnthropicProvider stop_reason mapping', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it.each(cases)('generateText maps %s to %s', async (stopReason, expected) => {
    jest.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify({ content: [], stop_reason: stopReason }), { status: 200 }),
    );

    const provider = new AnthropicProvider('claude-test', { apiKey: 'test-key' });
    const result = await provider.generateText({ messages: [{ role: 'user', content: 'hi' }] });

    expect(result.finishReason).toBe(expected);
  });

  it.each(cases)('streamText maps %s to %s', async (stopReason, expected) => {
    const events = [
      { type: 'message_delta', delta: { stop_reason: stopReason }, usage: { output_tokens: 1 } },
      { type: 'message_stop' },
    ];
    jest.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(''), { status: 200 }),
    );

    const provider = new AnthropicProvider('claude-test', { apiKey: 'test-key' });
    const chunks: StreamChunk[] = [];
    for await (const chunk of await provider.streamText({ messages: [{ role: 'user', content: 'hi' }] })) {
      chunks.push(chunk);
    }

    expect(chunks.map((c) => c.finishReason)).toEqual([expected]);
  });
});
