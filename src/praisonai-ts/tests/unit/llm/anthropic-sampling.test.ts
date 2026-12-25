import { describe, it, expect, afterEach, jest } from '@jest/globals';
import {
  AnthropicProvider,
  anthropicRejectsSamplingParams,
} from '../../../src/llm/providers/anthropic';

function jsonResponse(text = 'ok'): Response {
  return new Response(
    JSON.stringify({
      id: 'msg_test',
      type: 'message',
      role: 'assistant',
      content: [{ type: 'text', text }],
      stop_reason: 'end_turn',
      usage: { input_tokens: 10, output_tokens: 5 },
    }),
    { status: 200, headers: { 'Content-Type': 'application/json' } },
  );
}

function sseResponse(text = 'ok'): Response {
  const events = [
    { type: 'message_start', message: { usage: { input_tokens: 10, output_tokens: 1 } } },
    { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text } },
    { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 5 } },
    { type: 'message_stop' },
  ];
  const body = events.map((e) => `event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`).join('');
  return new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
}

describe('AnthropicProvider sampling parameter guard', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('identifies Claude 5 models that reject sampling parameters', () => {
    expect(anthropicRejectsSamplingParams('claude-sonnet-5-5')).toBe(true);
    expect(anthropicRejectsSamplingParams('anthropic/claude-sonnet-5-5')).toBe(true);
    expect(anthropicRejectsSamplingParams('claude-opus-5-5')).toBe(true);
    expect(anthropicRejectsSamplingParams('claude-5')).toBe(true);
    expect(anthropicRejectsSamplingParams('claude-5-sonnet')).toBe(true);

    expect(anthropicRejectsSamplingParams('claude-haiku-4-5')).toBe(false);
    expect(anthropicRejectsSamplingParams('claude-haiku-4-5-20251001')).toBe(false);
    expect(anthropicRejectsSamplingParams('claude-sonnet-4-5')).toBe(false);
    expect(anthropicRejectsSamplingParams('claude-3-5-sonnet-20241022')).toBe(false);
  });

  it.each([
    'claude-haiku-5-5', 'claude-fable-5', 'claude-fable-5-2', 'claude-mythos-5-2',
    'claude-opus-5-6', 'claude-opus-4-7', 'anthropic/claude-opus-4-8', 'claude-opus-4-8-20260401',
  ])('knows that %s rejects sampling parameters', (model) => {
    expect(anthropicRejectsSamplingParams(model)).toBe(true);
  });

  it.each([
    'claude-opus-4-6', 'claude-sonnet-4-6', 'claude-opus-4-1-20250805',
    'claude-opus-4-20250514', 'claude-3-haiku-20240307', 'claude-instant-1.2', 'gpt-5-mini',
  ])('knows that %s takes sampling parameters', (model) => {
    expect(anthropicRejectsSamplingParams(model)).toBe(false);
  });

  it('omits temperature, top_p, and top_k for claude-sonnet-5-5 across generateText, streamText, and generateObject', async () => {
    const bodies: any[] = [];
    jest.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => {
      const parsed = JSON.parse(String(init?.body));
      bodies.push(parsed);
      if (parsed.stream) return sseResponse('hi');
      return jsonResponse('{"ok":true}');
    });

    const provider = new AnthropicProvider('claude-sonnet-5-5', { apiKey: 'test-key' });

    await provider.generateText({
      messages: [{ role: 'user', content: 'hi' }],
      temperature: 0.2,
      topP: 0.9,
      ...({ topK: 40 } as Record<string, unknown>),
    });
    expect(bodies[0]).toMatchObject({ model: 'claude-sonnet-5-5' });
    expect(bodies[0]).not.toHaveProperty('temperature');
    expect(bodies[0]).not.toHaveProperty('top_p');
    expect(bodies[0]).not.toHaveProperty('top_k');

    const stream = await provider.streamText({
      messages: [{ role: 'user', content: 'hi' }],
      temperature: 0.3,
      topP: 0.8,
    });
    for await (const _chunk of stream) {
      // drain
    }
    expect(bodies[1]).toMatchObject({ model: 'claude-sonnet-5-5', stream: true });
    expect(bodies[1]).not.toHaveProperty('temperature');
    expect(bodies[1]).not.toHaveProperty('top_p');
    expect(bodies[1]).not.toHaveProperty('top_k');

    const obj = await provider.generateObject<{ ok: boolean }>({
      messages: [{ role: 'user', content: 'json' }],
      schema: { type: 'object', properties: { ok: { type: 'boolean' } } },
      temperature: 0.1,
    });
    expect(obj.object).toEqual({ ok: true });
    expect(bodies[2]).toMatchObject({ model: 'claude-sonnet-5-5' });
    expect(bodies[2]).not.toHaveProperty('temperature');
    expect(bodies[2]).not.toHaveProperty('top_p');
    expect(bodies[2]).not.toHaveProperty('top_k');
  });

  it('sends only the sampling parameters that were given for claude-haiku-4-5 and older models', async () => {
    const bodies: any[] = [];
    jest.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => {
      const parsed = JSON.parse(String(init?.body));
      bodies.push(parsed);
      return jsonResponse('ok');
    });

    const haiku = new AnthropicProvider('claude-haiku-4-5', { apiKey: 'test-key' });
    await haiku.generateText({
      messages: [{ role: 'user', content: 'hi' }],
    });
    expect(bodies[0]).toMatchObject({ model: 'claude-haiku-4-5' });
    expect(bodies[0]).not.toHaveProperty('temperature');

    await haiku.generateText({
      messages: [{ role: 'user', content: 'hi' }],
      temperature: 0.2,
      topP: 0.9,
    });
    // Not both: Claude 4.5 refuses that.
    expect(bodies[1]).toMatchObject({ model: 'claude-haiku-4-5', temperature: 0.2 });
    expect(bodies[1]).not.toHaveProperty('top_p');
  });
});
