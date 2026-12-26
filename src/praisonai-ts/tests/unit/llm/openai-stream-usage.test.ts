import { describe, it, expect, jest } from '@jest/globals';
import { OpenAIProvider } from '../../../src/llm/providers/openai';
import type { StreamChunk } from '../../../src/llm/providers/types';

jest.unmock('openai');

const apiUsage = { prompt_tokens: 25, completion_tokens: 15, total_tokens: 40 };
const usage = { promptTokens: 25, completionTokens: 15, totalTokens: 40 };

async function collectStream(baseUrl: string, usageLocation: 'trailing' | 'repeated' | 'content' | 'alone' = 'trailing') {
  const chunks: object[] = [
    { choices: [{ delta: { content: 'Hi' }, finish_reason: null }], usage: usageLocation === 'content' ? apiUsage : null },
    { choices: [{ delta: {}, finish_reason: 'stop' }], usage: usageLocation === 'repeated' ? apiUsage : null },
  ];
  if (usageLocation === 'alone') chunks.unshift({ id: 'before the answer' });
  if (usageLocation !== 'content') chunks.push(usageLocation === 'alone' ? { usage: apiUsage } : { choices: [], usage: apiUsage });
  const body = chunks.map(chunk => `data: ${JSON.stringify(chunk)}\n\n`).join('') + 'data: [DONE]\n\n';
  const fetch = jest.fn<typeof globalThis.fetch>().mockImplementation(async (_url, options) => {
    const request = JSON.parse(String(options?.body));
    if (baseUrl !== 'https://api.openai.com/v1' && request.stream_options) {
      return new Response('{"error":{"message":"Unsupported stream_options"}}', { status: 400 });
    }
    return new Response(body, { headers: { 'Content-Type': 'text/event-stream' } });
  });
  const provider = new OpenAIProvider('gpt-4o-mini', { apiKey: 'test-key', baseUrl, fetch });
  const stream = await provider.streamText({ messages: [{ role: 'user', content: 'hi' }] });
  const output: StreamChunk[] = [];
  for await (const chunk of stream) output.push(chunk);
  return { output, request: JSON.parse(String(fetch.mock.calls[0][1]?.body)) };
}

describe('OpenAIProvider.streamText usage', () => {
  it('requests usage on OpenAI and reads the trailing empty-choices chunk', async () => {
    const { output, request } = await collectStream('https://api.openai.com/v1');
    expect(request.stream_options).toEqual({ include_usage: true });
    expect(output).toEqual([{ text: 'Hi' }, { finishReason: 'stop' }, { usage }]);
  });

  it('falls back for a custom endpoint that rejects it, and emits its usage once', async () => {
    const { output, request } = await collectStream('https://provider.example/v1', 'repeated');
    expect(request.stream_options).toEqual({ include_usage: true });
    expect(output).toEqual([{ text: 'Hi' }, { finishReason: 'stop', usage }]);
    // The refusal is remembered for this address.
    expect((await collectStream('https://provider.example/v1')).request).not.toHaveProperty('stream_options');
  });

  it('uses a compatible endpoint’s latest content usage if there is no terminal usage', async () => {
    const { output } = await collectStream('https://provider.example/v1', 'content');
    expect(output).toEqual([{ text: 'Hi' }, { finishReason: 'stop' }, { usage }]);
  });

  it('reads an answer whose other chunks have no choices at all', async () => {
    const { output } = await collectStream('https://api.openai.com/v1', 'alone');
    expect(output).toEqual([{ text: 'Hi' }, { finishReason: 'stop' }, { usage }]);
  });
});
