import { describe, it, expect, jest } from '@jest/globals';
import { OpenAIProvider } from '../../../src/llm/providers/openai';
import type { StreamChunk } from '../../../src/llm/providers/types';

jest.unmock('openai');

const apiUsage = { prompt_tokens: 25, completion_tokens: 15, total_tokens: 40 };
const usage = { promptTokens: 25, completionTokens: 15, totalTokens: 40 };

async function collectStream(baseUrl: string, finishIncludesUsage = false) {
  const chunks = [
    { choices: [{ delta: { content: 'Hi' }, finish_reason: null }] },
    { choices: [{ delta: {}, finish_reason: 'stop' }], usage: finishIncludesUsage ? apiUsage : null },
    { choices: [], usage: apiUsage },
  ];
  const body = chunks.map(chunk => 'data: ' + JSON.stringify(chunk) + '\n\n').join('') + 'data: [DONE]\n\n';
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

  it('preserves compatibility with custom endpoints and emits their usage once', async () => {
    const { output, request } = await collectStream('https://provider.example/v1', true);
    expect(request).not.toHaveProperty('stream_options');
    expect(output).toEqual([{ text: 'Hi' }, { finishReason: 'stop', usage }]);
  });
});
