/**
 * OpenAI streaming usage: with stream_options.include_usage the API sends
 * usage in a final chunk with empty `choices`, after the finish_reason chunk.
 */

import { describe, it, expect } from '@jest/globals';
import { OpenAIProvider } from '../../../src/llm/providers/openai';

function makeProvider(chunks: any[]) {
  const provider = new OpenAIProvider('gpt-4o-mini', { apiKey: 'test-key' });
  const seen: { body?: any } = {};
  (provider as any).client = {
    chat: {
      completions: {
        create: async (body: any) => {
          seen.body = body;
          return {
            async *[Symbol.asyncIterator]() {
              for (const c of chunks) yield c;
            },
          };
        },
      },
    },
  };
  return { provider, seen };
}

describe('OpenAIProvider.streamText usage', () => {
  it('requests usage and reports it from the trailing empty-choices chunk', async () => {
    const { provider, seen } = makeProvider([
      { choices: [{ delta: { content: 'Hi' }, finish_reason: null }] },
      { choices: [{ delta: {}, finish_reason: 'stop' }] },
      { choices: [], usage: { prompt_tokens: 25, completion_tokens: 15, total_tokens: 40 } },
    ]);

    const out: any[] = [];
    const stream = await provider.streamText({ messages: [{ role: 'user', content: 'hi' }] });
    for await (const c of stream) out.push(c);

    expect(seen.body.stream_options).toEqual({ include_usage: true });
    const usage = out.map(c => c.usage).filter(Boolean);
    expect(usage).toEqual([{ promptTokens: 25, completionTokens: 15, totalTokens: 40 }]);
  });
});
