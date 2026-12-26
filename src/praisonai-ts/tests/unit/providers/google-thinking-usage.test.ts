/**
 * Gemini thinking models report thought tokens separately in
 * usageMetadata.thoughtsTokenCount; they are billed as output tokens, so they
 * must be counted in completionTokens.
 */
import { describe, it, expect, jest, afterEach } from '@jest/globals';
import { GoogleProvider } from '../../../src/llm/providers/google';

const usageMetadata = {
  promptTokenCount: 10,
  candidatesTokenCount: 5,
  thoughtsTokenCount: 20,
  totalTokenCount: 35,
};
const expected = { promptTokens: 10, completionTokens: 25, totalTokens: 35, reasoningTokens: 20 };

describe('GoogleProvider thinking token usage', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  const provider = () => new GoogleProvider('gemini-2.5-flash', { apiKey: 'test-key' });
  const messages = [{ role: 'user' as const, content: 'Hi' }];

  it('counts thoughtsTokenCount in generateText usage', async () => {
    const body = { candidates: [{ content: { parts: [{ text: 'Hello' }] }, finishReason: 'STOP' }], usageMetadata };
    jest.spyOn(global, 'fetch').mockResolvedValue(new Response(JSON.stringify(body)));

    const result = await provider().generateText({ messages });

    expect(result.usage).toEqual(expected);
  });

  it('counts thoughtsTokenCount in streamText usage', async () => {
    const body = { candidates: [{ content: { parts: [{ text: 'Hello' }] }, finishReason: 'STOP' }], usageMetadata };
    jest.spyOn(global, 'fetch').mockResolvedValue(new Response(`data: ${JSON.stringify(body)}\n\n`));

    let usage;
    for await (const chunk of await provider().streamText({ messages })) {
      if (chunk.usage) usage = chunk.usage;
    }

    expect(usage).toEqual(expected);
  });

  it('counts usage when the final metadata is in a separate streaming event', async () => {
    const stop = { candidates: [{ content: { parts: [{ text: 'Hello' }] }, finishReason: 'STOP' }] };
    const body = `data: ${JSON.stringify(stop)}\n\ndata: ${JSON.stringify({ usageMetadata })}\n\n`;
    jest.spyOn(global, 'fetch').mockResolvedValue(new Response(body));

    const reports = [];
    for await (const chunk of await provider().streamText({ messages })) {
      if (chunk.usage) reports.push(chunk.usage);
    }

    expect(reports).toEqual([expected]);
  });

  it('counts thoughtsTokenCount in generateObject usage', async () => {
    const body = { candidates: [{ content: { parts: [{ text: '{"a":1}' }] }, finishReason: 'STOP' }], usageMetadata };
    jest.spyOn(global, 'fetch').mockResolvedValue(new Response(JSON.stringify(body)));

    const result = await provider().generateObject({ messages, schema: { type: 'object' } });

    expect(result.usage).toEqual(expected);
  });
});
