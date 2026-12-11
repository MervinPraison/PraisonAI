/**
 * Compatibility tests for:
 * - AISDKBackend (Anthropic 5.x no-sampling, OpenAI gpt-6-luna / reasoning models)
 * - GoogleProvider (Gemini thought-part filtering + GEMINI_API_KEY fallback)
 * - ImageAgent (default imageModel = gpt-image-2.5-flare)
 * - AI SDK provider-map (o4* -> openai)
 */

const aiCalls: Record<string, any[]> = {
  generateText: [],
  streamText: [],
  generateObject: [],
};

const mockImagesGenerate = jest.fn(
  async (_params: Record<string, unknown>): Promise<{ data?: Array<{ url?: string; b64_json?: string }> }> => ({
    data: [],
  })
);

jest.mock('openai', () => ({
  __esModule: true,
  default: jest.fn().mockImplementation(() => ({
    images: {
      generate: mockImagesGenerate,
    },
  })),
}));

jest.mock('ai', () => ({
  generateText: jest.fn(async (opts: any) => {
    aiCalls.generateText.push(opts);
    return { text: 'ok', toolCalls: [], usage: { promptTokens: 1, completionTokens: 1 }, finishReason: 'stop' };
  }),
  streamText: jest.fn((opts: any) => {
    aiCalls.streamText.push(opts);
    return {
      textStream: (async function* () {
        yield 'ok';
      })(),
      toolCalls: Promise.resolve([]),
      usage: { promptTokens: 1, completionTokens: 1 },
      finishReason: 'stop',
    };
  }),
  generateObject: jest.fn(async (opts: any) => {
    aiCalls.generateObject.push(opts);
    return { object: { ok: true }, usage: { promptTokens: 1, completionTokens: 1 } };
  }),
  tool: jest.fn((def: any) => def),
  jsonSchema: jest.fn((schema: any) => schema),
}));

import { describe, it, expect, jest, beforeEach, afterEach } from '@jest/globals';
import { AISDKBackend } from '../../../src/llm/providers/ai-sdk/backend';
import { parseModelString } from '../../../src/llm/providers/ai-sdk/provider-map';
import { GoogleProvider } from '../../../src/llm/providers/google';
import { ImageAgent } from '../../../src/agent/image';

const messages = [{ role: 'user' as const, content: 'hi' }];

function makeBackend(modelString: string) {
  const b = new AISDKBackend(modelString);
  (b as any).model = { id: modelString };
  return b;
}

async function drain(stream: AsyncIterable<unknown>) {
  for await (const _ of stream) {
    // drain
  }
}

describe('AISDKBackend model compatibility', () => {
  beforeEach(() => {
    aiCalls.generateText.length = 0;
    aiCalls.streamText.length = 0;
    aiCalls.generateObject.length = 0;
  });

  it('omits temperature, topP, and topK for Anthropic 5.x models across all methods', async () => {
    for (const model of ['anthropic/claude-sonnet-5-5', 'anthropic/claude-opus-5-5', 'anthropic/claude-5']) {
      const b = makeBackend(model);

      await b.generateText({ messages, temperature: 0.4, topP: 0.9 } as any);
      const genOpts = aiCalls.generateText.at(-1);
      expect(genOpts).not.toHaveProperty('temperature');
      expect(genOpts).not.toHaveProperty('topP');
      expect(genOpts).not.toHaveProperty('topK');

      await drain(await b.streamText({ messages, temperature: 0.4, topP: 0.9 } as any));
      const streamOpts = aiCalls.streamText.at(-1);
      expect(streamOpts).not.toHaveProperty('temperature');
      expect(streamOpts).not.toHaveProperty('topP');
      expect(streamOpts).not.toHaveProperty('topK');

      await b.generateObject({ messages, schema: { type: 'object' }, temperature: 0.4 } as any);
      const objOpts = aiCalls.generateObject.at(-1);
      expect(objOpts).not.toHaveProperty('temperature');
      expect(objOpts).not.toHaveProperty('topP');
      expect(objOpts).not.toHaveProperty('topK');
    }

    // Claude 4.5 retains sampling params
    const haiku = makeBackend('anthropic/claude-haiku-4-5');
    await haiku.generateText({ messages, temperature: 0.4, topP: 0.9 });
    expect(aiCalls.generateText.at(-1)).toMatchObject({ temperature: 0.4, topP: 0.9 });
  });

  it('handles gpt-6-luna default reasoning vs tools/custom sampling across all methods', async () => {
    const luna = makeBackend('openai/gpt-6-luna');

    // No tools & default/no sampling: strip sampling + penalties, pass forceReasoning
    await luna.generateText({
      messages,
      temperature: 0.7,
      frequencyPenalty: 0.3,
      presencePenalty: 0.2,
    });
    const plain = aiCalls.generateText.at(-1);
    expect(plain).not.toHaveProperty('temperature');
    expect(plain).not.toHaveProperty('topP');
    expect(plain).not.toHaveProperty('frequencyPenalty');
    expect(plain).not.toHaveProperty('presencePenalty');
    expect(plain.providerOptions).toEqual({ openai: { forceReasoning: true } });

    // With tools: set reasoningEffort: 'none' + forceReasoning: true, drop penalties
    await luna.generateText({
      messages,
      temperature: 0.7,
      frequencyPenalty: 0.3,
      presencePenalty: 0.2,
      tools: [{ name: 'ping', parameters: { type: 'object', properties: {} } }],
    });
    const withTools = aiCalls.generateText.at(-1);
    expect(withTools).not.toHaveProperty('temperature');
    expect(withTools).not.toHaveProperty('frequencyPenalty');
    expect(withTools).not.toHaveProperty('presencePenalty');
    expect(withTools.providerOptions).toEqual({
      openai: { reasoningEffort: 'none', forceReasoning: true },
    });

    // Explicit non-default temperature and topP: preserve them, set reasoningEffort: 'none' + forceReasoning: true
    await luna.generateText({
      messages,
      temperature: 0.2,
      topP: 0.9,
      frequencyPenalty: 0.3,
      presencePenalty: 0.2,
    });
    const withSampling = aiCalls.generateText.at(-1);
    expect(withSampling).toMatchObject({ temperature: 0.2, topP: 0.9 });
    expect(withSampling).not.toHaveProperty('frequencyPenalty');
    expect(withSampling).not.toHaveProperty('presencePenalty');
    expect(withSampling.providerOptions).toEqual({
      openai: { reasoningEffort: 'none', forceReasoning: true },
    });

    // streamText with tools
    await drain(
      await luna.streamText({
        messages,
        tools: [{ name: 'ping', parameters: { type: 'object', properties: {} } }],
      })
    );
    expect(aiCalls.streamText.at(-1).providerOptions).toEqual({
      openai: { reasoningEffort: 'none', forceReasoning: true },
    });

    // streamText without tools
    await drain(await luna.streamText({ messages, temperature: 0.7 }));
    expect(aiCalls.streamText.at(-1)).not.toHaveProperty('temperature');
    expect(aiCalls.streamText.at(-1).providerOptions).toEqual({
      openai: { forceReasoning: true },
    });

    // generateObject without custom temp vs with custom temp
    await luna.generateObject({ messages, schema: { type: 'object' } });
    expect(aiCalls.generateObject.at(-1)).not.toHaveProperty('temperature');
    expect(aiCalls.generateObject.at(-1).providerOptions).toEqual({
      openai: { forceReasoning: true },
    });

    await luna.generateObject({ messages, schema: { type: 'object' }, temperature: 0.2 });
    expect(aiCalls.generateObject.at(-1)).toMatchObject({
      temperature: 0.2,
      providerOptions: { openai: { reasoningEffort: 'none', forceReasoning: true } },
    });
  });

  it('strips sampling/penalties on non-Luna OpenAI reasoning models and sets forceReasoning for gpt-6*', async () => {
    const sol = makeBackend('openai/gpt-6.2-sol');
    await sol.generateText({
      messages,
      temperature: 0.2,
      topP: 0.9,
      frequencyPenalty: 0.4,
      presencePenalty: 0.5,
    });
    const solOpts = aiCalls.generateText.at(-1);
    expect(solOpts).not.toHaveProperty('temperature');
    expect(solOpts).not.toHaveProperty('topP');
    expect(solOpts).not.toHaveProperty('frequencyPenalty');
    expect(solOpts).not.toHaveProperty('presencePenalty');
    expect(solOpts.providerOptions).toEqual({ openai: { forceReasoning: true } });

    for (const model of ['openai/o3-mini', 'openai/o4-mini', 'openai/gpt-5-mini']) {
      const b = makeBackend(model);
      await b.generateText({
        messages,
        temperature: 0.2,
        topP: 0.9,
        frequencyPenalty: 0.4,
        presencePenalty: 0.5,
      });
      const opts = aiCalls.generateText.at(-1);
      expect(opts).not.toHaveProperty('temperature');
      expect(opts).not.toHaveProperty('topP');
      expect(opts).not.toHaveProperty('frequencyPenalty');
      expect(opts).not.toHaveProperty('presencePenalty');
      expect(opts.providerOptions).toBeUndefined();
    }

    // Non-reasoning model preserves everything
    const gpt4o = makeBackend('openai/gpt-4o-mini');
    await gpt4o.generateText({
      messages,
      temperature: 0.3,
      topP: 0.85,
      frequencyPenalty: 0.1,
      presencePenalty: 0.2,
    });
    expect(aiCalls.generateText.at(-1)).toMatchObject({
      temperature: 0.3,
      topP: 0.85,
      frequencyPenalty: 0.1,
      presencePenalty: 0.2,
    });
    expect(aiCalls.generateText.at(-1).providerOptions).toBeUndefined();
  });
});

describe('GoogleProvider Gemini thought filtering and API key fallback', () => {
  const originalFetch = globalThis.fetch;
  const origGoogleKey = process.env.GOOGLE_API_KEY;
  const origGeminiKey = process.env.GEMINI_API_KEY;

  beforeEach(() => {
    delete process.env.GOOGLE_API_KEY;
    delete process.env.GEMINI_API_KEY;
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    if (origGoogleKey !== undefined) process.env.GOOGLE_API_KEY = origGoogleKey;
    else delete process.env.GOOGLE_API_KEY;
    if (origGeminiKey !== undefined) process.env.GEMINI_API_KEY = origGeminiKey;
    else delete process.env.GEMINI_API_KEY;
  });

  it('falls back to GEMINI_API_KEY when GOOGLE_API_KEY is unset', () => {
    process.env.GEMINI_API_KEY = 'gemini-only-key';
    const provider = new GoogleProvider('gemini-3.8-flash');
    expect((provider as any).apiKey).toBe('gemini-only-key');

    process.env.GOOGLE_API_KEY = 'google-key';
    const preferred = new GoogleProvider('gemini-3.8-flash');
    expect((preferred as any).apiKey).toBe('google-key');
  });

  it('filters thought parts out of generateText', async () => {
    globalThis.fetch = jest.fn<typeof globalThis.fetch>(async () =>
      new Response(
        JSON.stringify({
          candidates: [
            {
              content: {
                parts: [
                  { text: 'internal reasoning...', thought: true },
                  { text: 'Final answer' },
                ],
              },
              finishReason: 'STOP',
            },
          ],
          usageMetadata: { promptTokenCount: 5, candidatesTokenCount: 3, thoughtsTokenCount: 10, totalTokenCount: 18 },
        }),
        { status: 200, headers: { 'content-type': 'application/json' } }
      )
    );

    const provider = new GoogleProvider('gemini-3.8-flash', { apiKey: 'test-key' });
    const res = await provider.generateText({ messages });
    expect(res.text).toBe('Final answer');
  });

  it('filters thought parts out of streamText deltas and onToken', async () => {
    const sse =
      `data: ${JSON.stringify({ candidates: [{ content: { parts: [{ text: 'hidden thought', thought: true }] } }] })}\n\n` +
      `data: ${JSON.stringify({ candidates: [{ content: { parts: [{ text: 'Hello ' }] } }] })}\n\n` +
      `data: ${JSON.stringify({ candidates: [{ content: { parts: [{ text: 'more thought', thought: true }, { text: 'world' }] }, finishReason: 'STOP' }] })}\n\n`;

    globalThis.fetch = jest.fn<typeof globalThis.fetch>(async () =>
      new Response(sse, { status: 200, headers: { 'content-type': 'text/event-stream' } })
    );

    const provider = new GoogleProvider('gemini-3.8-flash', { apiKey: 'test-key' });
    const tokens: string[] = [];
    const chunks: string[] = [];
    const stream = await provider.streamText({
      messages,
      onToken: (t) => tokens.push(t),
    });
    for await (const chunk of stream) {
      if (chunk.text) chunks.push(chunk.text);
    }
    expect(tokens).toEqual(['Hello ', 'world']);
    expect(chunks).toEqual(['Hello ', 'world']);
  });

  it('filters thought parts out of generateObject before JSON parsing', async () => {
    globalThis.fetch = jest.fn<typeof globalThis.fetch>(async () =>
      new Response(
        JSON.stringify({
          candidates: [
            {
              content: {
                parts: [
                  { text: 'Thinking: maybe {broken json} first', thought: true },
                  { text: '{"answer":42}' },
                ],
              },
              finishReason: 'STOP',
            },
          ],
          usageMetadata: { promptTokenCount: 5, candidatesTokenCount: 4, totalTokenCount: 9 },
        }),
        { status: 200, headers: { 'content-type': 'application/json' } }
      )
    );

    const provider = new GoogleProvider('gemini-3.8-flash', { apiKey: 'test-key' });
    const res = await provider.generateObject<{ answer: number }>({
      messages,
      schema: { type: 'object', properties: { answer: { type: 'number' } } },
    });
    expect(res.object).toEqual({ answer: 42 });
  });
});

describe('ImageAgent default model & AI SDK provider-map o4 inference', () => {
  beforeEach(() => {
    mockImagesGenerate.mockReset();
  });

  it('defaults ImageAgent imageModel to gpt-image-2.5-flare', () => {
    const agent = new ImageAgent();
    expect((agent as any).imageModel).toBe('gpt-image-2.5-flare');

    const custom = new ImageAgent({ imageModel: 'gpt-image-1' });
    expect((custom as any).imageModel).toBe('gpt-image-1');
  });

  it('omits style, response_format, and default standard quality for gpt-image-* and preserves b64_json', async () => {
    mockImagesGenerate.mockResolvedValueOnce({
      data: [{ b64_json: 'iVBORw0KGgo=' }],
    });

    const agent = new ImageAgent();
    const images = await agent.generate({ prompt: 'a glowing lighthouse' });

    expect(mockImagesGenerate).toHaveBeenCalledTimes(1);
    const req = mockImagesGenerate.mock.calls[0][0] as Record<string, unknown>;
    expect(req).toEqual({
      model: 'gpt-image-2.5-flare',
      prompt: 'a glowing lighthouse',
      n: 1,
      size: '1024x1024',
    });
    expect(req).not.toHaveProperty('style');
    expect(req).not.toHaveProperty('response_format');
    expect(req).not.toHaveProperty('quality');
    expect(images).toEqual(['data:image/png;base64,iVBORw0KGgo=']);
  });

  it('maps legacy quality and strips unsupported params for prefixed and versioned gpt-image-* models', async () => {
    mockImagesGenerate.mockResolvedValue({
      data: [{ b64_json: 'AAAA' }],
    });

    // Legacy standard + style + response_format on prefixed gpt-image model
    const flare26 = new ImageAgent({ imageModel: 'openai/gpt-image-2.6-flare' });
    await flare26.generate({
      prompt: 'prefixed',
      quality: 'standard',
      style: 'vivid',
      response_format: 'url',
    });
    const req1 = mockImagesGenerate.mock.calls[0][0] as Record<string, unknown>;
    expect(req1).not.toHaveProperty('style');
    expect(req1).not.toHaveProperty('response_format');
    expect(req1).not.toHaveProperty('quality');

    // Legacy hd maps to high
    const gptImg2 = new ImageAgent({ imageModel: 'gpt-image-2' });
    await gptImg2.generate({ prompt: 'hd test', quality: 'hd', style: 'natural' });
    const req2 = mockImagesGenerate.mock.calls[1][0] as Record<string, unknown>;
    expect(req2.quality).toBe('high');
    expect(req2).not.toHaveProperty('style');
    expect(req2).not.toHaveProperty('response_format');

    // Native gpt-image quality values pass through
    await gptImg2.generate({ prompt: 'medium test', quality: 'medium' });
    const req3 = mockImagesGenerate.mock.calls[2][0] as Record<string, unknown>;
    expect(req3.quality).toBe('medium');
    expect(req3).not.toHaveProperty('style');
    expect(req3).not.toHaveProperty('response_format');
  });

  it('preserves style, quality, response_format, and url responses for explicit dall-e-3 calls', async () => {
    mockImagesGenerate
      .mockResolvedValueOnce({
        data: [{ url: 'https://example.com/dalle3-default.png' }],
      })
      .mockResolvedValueOnce({
        data: [{ url: 'https://example.com/dalle3-hd.png' }],
      })
      .mockResolvedValueOnce({
        data: [{ b64_json: 'ZGFsbGUtYg==' }],
      });

    const dalle3 = new ImageAgent({ imageModel: 'dall-e-3' });

    const resDefault = await dalle3.generate({ prompt: 'a mountain lake' });
    expect(mockImagesGenerate.mock.calls[0][0]).toEqual({
      model: 'dall-e-3',
      prompt: 'a mountain lake',
      n: 1,
      size: '1024x1024',
      quality: 'standard',
      style: 'vivid',
    });
    expect(resDefault).toEqual(['https://example.com/dalle3-default.png']);

    const resCustom = await dalle3.generate({
      prompt: 'a desert sunrise',
      quality: 'hd',
      style: 'natural',
      response_format: 'url',
    });
    expect(mockImagesGenerate.mock.calls[1][0]).toEqual({
      model: 'dall-e-3',
      prompt: 'a desert sunrise',
      n: 1,
      size: '1024x1024',
      quality: 'hd',
      style: 'natural',
      response_format: 'url',
    });
    expect(resCustom).toEqual(['https://example.com/dalle3-hd.png']);

    const resB64 = await dalle3.generate({
      prompt: 'a forest trail',
      response_format: 'b64_json',
    });
    expect((mockImagesGenerate.mock.calls[2][0] as Record<string, unknown>).response_format).toBe('b64_json');
    expect(resB64).toEqual(['data:image/png;base64,ZGFsbGUtYg==']);
  });

  it('infers openai provider for o4 models in parseModelString', () => {
    expect(parseModelString('o4-mini')).toEqual({ providerId: 'openai', modelId: 'o4-mini' });
    expect(parseModelString('o4')).toEqual({ providerId: 'openai', modelId: 'o4' });
  });
});
