import { describe, it, expect, jest, afterEach } from '@jest/globals';
import { OpenAIService, isUnverifiedStreamError } from '../../../src/llm/openai';
import { OpenAIProvider } from '../../../src/llm/providers/openai';
import type { StreamChunk } from '../../../src/llm/providers/types';
import { Logger } from '../../../src/utils/logger';

jest.unmock('openai');

const UNVERIFIED_BODY = JSON.stringify({
  error: {
    message:
      'Your organization must be verified to stream this model. Please go to: https://platform.openai.com/settings/organization/general and click on Verify Organization.',
    type: 'invalid_request_error',
    param: 'stream',
    code: 'unsupported_value',
  },
});

const UNRELATED_400_BODY = JSON.stringify({
  error: {
    message: 'Invalid parameter: temperature must be <= 2',
    type: 'invalid_request_error',
  },
});

function completionJson(
  content: string | null,
  toolCalls?: Array<{ id: string; type: 'function'; function: { name: string; arguments: string } }>
) {
  return JSON.stringify({
    id: 'chatcmpl_fb_1',
    object: 'chat.completion',
    created: 1700000000,
    model: 'gpt-6-luna',
    choices: [
      {
        index: 0,
        message: {
          role: 'assistant',
          content,
          ...(toolCalls ? { tool_calls: toolCalls } : {}),
        },
        finish_reason: toolCalls ? 'tool_calls' : 'stop',
      },
    ],
    usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
  });
}

afterEach(() => {
  jest.restoreAllMocks();
});

describe('isUnverifiedStreamError', () => {
  it('matches positive unverified-org streaming errors', () => {
    expect(
      isUnverifiedStreamError(
        new Error('400 Your organization must be verified to stream this model.')
      )
    ).toBe(true);
    expect(isUnverifiedStreamError(new Error('MUST BE VERIFIED TO STREAM'))).toBe(true);
    expect(
      isUnverifiedStreamError(new Error('Organization is not verified for stream requests'))
    ).toBe(true);
    expect(
      isUnverifiedStreamError({
        error: { message: 'Your organization must be verified to stream this model.' },
      })
    ).toBe(true);
    const wrapped = Object.assign(new Error('stream failed'), {
      cause: new Error('Your organization must be verified to stream'),
    });
    expect(isUnverifiedStreamError(wrapped)).toBe(true);
  });

  it('rejects unrelated errors', () => {
    expect(isUnverifiedStreamError(new Error('400 Invalid parameter: temperature'))).toBe(false);
    expect(isUnverifiedStreamError(new Error('429 Rate limit exceeded'))).toBe(false);
    expect(isUnverifiedStreamError(new Error('Organization verified successfully'))).toBe(false);
    expect(isUnverifiedStreamError(new Error('Stream verified checksum'))).toBe(false);
    expect(isUnverifiedStreamError(new Error('Organization stream quota exceeded'))).toBe(false);
    expect(isUnverifiedStreamError(null)).toBe(false);
    expect(isUnverifiedStreamError(undefined)).toBe(false);
  });
});

describe('OpenAIService unverified-org streaming fallback', () => {
  it('streamText falls back to non-streaming, emits tokens & tool calls, and warns once', async () => {
    const warnSpy = jest.spyOn(Logger, 'warn').mockResolvedValue();
    const fetch = jest.fn<typeof globalThis.fetch>().mockImplementation(async (_url, init) => {
      const body = JSON.parse(String(init?.body));
      if (body.stream === true) {
        return new Response(UNVERIFIED_BODY, {
          status: 400,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      return new Response(
        completionJson('Hello Luna', [
          { id: 'call_1', type: 'function', function: { name: 'ping', arguments: '{}' } },
        ]),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    });

    const service = new OpenAIService('gpt-6-luna', {
      apiKey: 'sk-test',
      baseURL: 'https://api.openai.com/v1',
      fetch,
    });

    const tokens: string[] = [];
    const calls: any[] = [];
    await service.streamText('hi', '', 0.7, t => tokens.push(t), undefined, undefined, tc => calls.push(tc));
    await service.streamText('again', '', 0.7, t => tokens.push(t));

    expect(tokens).toEqual(['Hello Luna', 'Hello Luna']);
    expect(calls).toHaveLength(1);
    expect(calls[0].function.name).toBe('ping');
    expect(fetch).toHaveBeenCalledTimes(4);
    const retryBody = JSON.parse(String(fetch.mock.calls[1][1]?.body));
    expect(retryBody.stream).toBe(false);
    expect(warnSpy).toHaveBeenCalledTimes(1);
    expect(String(warnSpy.mock.calls[0][0])).toContain(
      'https://platform.openai.com/settings/organization/general'
    );
  });

  it('streamChat and streamChatWithTools fall back to non-streaming preserving params', async () => {
    jest.spyOn(Logger, 'warn').mockResolvedValue();
    const fetch = jest.fn<typeof globalThis.fetch>().mockImplementation(async (_url, init) => {
      const body = JSON.parse(String(init?.body));
      if (body.stream === true) {
        return new Response(UNVERIFIED_BODY, {
          status: 400,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      return new Response(completionJson('{"ok":true}'), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      });
    });

    const service = new OpenAIService('gpt-6-luna', {
      apiKey: 'sk-test',
      baseURL: 'https://api.openai.com/v1',
      fetch,
    });

    const chatTokens: string[] = [];
    const chatText = await service.streamChat([{ role: 'user', content: 'hi' }], 0.7, t => chatTokens.push(t));
    expect(chatText).toBe('{"ok":true}');
    expect(chatTokens).toEqual(['{"ok":true}']);

    const toolTokens: string[] = [];
    const toolResp = await service.streamChatWithTools(
      [{ role: 'user', content: 'hi' }],
      0.7,
      undefined,
      t => toolTokens.push(t),
      undefined,
      { type: 'json_object' }
    );
    expect(toolResp.content).toBe('{"ok":true}');
    expect(toolTokens).toEqual(['{"ok":true}']);
    const retryBody = JSON.parse(String(fetch.mock.calls[3][1]?.body));
    expect(retryBody.stream).toBe(false);
    expect(retryBody.response_format).toEqual({ type: 'json_object' });
  });

  it('does not retry unrelated 400 errors', async () => {
    jest.spyOn(Logger, 'error').mockResolvedValue();
    const fetch = jest.fn<typeof globalThis.fetch>().mockResolvedValue(
      new Response(UNRELATED_400_BODY, {
        status: 400,
        headers: { 'Content-Type': 'application/json' },
      })
    );

    const service = new OpenAIService('gpt-6-luna', {
      apiKey: 'sk-test',
      baseURL: 'https://api.openai.com/v1',
      fetch,
    });

    await expect(service.streamText('hi', '', 0.7, () => {})).rejects.toThrow(/Invalid parameter/);
    expect(fetch).toHaveBeenCalledTimes(1);
  });
});

describe('OpenAIProvider unverified-org streaming fallback', () => {
  it('falls back to generateText and yields a single text + usage + finish chunk', async () => {
    const warnSpy = jest.spyOn(Logger, 'warn').mockResolvedValue();
    const fetch = jest.fn<typeof globalThis.fetch>().mockImplementation(async (_url, init) => {
      const body = JSON.parse(String(init?.body));
      if (body.stream === true) {
        return new Response(UNVERIFIED_BODY, {
          status: 400,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      return new Response(completionJson('Provider fallback answer'), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      });
    });

    const provider = new OpenAIProvider('gpt-6-luna', {
      apiKey: 'sk-test',
      baseUrl: 'https://api.openai.com/v1',
      fetch,
    });

    const tokens: string[] = [];
    const stream = await provider.streamText({
      messages: [{ role: 'user', content: 'hi' }],
      onToken: t => tokens.push(t),
    });
    const chunks: StreamChunk[] = [];
    for await (const chunk of stream) chunks.push(chunk);

    expect(tokens).toEqual(['Provider fallback answer']);
    expect(chunks).toEqual([
      {
        text: 'Provider fallback answer',
        toolCalls: undefined,
        usage: { promptTokens: 10, completionTokens: 5, totalTokens: 15 },
        finishReason: 'stop',
      },
    ]);
    expect(fetch).toHaveBeenCalledTimes(2);
    const retryBody = JSON.parse(String(fetch.mock.calls[1][1]?.body));
    expect(retryBody.stream).toBeUndefined();
    expect(retryBody.stream_options).toBeUndefined();
    expect(warnSpy).toHaveBeenCalledTimes(1);
    expect(String(warnSpy.mock.calls[0][0])).toContain(
      'https://platform.openai.com/settings/organization/general'
    );
  });

  it('rethrows unrelated 400 errors without retrying', async () => {
    const fetch = jest.fn<typeof globalThis.fetch>().mockResolvedValue(
      new Response(UNRELATED_400_BODY, {
        status: 400,
        headers: { 'Content-Type': 'application/json' },
      })
    );

    const provider = new OpenAIProvider('gpt-6-luna', {
      apiKey: 'sk-test',
      baseUrl: 'https://api.openai.com/v1',
      fetch,
    });

    const stream = await provider.streamText({
      messages: [{ role: 'user', content: 'hi' }],
    });

    const collect = async () => {
      for await (const _chunk of stream) {
        // consume
      }
    };

    await expect(collect()).rejects.toThrow(/Invalid parameter/);
    expect(fetch).toHaveBeenCalledTimes(1);
  });
});
