process.env.PRAISONAI_PARITY_SILENT = '1';

jest.unmock('openai');

import { describe, it, expect, jest } from '@jest/globals';
import {
  OpenAIService,
  openaiSamplingParams,
  openaiTokenLimitParam,
} from '../../../src/llm/openai';
import { OpenAIProvider } from '../../../src/llm/providers/openai';
import { BaseLLM } from '../../../src/llm/index';
import { Agent } from '../../../src/agent/simple';

function makeJsonFetch(content = 'ok') {
  const bodies: any[] = [];
  const fakeFetch = jest.fn<typeof globalThis.fetch>(async (_url, init) => {
    bodies.push(JSON.parse(String(init?.body)));
    return new Response(
      JSON.stringify({
        id: 'chatcmpl-test',
        object: 'chat.completion',
        created: 0,
        model: 'gpt-6-luna',
        choices: [
          {
            index: 0,
            message: { role: 'assistant', content },
            finish_reason: 'stop',
          },
        ],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      }),
      { status: 200, headers: { 'content-type': 'application/json' } },
    );
  });
  return { bodies, fakeFetch };
}

function makeStreamFetch() {
  const bodies: any[] = [];
  const sse =
    `data: ${JSON.stringify({ choices: [{ delta: { content: 'hi' }, finish_reason: null }] })}\n\n` +
    `data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: 'stop' }] })}\n\n` +
    'data: [DONE]\n\n';
  const fakeFetch = jest.fn<typeof globalThis.fetch>(async (_url, init) => {
    bodies.push(JSON.parse(String(init?.body)));
    return new Response(sse, {
      status: 200,
      headers: { 'content-type': 'text/event-stream' },
    });
  });
  return { bodies, fakeFetch };
}

describe('openaiSamplingParams & openaiTokenLimitParam', () => {
  it('handles Luna, reasoning, and non-reasoning models with and without provider prefix', () => {
    expect(openaiSamplingParams('gpt-6-luna', undefined)).toEqual({});
    expect(openaiSamplingParams('openai/gpt-6-luna', undefined)).toEqual({});
    expect(openaiSamplingParams('gpt-6-luna', undefined, true)).toEqual({ reasoning_effort: 'none' });
    expect(openaiSamplingParams('openai/gpt-6-luna', 0.2)).toEqual({
      reasoning_effort: 'none',
      temperature: 0.2,
    });
    expect(openaiSamplingParams('gpt-6-luna', undefined, false, true)).toEqual({
      reasoning_effort: 'none',
    });
    expect(openaiSamplingParams('o3-mini', 0.7)).toEqual({});
    expect(openaiSamplingParams('o3-mini', 0.2)).toEqual({});
    expect(openaiSamplingParams('gpt-5', 0.2)).toEqual({});
    expect(openaiSamplingParams('gpt-6', 0.2)).toEqual({});
    expect(openaiSamplingParams('gpt-6-luna', 0.7)).toEqual({ reasoning_effort: 'none', temperature: 0.7 });
    expect(openaiSamplingParams('gpt-4o-mini', undefined)).toEqual({});
    expect(openaiSamplingParams('gpt-4o-mini', 0.2)).toEqual({ temperature: 0.2 });

    expect(openaiTokenLimitParam('gpt-6-luna', undefined)).toEqual({});
    expect(openaiTokenLimitParam('gpt-6-luna', 256)).toEqual({ max_completion_tokens: 256 });
    expect(openaiTokenLimitParam('openai/gpt-6-luna', 256)).toEqual({ max_completion_tokens: 256 });
    expect(openaiTokenLimitParam('gpt-5-nano', 128)).toEqual({ max_completion_tokens: 128 });
    expect(openaiTokenLimitParam('o4-mini', 128)).toEqual({ max_completion_tokens: 128 });
    expect(openaiTokenLimitParam('gpt-4o-mini', 128)).toEqual({ max_tokens: 128 });
  });
});

describe('OpenAIProvider Luna & reasoning compatibility', () => {
  it('generateText omits default temperature and maps maxTokens to max_completion_tokens on gpt-6-luna', async () => {
    const { bodies, fakeFetch } = makeJsonFetch();
    const provider = new OpenAIProvider('gpt-6-luna', { apiKey: 'test-key', fetch: fakeFetch });

    await provider.generateText({
      messages: [{ role: 'user', content: 'hi' }],
      maxTokens: 128,
    });

    expect(bodies[0]).toMatchObject({ model: 'gpt-6-luna', max_completion_tokens: 128 });
    expect(bodies[0]).not.toHaveProperty('max_tokens');
    expect(bodies[0]).not.toHaveProperty('temperature');
    expect(bodies[0]).not.toHaveProperty('reasoning_effort');
  });

  it('generateText sets reasoning_effort=none for Luna with tools or custom sampling', async () => {
    const { bodies, fakeFetch } = makeJsonFetch();
    const provider = new OpenAIProvider('openai/gpt-6-luna', { apiKey: 'test-key', fetch: fakeFetch });

    await provider.generateText({
      messages: [{ role: 'user', content: 'use tool' }],
      tools: [{ name: 'ping', parameters: { type: 'object', properties: {} } }],
      maxTokens: 64,
    });
    expect(bodies[0]).toMatchObject({
      reasoning_effort: 'none',
      max_completion_tokens: 64,
    });
    expect(bodies[0]).not.toHaveProperty('temperature');

    await provider.generateText({
      messages: [{ role: 'user', content: 'sampled' }],
      topP: 0.9,
      frequencyPenalty: 0.2,
      presencePenalty: 0.1,
    });
    expect(bodies[1]).toMatchObject({ reasoning_effort: 'none', top_p: 0.9 });
    // As when streaming, and as in Python: Luna takes no penalties, not even when it does not reason.
    expect(bodies[1]).not.toHaveProperty('frequency_penalty');
    expect(bodies[1]).not.toHaveProperty('presence_penalty');
  });

  it('generateText omits top_p and penalties when reasoning is active on non-Luna reasoning models', async () => {
    const { bodies, fakeFetch } = makeJsonFetch();
    const provider = new OpenAIProvider('o3-mini', { apiKey: 'test-key', fetch: fakeFetch });

    await provider.generateText({
      messages: [{ role: 'user', content: 'reason' }],
      maxTokens: 200,
      temperature: 0.2,
      topP: 0.9,
      frequencyPenalty: 0.5,
      presencePenalty: 0.5,
    });

    expect(bodies[0]).toMatchObject({ model: 'o3-mini', max_completion_tokens: 200 });
    expect(bodies[0]).not.toHaveProperty('max_tokens');
    expect(bodies[0]).not.toHaveProperty('temperature');
    expect(bodies[0]).not.toHaveProperty('top_p');
    expect(bodies[0]).not.toHaveProperty('frequency_penalty');
    expect(bodies[0]).not.toHaveProperty('presence_penalty');
  });

  it('generateText preserves temperature and max_tokens on gpt-4o-mini', async () => {
    const { bodies, fakeFetch } = makeJsonFetch();
    const provider = new OpenAIProvider('gpt-4o-mini', { apiKey: 'test-key', fetch: fakeFetch });

    await provider.generateText({
      messages: [{ role: 'user', content: 'hi' }],
      temperature: 0.7,
      maxTokens: 99,
      topP: 0.8,
    });

    expect(bodies[0]).toMatchObject({
      model: 'gpt-4o-mini',
      temperature: 0.7,
      max_tokens: 99,
      top_p: 0.8,
    });
    expect(bodies[0]).not.toHaveProperty('max_completion_tokens');
    expect(bodies[0]).not.toHaveProperty('reasoning_effort');
  });

  it('streamText uses Luna sampling and max_completion_tokens', async () => {
    const { bodies, fakeFetch } = makeStreamFetch();
    const provider = new OpenAIProvider('gpt-6-luna', { apiKey: 'test-key', fetch: fakeFetch });

    const stream = await provider.streamText({
      messages: [{ role: 'user', content: 'hi' }],
      maxTokens: 100,
      tools: [{ name: 'lookup', parameters: { type: 'object', properties: {} } }],
    });
    for await (const _chunk of stream) {
      // drain
    }

    expect(bodies[0]).toMatchObject({
      model: 'gpt-6-luna',
      reasoning_effort: 'none',
      max_completion_tokens: 100,
      stream: true,
    });
    expect(bodies[0]).not.toHaveProperty('max_tokens');
    expect(bodies[0]).not.toHaveProperty('temperature');
  });

  it('generateObject uses Luna sampling and max_completion_tokens', async () => {
    const { bodies, fakeFetch } = makeJsonFetch('{"ok":true}');
    const provider = new OpenAIProvider('gpt-6-luna', { apiKey: 'test-key', fetch: fakeFetch });

    const res = await provider.generateObject<{ ok: boolean }>({
      messages: [{ role: 'user', content: 'json' }],
      schema: { type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'] },
      maxTokens: 120,
      temperature: 0.2,
    });

    expect(res.object).toEqual({ ok: true });
    expect(bodies[0]).toMatchObject({
      model: 'gpt-6-luna',
      reasoning_effort: 'none',
      temperature: 0.2,
      max_completion_tokens: 120,
    });
    expect(bodies[0]).not.toHaveProperty('max_tokens');
  });
});

describe('OpenAIService prefixed model compatibility', () => {
  it('omits default temperature and injects reasoning_effort=none for openai/gpt-6-luna with tools', async () => {
    const { bodies, fakeFetch } = makeJsonFetch();
    const svc = new OpenAIService('openai/gpt-6-luna', { apiKey: 'test-key', fetch: fakeFetch });

    await svc.generateText('hi');
    expect(bodies[0]).not.toHaveProperty('temperature');
    expect(bodies[0]).not.toHaveProperty('reasoning_effort');

    await svc.generateChat(
      [{ role: 'user', content: 'hi' }],
      undefined,
      [{ type: 'function', function: { name: 'do_thing' } }],
    );
    expect(bodies[1]).toMatchObject({ reasoning_effort: 'none' });
    expect(bodies[1]).not.toHaveProperty('temperature');
  });
});

describe('Agent.requestExtras Luna & reasoning compatibility', () => {
  it('maps maxTokens to max_completion_tokens and reasoningEffort=off to none on gpt-6-luna', async () => {
    const { bodies, fakeFetch } = makeJsonFetch();
    const agent = new Agent({
      instructions: 'x',
      verbose: false,
      stream: false,
      fetch: fakeFetch,
      reasoningEffort: 'off',
      llm: { model: 'gpt-6-luna', maxTokens: 300 },
    });

    await expect(agent.chat('hi')).resolves.toBe('ok');
    expect(bodies[0]).toMatchObject({
      model: 'gpt-6-luna',
      reasoning_effort: 'none',
      max_completion_tokens: 300,
    });
    expect(bodies[0]).not.toHaveProperty('max_tokens');
  });

  it('preserves explicit reasoningEffort overrides on gpt-6-luna', async () => {
    const { bodies, fakeFetch } = makeJsonFetch();
    const agent = new Agent({
      instructions: 'x',
      verbose: false,
      stream: false,
      fetch: fakeFetch,
      reasoningEffort: 'high',
      llm: { model: 'openai/gpt-6-luna', maxTokens: 150 },
    });

    await expect(agent.chat('hi')).resolves.toBe('ok');
    expect(bodies[0]).toMatchObject({
      reasoning_effort: 'high',
      max_completion_tokens: 150,
    });
    expect(bodies[0]).not.toHaveProperty('max_tokens');
  });
});

describe('BaseLLM.buildRequestParams Luna & reasoning compatibility', () => {
  it('uses max_completion_tokens and sets reasoning_effort=none when tools or sampling are set on Luna', () => {
    const plain = new BaseLLM({ model: 'gpt-6-luna', maxTokens: 256 }).buildRequestParams([
      { role: 'user', content: 'hi' },
    ]);
    expect(plain).toMatchObject({ model: 'gpt-6-luna', max_completion_tokens: 256 });
    expect(plain).not.toHaveProperty('max_tokens');
    expect(plain).not.toHaveProperty('reasoning_effort');

    const withTools = new BaseLLM({ model: 'openai/gpt-6-luna', maxTokens: 256 }).buildRequestParams(
      [{ role: 'user', content: 'hi' }],
      [{ type: 'function', function: { name: 'fn' } }],
    );
    expect(withTools).toMatchObject({
      max_completion_tokens: 256,
      reasoning_effort: 'none',
    });

    const withSampling = new BaseLLM({ model: 'gpt-6-luna', topP: 0.9 }).buildRequestParams([
      { role: 'user', content: 'hi' },
    ]);
    expect(withSampling).toMatchObject({ top_p: 0.9, reasoning_effort: 'none' });

    const withDefaultTemp = new BaseLLM({ model: 'gpt-6-luna', temperature: 0.7 }).buildRequestParams([
      { role: 'user', content: 'hi' },
    ]);
    expect(withDefaultTemp).toMatchObject({ temperature: 0.7, reasoning_effort: 'none' });
  });

  it('scopes reasoning_effort and max_completion_tokens per failover attempt', async () => {
    const sentBodies: any[] = [];
    const profiles = [
      { name: 'primary', model: 'gpt-6-luna', apiKey: 'key-1' },
      { name: 'fallback', model: 'gpt-4o-mini', apiKey: 'key-2' },
    ];
    let idx = 0;
    const failoverManager = {
      getNextProfile: () => profiles[idx++ % profiles.length],
      markFailure: jest.fn(),
      markSuccess: jest.fn(),
    };

    const llm = new BaseLLM({
      model: 'gpt-6-luna',
      maxTokens: 256,
      failoverManager,
    });

    const createPrimary = jest.fn(async (body: any) => {
      sentBodies.push(body);
      const err: any = new Error('rate limit exceeded');
      err.status = 429;
      throw err;
    });
    const createFallback = jest.fn(async (body: any) => {
      sentBodies.push(body);
      return {
        id: 'chatcmpl-fallback',
        model: 'gpt-4o-mini',
        choices: [{ message: { role: 'assistant', content: 'recovered' }, finish_reason: 'stop' }],
      };
    });

    jest.spyOn(llm as any, 'getClientFor').mockImplementation(async (profile: any) => ({
      chat: {
        completions: {
          create: profile?.model === 'gpt-4o-mini' ? createFallback : createPrimary,
        },
      },
    }));

    const result = await llm.generate('Use a tool', {
      tools: [
        {
          name: 'ping',
          description: 'ping tool',
          parameters: { type: 'object', properties: {} },
          execute: async () => 'pong',
        },
      ],
    });

    expect(result.text).toBe('recovered');
    expect(sentBodies).toHaveLength(2);
    expect(sentBodies[0]).toMatchObject({
      model: 'gpt-6-luna',
      max_completion_tokens: 256,
      reasoning_effort: 'none',
    });
    expect(sentBodies[0]).not.toHaveProperty('max_tokens');

    expect(sentBodies[1]).toMatchObject({
      model: 'gpt-4o-mini',
      max_tokens: 256,
    });
    expect(sentBodies[1]).not.toHaveProperty('reasoning_effort');
    expect(sentBodies[1]).not.toHaveProperty('max_completion_tokens');
  });

  it('strips temperature, top_p, and penalties on non-Luna reasoning models and strips unsupported penalties on Luna', () => {
    for (const model of ['o3-mini', 'gpt-6.2-sol', 'gpt-5-mini', 'o1', 'o4-mini']) {
      const body = new BaseLLM({
        model,
        maxTokens: 200,
        temperature: 0.2,
        topP: 0.9,
        presencePenalty: 0.3,
        frequencyPenalty: 0.4,
        logitBias: { 42: -1 },
      }).buildRequestParams([{ role: 'user', content: 'reason' }]);

      expect(body).toMatchObject({ model, max_completion_tokens: 200 });
      expect(body).not.toHaveProperty('max_tokens');
      expect(body).not.toHaveProperty('temperature');
      expect(body).not.toHaveProperty('top_p');
      expect(body).not.toHaveProperty('presence_penalty');
      expect(body).not.toHaveProperty('frequency_penalty');
      expect(body).not.toHaveProperty('logit_bias');
      expect(body).not.toHaveProperty('reasoning_effort');
    }

    const lunaPenalties = new BaseLLM({
      model: 'gpt-6-luna',
      maxTokens: 200,
      presencePenalty: 0.3,
      frequencyPenalty: 0.4,
      logitBias: { 42: -1 },
    }).buildRequestParams([{ role: 'user', content: 'hi' }]);

    expect(lunaPenalties).toMatchObject({ model: 'gpt-6-luna', max_completion_tokens: 200 });
    expect(lunaPenalties).not.toHaveProperty('presence_penalty');
    expect(lunaPenalties).not.toHaveProperty('frequency_penalty');
    expect(lunaPenalties).not.toHaveProperty('logit_bias');
    expect(lunaPenalties).not.toHaveProperty('reasoning_effort');

    const lunaSamplingAndPenalties = new BaseLLM({
      model: 'gpt-6-luna',
      temperature: 0.2,
      topP: 0.9,
      presencePenalty: 0.3,
      frequencyPenalty: 0.4,
      logitBias: { 42: -1 },
    }).buildRequestParams([{ role: 'user', content: 'hi' }]);

    expect(lunaSamplingAndPenalties).toMatchObject({
      model: 'gpt-6-luna',
      reasoning_effort: 'none',
      temperature: 0.2,
      top_p: 0.9,
    });
    expect(lunaSamplingAndPenalties).not.toHaveProperty('presence_penalty');
    expect(lunaSamplingAndPenalties).not.toHaveProperty('frequency_penalty');
    expect(lunaSamplingAndPenalties).not.toHaveProperty('logit_bias');
  });

  it('strips temperature and top_p on o3-mini/gpt-6.2-sol and preserves them on failover to gpt-4o-mini', async () => {
    for (const primaryModel of ['o3-mini', 'gpt-6.2-sol']) {
      const sentBodies: any[] = [];
      const profiles = [
        { name: 'primary', model: primaryModel, apiKey: 'key-1' },
        { name: 'fallback', model: 'gpt-4o-mini', apiKey: 'key-2' },
      ];
      let idx = 0;
      const failoverManager = {
        getNextProfile: () => profiles[idx++ % profiles.length],
        markFailure: jest.fn(),
        markSuccess: jest.fn(),
      };

      const llm = new BaseLLM({
        model: primaryModel,
        maxTokens: 200,
        temperature: 0.2,
        topP: 0.9,
        presencePenalty: 0.3,
        frequencyPenalty: 0.4,
        logitBias: { 7: 1 },
        failoverManager,
      });

      const createPrimary = jest.fn(async (body: any) => {
        sentBodies.push(body);
        const err: any = new Error('rate limit exceeded');
        err.status = 429;
        throw err;
      });
      const createFallback = jest.fn(async (body: any) => {
        sentBodies.push(body);
        return {
          id: 'chatcmpl-fallback',
          model: 'gpt-4o-mini',
          choices: [{ message: { role: 'assistant', content: 'recovered' }, finish_reason: 'stop' }],
        };
      });

      jest.spyOn(llm as any, 'getClientFor').mockImplementation(async (profile: any) => ({
        chat: {
          completions: {
            create: profile?.model === 'gpt-4o-mini' ? createFallback : createPrimary,
          },
        },
      }));

      const result = await llm.generate('hello');
      expect(result.text).toBe('recovered');
      expect(sentBodies).toHaveLength(2);

      expect(sentBodies[0]).toMatchObject({
        model: primaryModel,
        max_completion_tokens: 200,
      });
      expect(sentBodies[0]).not.toHaveProperty('max_tokens');
      expect(sentBodies[0]).not.toHaveProperty('temperature');
      expect(sentBodies[0]).not.toHaveProperty('top_p');
      expect(sentBodies[0]).not.toHaveProperty('presence_penalty');
      expect(sentBodies[0]).not.toHaveProperty('frequency_penalty');
      expect(sentBodies[0]).not.toHaveProperty('logit_bias');

      expect(sentBodies[1]).toMatchObject({
        model: 'gpt-4o-mini',
        max_tokens: 200,
        temperature: 0.2,
        top_p: 0.9,
        presence_penalty: 0.3,
        frequency_penalty: 0.4,
        logit_bias: { 7: 1 },
      });
      expect(sentBodies[1]).not.toHaveProperty('max_completion_tokens');
      expect(sentBodies[1]).not.toHaveProperty('reasoning_effort');
    }
  });
});
