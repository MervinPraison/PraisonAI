import { describe, it, expect, jest, afterEach } from '@jest/globals';

const EXPECTED_ALIASES: Record<string, string> = {
  // OpenAI
  'gpt-4o': 'openai/gpt-6.2-sol',
  'gpt-4o-mini': 'openai/gpt-6-luna',
  'gpt-4-turbo': 'openai/gpt-6.2-sol',
  'gpt-4': 'openai/gpt-6.2-sol',
  'gpt-3.5-turbo': 'openai/gpt-6-luna',
  'gpt-5': 'openai/gpt-6.2-sol',
  'gpt-6-luna': 'openai/gpt-6-luna',
  'o1': 'openai/gpt-6.2-sol',
  'o1-mini': 'openai/gpt-6-luna',
  'o1-preview': 'openai/gpt-6.2-sol',
  'o3': 'openai/gpt-6.2-sol',
  'o3-mini': 'openai/gpt-6-luna',

  // Anthropic
  'claude-4': 'anthropic/claude-sonnet-5-5',
  'claude-4-opus': 'anthropic/claude-opus-5-5',
  'claude-4-sonnet': 'anthropic/claude-sonnet-5-5',
  'claude-3.7-sonnet': 'anthropic/claude-sonnet-5-5',
  'claude-3.5-sonnet': 'anthropic/claude-sonnet-5-5',
  'claude-3-sonnet': 'anthropic/claude-sonnet-5-5',
  'claude-3-opus': 'anthropic/claude-opus-5-5',
  'claude-3-haiku': 'anthropic/claude-haiku-5-5',

  // Google
  'gemini-3': 'google/gemini-3.8-flash',
  'gemini-2.5-pro': 'google/gemini-2.5-pro',
  'gemini-2.5-flash': 'google/gemini-2.5-flash',
  'gemini-2.0-flash': 'google/gemini-3.8-flash',
  'gemini-1.5-pro': 'google/gemini-3.8-flash',
  'gemini-1.5-flash': 'google/gemini-3.8-flash',

  // DeepSeek
  'deepseek-r1': 'deepseek/deepseek-flash',
  'deepseek-v3': 'deepseek/deepseek-flash',
  'deepseek-v3.2': 'deepseek/deepseek-flash',

  // Meta Llama
  'llama-3.1': 'groq/openai/gpt-oss-120b',
  'llama-3.1-8b': 'groq/openai/gpt-oss-20b',
  'llama-3.1-70b': 'groq/openai/gpt-oss-120b',
  'llama-3.1-405b': 'together/deepseek-ai/DeepSeek-V4.1-Flash',

  // Embedding models
  'text-embedding-3-small': 'openai/text-embedding-3-small',
  'text-embedding-3-large': 'openai/text-embedding-3-large',
  'text-embedding-004': 'google/gemini-embedding-2',
  'gemini-embedding-001': 'google/gemini-embedding-001',
  'gemini-embedding-2': 'google/gemini-embedding-2',

  // Image models
  'dall-e-3': 'openai/gpt-image-2.5-flare',
  'dall-e-2': 'openai/gpt-image-2.5-flare',
  'imagen-3': 'google/gemini-nano-banana-3',
};

const ACTIVE_ALIASES = [
  'gpt-6-luna',
  'gemini-2.5-pro',
  'gemini-2.5-flash',
  'text-embedding-3-small',
  'text-embedding-3-large',
  'gemini-embedding-001',
  'gemini-embedding-2',
];

const RETIRED_OR_NONEXISTENT_TARGETS = [
  'openai/gpt-4o',
  'openai/gpt-4o-mini',
  'openai/gpt-4-turbo',
  'openai/gpt-4',
  'openai/gpt-3.5-turbo',
  'openai/gpt-5',
  'openai/o1',
  'openai/o1-mini',
  'openai/o1-preview',
  'openai/o3',
  'openai/o3-mini',
  'anthropic/claude-4-sonnet-20250514',
  'anthropic/claude-4-opus-20250514',
  'anthropic/claude-3-7-sonnet-20250219',
  'anthropic/claude-3-5-sonnet-20241022',
  'anthropic/claude-3-sonnet-20240229',
  'anthropic/claude-3-opus-20240229',
  'anthropic/claude-3-haiku-20240307',
  'google/gemini-3.0-pro',
  'google/gemini-2.5-pro-preview-06-05',
  'google/gemini-2.5-flash-preview-05-20',
  'google/gemini-2.0-flash',
  'google/gemini-1.5-pro',
  'google/gemini-1.5-flash',
  'deepseek/deepseek-chat-v3.2',
  'groq/llama-3.1-70b-versatile',
  'groq/llama-3.1-8b-instant',
  'together/meta-llama/Meta-Llama-3.1-405B-Instruct-Turbo',
  'google/text-embedding-004',
  'openai/dall-e-3',
  'openai/dall-e-2',
  'google/imagen-3.0-generate-002',
];

function freshModels(): typeof import('../../../src/ai/models') {
  let mod!: typeof import('../../../src/ai/models');
  jest.isolateModules(() => {
    mod = jest.requireActual('../../../src/ai/models') as typeof import('../../../src/ai/models');
  });
  return mod;
}

describe('MODEL_ALIASES and getModel() short model names', () => {
  afterEach(() => {
    jest.restoreAllMocks();
    jest.dontMock('@ai-sdk/openai');
    jest.dontMock('@ai-sdk/anthropic');
    jest.dontMock('@ai-sdk/google');
  });

  it('keeps every existing short model name and points none at retired or non-existent models', () => {
    const { MODEL_ALIASES, hasModelAlias, listModelAliases } = freshModels();
    const warnSpy = jest.spyOn(console, 'warn').mockImplementation(() => {});

    for (const [alias, expectedTarget] of Object.entries(EXPECTED_ALIASES)) {
      expect(hasModelAlias(alias)).toBe(true);
      expect(MODEL_ALIASES[alias]).toBe(expectedTarget);
    }

    const allAliases = listModelAliases();
    for (const alias of Object.keys(EXPECTED_ALIASES)) {
      expect(allAliases).toContain(alias);
    }

    const targets = Object.values(MODEL_ALIASES);
    for (const retired of RETIRED_OR_NONEXISTENT_TARGETS) {
      expect(targets).not.toContain(retired);
    }

    // Listing and checking aliases should never emit warnings
    expect(warnSpy).not.toHaveBeenCalled();
  });

  it('resolves retired short names to current models in getModel() and warns once per alias', async () => {
    const warnSpy = jest.spyOn(console, 'warn').mockImplementation(() => {});
    const openaiCalls: string[] = [];
    const anthropicCalls: string[] = [];
    const googleCalls: string[] = [];

    const openaiFactory = (id: string) => { openaiCalls.push(id); return { provider: 'openai', modelId: id }; };
    const anthropicFactory = (id: string) => { anthropicCalls.push(id); return { provider: 'anthropic', modelId: id }; };
    const googleFactory = (id: string) => { googleCalls.push(id); return { provider: 'google', modelId: id }; };

    jest.resetModules();
    jest.doMock('@ai-sdk/openai', () => ({ openai: openaiFactory, createOpenAI: () => openaiFactory }));
    jest.doMock('@ai-sdk/anthropic', () => ({ anthropic: anthropicFactory, createAnthropic: () => anthropicFactory }));
    jest.doMock('@ai-sdk/google', () => ({ google: googleFactory, createGoogleGenerativeAI: () => googleFactory }));

    const { getModel, parseModel, resolveModelAlias } = jest.requireActual('../../../src/ai/models') as typeof import('../../../src/ai/models');

    // First call to a retired alias resolves to the current model and warns once
    expect(await getModel('claude-3.5-sonnet')).toEqual({ provider: 'anthropic', modelId: 'claude-sonnet-5-5' });
    expect(warnSpy).toHaveBeenCalledTimes(1);
    const firstWarning = String(warnSpy.mock.calls[0][0]);
    expect(firstWarning).toContain('claude-3.5-sonnet');
    expect(firstWarning).toContain('anthropic/claude-sonnet-5-5');

    // Repeat calls via getModel, parseModel, and resolveModelAlias do NOT warn again
    expect(await getModel('claude-3.5-sonnet')).toEqual({ provider: 'anthropic', modelId: 'claude-sonnet-5-5' });
    expect(parseModel('claude-3.5-sonnet')).toEqual({ provider: 'anthropic', modelId: 'claude-sonnet-5-5', original: 'claude-3.5-sonnet' });
    expect(resolveModelAlias('claude-3.5-sonnet')).toBe('anthropic/claude-sonnet-5-5');
    expect(warnSpy).toHaveBeenCalledTimes(1);

    // Each distinct retired alias warns once, naming both the retired name and the current model ID
    expect(await getModel('claude-3-opus')).toEqual({ provider: 'anthropic', modelId: 'claude-opus-5-5' });
    expect(await getModel('claude-3-haiku')).toEqual({ provider: 'anthropic', modelId: 'claude-haiku-5-5' });
    expect(await getModel('gpt-4o')).toEqual({ provider: 'openai', modelId: 'gpt-6.2-sol' });
    expect(await getModel('gpt-4o-mini')).toEqual({ provider: 'openai', modelId: 'gpt-6-luna' });
    expect(await getModel('gemini-1.5-pro')).toEqual({ provider: 'google', modelId: 'gemini-3.8-flash' });
    expect(await getModel('gemini-2.0-flash')).toEqual({ provider: 'google', modelId: 'gemini-3.8-flash' });

    expect(warnSpy).toHaveBeenCalledTimes(7);
    const messages = warnSpy.mock.calls.map((args) => String(args[0]));
    expect(messages[1]).toContain('claude-3-opus');
    expect(messages[1]).toContain('anthropic/claude-opus-5-5');
    expect(messages[2]).toContain('claude-3-haiku');
    expect(messages[2]).toContain('anthropic/claude-haiku-5-5');
    expect(messages[3]).toContain('gpt-4o');
    expect(messages[3]).toContain('openai/gpt-6.2-sol');
    expect(messages[4]).toContain('gpt-4o-mini');
    expect(messages[4]).toContain('openai/gpt-6-luna');
    expect(messages[5]).toContain('gemini-1.5-pro');
    expect(messages[5]).toContain('google/gemini-3.8-flash');
    expect(messages[6]).toContain('gemini-2.0-flash');
    expect(messages[6]).toContain('google/gemini-3.8-flash');

    // Calling them again never adds more warnings
    await getModel('gpt-4o');
    await getModel('gemini-1.5-pro');
    expect(warnSpy).toHaveBeenCalledTimes(7);

    // Non-retired aliases resolve without warnings
    expect(await getModel('gpt-6-luna')).toEqual({ provider: 'openai', modelId: 'gpt-6-luna' });
    expect(await getModel('gemini-2.5-pro')).toEqual({ provider: 'google', modelId: 'gemini-2.5-pro' });
    expect(await getModel('gemini-2.5-flash')).toEqual({ provider: 'google', modelId: 'gemini-2.5-flash' });
    expect(warnSpy).toHaveBeenCalledTimes(7);

    expect(anthropicCalls).toEqual(['claude-sonnet-5-5', 'claude-sonnet-5-5', 'claude-opus-5-5', 'claude-haiku-5-5']);
    expect(openaiCalls).toEqual(['gpt-6.2-sol', 'gpt-6-luna', 'gpt-6.2-sol', 'gpt-6-luna']);
    expect(googleCalls).toEqual(['gemini-3.8-flash', 'gemini-3.8-flash', 'gemini-3.8-flash', 'gemini-2.5-pro', 'gemini-2.5-flash']);
  });

  it('does not warn for active aliases, explicit provider/model strings, or prototype property names', () => {
    const { parseModel, resolveModelAlias, hasModelAlias } = freshModels();
    const warnSpy = jest.spyOn(console, 'warn').mockImplementation(() => {});

    for (const active of ACTIVE_ALIASES) {
      const target = EXPECTED_ALIASES[active];
      const slash = target.indexOf('/');
      expect(resolveModelAlias(active)).toBe(target);
      expect(parseModel(active)).toEqual({
        provider: target.slice(0, slash),
        modelId: target.slice(slash + 1),
        original: active,
      });
    }

    // Explicit provider-prefixed names are kept verbatim without warning
    expect(parseModel('openai/gpt-4o')).toEqual({ provider: 'openai', modelId: 'gpt-4o', original: 'openai/gpt-4o' });
    expect(parseModel('anthropic/claude-3-5-sonnet-20241022')).toEqual({
      provider: 'anthropic',
      modelId: 'claude-3-5-sonnet-20241022',
      original: 'anthropic/claude-3-5-sonnet-20241022',
    });

    // Prototype properties are not treated as aliases
    expect(hasModelAlias('toString')).toBe(false);
    expect(resolveModelAlias('toString')).toBe('toString');

    expect(warnSpy).not.toHaveBeenCalled();
  });

  it('warns once when resolveModelAlias() is called directly on a retired alias', () => {
    const { resolveModelAlias } = freshModels();
    const warnSpy = jest.spyOn(console, 'warn').mockImplementation(() => {});

    expect(resolveModelAlias('dall-e-3')).toBe('openai/gpt-image-2.5-flare');
    expect(resolveModelAlias('dall-e-3')).toBe('openai/gpt-image-2.5-flare');
    expect(warnSpy).toHaveBeenCalledTimes(1);
    expect(String(warnSpy.mock.calls[0][0])).toContain('dall-e-3');
    expect(String(warnSpy.mock.calls[0][0])).toContain('openai/gpt-image-2.5-flare');
  });
});
