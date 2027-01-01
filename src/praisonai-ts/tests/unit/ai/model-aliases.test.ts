import {
  createModel,
  getModel,
  hasModelAlias,
  listModelAliases,
  MODEL_ALIASES,
  parseModel,
  resolveModelAlias,
} from '../../../src/ai/models';
import { Logger } from '../../../src/utils/logger';

/** Model names that no provider answers to in December 2026, or that never existed. */
const GONE = [
  'claude-4-sonnet-20250514', 'claude-4-opus-20250514', 'claude-3-7-sonnet-20250219', 'claude-3-5-sonnet-20241022',
  'claude-3-sonnet-20240229', 'claude-3-opus-20240229', 'claude-3-haiku-20240307',
  'gemini-3.0-pro', 'gemini-2.5-pro-preview-06-05', 'gemini-2.5-flash-preview-05-20', 'imagen-3.0-generate-002',
  'deepseek-reasoner', 'deepseek-chat', 'deepseek-chat-v3.2',
  'llama-3.1-70b-versatile', 'llama-3.1-8b-instant', 'meta-llama/Meta-Llama-3.1-405B-Instruct-Turbo',
];

const EXPECTED_REPLACED_ALIASES: Record<string, string> = {
  'claude-4': 'anthropic/claude-sonnet-5-6',
  'claude-4-opus': 'anthropic/claude-opus-5-6',
  'claude-4-sonnet': 'anthropic/claude-sonnet-5-6',
  'claude-3.7-sonnet': 'anthropic/claude-sonnet-5-6',
  'claude-3.5-sonnet': 'anthropic/claude-sonnet-5-6',
  'claude-3-sonnet': 'anthropic/claude-sonnet-5-6',
  'claude-3-opus': 'anthropic/claude-opus-5-6',
  'claude-3-haiku': 'anthropic/claude-haiku-5-5',
  'gemini-3': 'google/gemini-3.1-pro-preview',
  'deepseek-r1': 'deepseek/deepseek-flash',
  'deepseek-v3': 'deepseek/deepseek-flash',
  'deepseek-v3.2': 'deepseek/deepseek-flash',
  'llama-3.1': 'groq/openai/gpt-oss-120b',
  'llama-3.1-8b': 'groq/openai/gpt-oss-20b',
  'llama-3.1-70b': 'groq/openai/gpt-oss-120b',
  'llama-3.1-405b': 'groq/openai/gpt-oss-120b',
  'imagen-3': 'google/gemini-nano-banana-3',
};

const PROVIDER_OWN_ALIASES: Record<string, string> = {
  'gpt-4o': 'openai/gpt-4o',
  'gpt-4o-mini': 'openai/gpt-4o-mini',
  'gpt-4-turbo': 'openai/gpt-4-turbo',
  'gpt-4': 'openai/gpt-4',
  'gpt-3.5-turbo': 'openai/gpt-3.5-turbo',
  'gpt-5': 'openai/gpt-5',
  'gpt-6-luna': 'openai/gpt-6-luna',
  'o1': 'openai/o1',
  'o1-mini': 'openai/o1-mini',
  'o1-preview': 'openai/o1-preview',
  'o3': 'openai/o3',
  'o3-mini': 'openai/o3-mini',
  'gemini-2.5-pro': 'google/gemini-2.5-pro',
  'gemini-2.5-flash': 'google/gemini-2.5-flash',
  'gemini-2.0-flash': 'google/gemini-2.0-flash',
  'gemini-1.5-pro': 'google/gemini-1.5-pro',
  'gemini-1.5-flash': 'google/gemini-1.5-flash',
  'text-embedding-3-small': 'openai/text-embedding-3-small',
  'text-embedding-3-large': 'openai/text-embedding-3-large',
  'text-embedding-004': 'google/text-embedding-004',
  'gemini-embedding-001': 'google/gemini-embedding-001',
  'gemini-embedding-2': 'google/gemini-embedding-2',
  'dall-e-3': 'openai/dall-e-3',
  'dall-e-2': 'openai/dall-e-2',
};

let warnings: jest.SpyInstance;
beforeEach(() => { warnings = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(); });
afterEach(() => { jest.restoreAllMocks(); });

it('no short name leads to a model that is gone', () => {
  const wrong = listModelAliases().filter((alias) => GONE.includes(parseModel(alias).modelId));
  expect(wrong).toEqual([]);
});

it('keeps every short name that was offered before', () => {
  expect(listModelAliases()).toEqual(expect.arrayContaining([
    ...Object.keys(PROVIDER_OWN_ALIASES),
    ...Object.keys(EXPECTED_REPLACED_ALIASES),
  ]));
});

it('maps every replaced short name to its exact current target', () => {
  for (const [alias, target] of Object.entries(EXPECTED_REPLACED_ALIASES)) {
    expect(hasModelAlias(alias)).toBe(true);
    expect(MODEL_ALIASES[alias]).toBe(target);
    expect(resolveModelAlias(alias)).toBe(target);
  }
  expect(warnings).not.toHaveBeenCalled();
});

it.each([
  ['claude-4', 'anthropic', 'claude-sonnet-5-6'],
  ['claude-3-haiku', 'anthropic', 'claude-haiku-5-5'],
  ['gemini-3', 'google', 'gemini-3.1-pro-preview'],
  ['gemini-2.5-flash', 'google', 'gemini-2.5-flash'],
  ['deepseek-v3', 'deepseek', 'deepseek-flash'],
  ['llama-3.1', 'groq', 'openai/gpt-oss-120b'],
  ['llama-3.1-8b', 'groq', 'openai/gpt-oss-20b'],
  ['llama-3.1-405b', 'groq', 'openai/gpt-oss-120b'],
])('%s is %s/%s', (alias, provider, modelId) => {
  expect(parseModel(alias)).toEqual({ provider, modelId, original: alias });
  expect(warnings).not.toHaveBeenCalled();
});

it("passes a provider's own name on as it was written", () => {
  for (const [name, target] of Object.entries(PROVIDER_OWN_ALIASES)) {
    expect(MODEL_ALIASES[name]).toBe(target);
    expect(MODEL_ALIASES[name].split('/')[1]).toBe(name);
  }
  expect(parseModel('anthropic/claude-3-haiku-20240307').modelId).toBe('claude-3-haiku-20240307');
  expect(hasModelAlias('toString')).toBe(false);
  expect(resolveModelAlias('toString')).toBe('toString');
  expect(warnings).not.toHaveBeenCalled();
});

it('says once which model takes the place of a short name', async () => {
  expect((await getModel('claude-3.5-sonnet')).modelId).toBe('claude-sonnet-5-6');
  expect((await createModel('claude-3.5-sonnet', { apiKey: 'k' })).modelId).toBe('claude-sonnet-5-6');
  expect(warnings).toHaveBeenCalledTimes(1);
  expect(warnings.mock.calls[0][0]).toContain('claude-3.5-sonnet');
  expect(warnings.mock.calls[0][0]).toContain('anthropic/claude-sonnet-5-6');
});

it('does not warn about a model that is written in full, or when a name is only looked up', async () => {
  await getModel('anthropic/claude-sonnet-5-6');
  await getModel('gemini-2.5-flash');
  await getModel('gpt-4');
  await getModel('text-embedding-004');
  parseModel('claude-3-opus');
  resolveModelAlias('claude-3-opus');
  expect(warnings).not.toHaveBeenCalled();
});
