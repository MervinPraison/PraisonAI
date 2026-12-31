/** Which provider a model name belongs to. A file of its own: an Agent reads names long before it loads a provider. */
import { getEnv, isOpenAIHost } from './openaiClientOptions';

/** The start of the model names that belong to one provider. */
const FAMILIES: readonly [RegExp, string][] = [
  [/^(gpt-|o[134]|text-|davinci|curie|babbage|ada)/, 'openai'],
  [/^claude/, 'anthropic'],
  [/^(gemini|palm-|bison)/, 'google'],
  [/^(mistral-|mixtral-|codestral)/, 'mistral'],
  [/^command-/, 'cohere'],
  [/^deepseek/, 'deepseek'],
  [/^llama-|groq/, 'groq'],
  [/^grok-/, 'xai'],
];

/** Whether `providerId` is one of these vendors, whose servers may speak another protocol than OpenAI's. */
export const isVendor = (providerId: string): boolean => {
  const id = providerId.toLowerCase();
  return ['oai', 'claude', 'gemini', 'amazon-bedrock', 'bedrock', 'aws'].includes(id)
    || FAMILIES.some(([, family]) => family === id);
};

/** The provider that a name without one, such as `mistral-large-latest`, means. */
export function inferProviderFromModel(model: string): string | undefined {
  const name = model.toLowerCase();
  return FAMILIES.find(([family]) => family.test(name))?.[1];
}

/**
 * Parse model string into provider and model ID
 * Supports formats:
 * - "provider/model" (e.g., "openai/gpt-6-luna")
 * - "model" (e.g., "claude-sonnet-5-5" or "mistral-large-latest"): the provider
 *   of that family, or OpenAI for a name of no known family
 *
 * Servers that speak OpenAI's format offer the models of every open family. So
 * with an address of your own, in `baseURL` or `OPENAI_BASE_URL`, a name such as
 * `mistral-small` stays there; only Claude and Gemini names go to their vendor.
 */
export function parseModelString(model: string, baseURL = getEnv('OPENAI_BASE_URL')?.trim()): { providerId: string; modelId: string } {
  if (model.includes('/')) {
    const [providerId, ...rest] = model.split('/');
    return { providerId: providerId.toLowerCase(), modelId: rest.join('/') };
  }
  const providerId = inferProviderFromModel(model) ?? 'openai';
  const ownServer = baseURL && !isOpenAIHost(baseURL) && !['anthropic', 'google'].includes(providerId);
  return { providerId: ownServer ? 'openai' : providerId, modelId: model };
}

/**
 * Whether `model` is one of DeepSeek's thinking models. A `temperature` has no
 * effect on them, and the AI SDK prints a warning about it on each request.
 */
export function ignoresTemperature(model: string): boolean {
  const { providerId, modelId } = parseModelString(model);
  return providerId === 'deepseek' && !/^deepseek-(?:chat|v[1-3])\b/i.test(modelId);
}
