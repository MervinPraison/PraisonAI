/**
 * Models - AI SDK Wrapper
 * 
 * Provides model aliases and utilities for model resolution.
 */

import { Logger } from '../utils/logger';
import { parseModelString } from '../llm/model-string';
import { getEnv, resolveOpenAIApiKey } from '../llm/openaiClientOptions';
import { checkModelObject, checkModelRequest } from '../model-harness/guard';
import { googleKeyForAISDK, loadGoogleProvider, loadOpenAIProvider } from './load-ai-sdk';

/**
 * Short names of models that their provider switched off, with the model that
 * takes their place. `getModel()` and `createModel()` say so once for each name.
 * A provider's own model name, such as `gpt-4`, is never listed here: it reaches
 * the server as written, because your own server may still have that model.
 */
const REPLACED_ALIASES: Record<string, string> = {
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

/**
 * Model aliases for common models across providers.
 * Maps friendly names to provider/model format.
 */
export const MODEL_ALIASES: Record<string, string> = {
  // OpenAI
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

  // Google
  'gemini-2.5-pro': 'google/gemini-2.5-pro',
  'gemini-2.5-flash': 'google/gemini-2.5-flash',
  'gemini-2.0-flash': 'google/gemini-2.0-flash',
  'gemini-1.5-pro': 'google/gemini-1.5-pro',
  'gemini-1.5-flash': 'google/gemini-1.5-flash',

  // Embedding models
  'text-embedding-3-small': 'openai/text-embedding-3-small',
  'text-embedding-3-large': 'openai/text-embedding-3-large',
  'text-embedding-004': 'google/text-embedding-004',
  'gemini-embedding-001': 'google/gemini-embedding-001',
  'gemini-embedding-2': 'google/gemini-embedding-2',

  // Image models
  'dall-e-3': 'openai/dall-e-3',
  'dall-e-2': 'openai/dall-e-2',

  ...REPLACED_ALIASES,
};

const hasOwn = (map: Record<string, string>, key: string) => Object.prototype.hasOwnProperty.call(map, key);

export type ModelId = keyof typeof MODEL_ALIASES | string;

export interface ModelConfig {
  /** Provider name */
  provider: string;
  /** Model ID */
  modelId: string;
  /** Original model string */
  original: string;
}

/**
 * Parse a model string into provider and model ID.
 * 
 * @example
 * ```typescript
 * parseModel('gpt-6-luna') // { provider: 'openai', modelId: 'gpt-6-luna', original: 'gpt-6-luna' }
 * parseModel('anthropic/claude-3-sonnet') // { provider: 'anthropic', modelId: 'claude-3-sonnet', original: 'anthropic/claude-3-sonnet' }
 * ```
 */
export function parseModel(model: ModelId): ModelConfig {
  // Check aliases first
  const aliased = hasOwn(MODEL_ALIASES, model) ? MODEL_ALIASES[model] : undefined;
  const modelString = aliased || model;
  
  if (modelString.includes('/')) {
    const parts = modelString.split('/');
    return {
      provider: parts[0].toLowerCase(),
      modelId: parts.slice(1).join('/'),
      original: model,
    };
  }
  
  // The provider that an Agent takes for the same name.
  return {
    provider: parseModelString(modelString).providerId,
    modelId: modelString,
    original: model,
  };
}

const warnedAliases = new Set<string>();

/** {@link parseModel} for a model that is about to be used: says once when a short name now means another model. */
function parseModelForUse(model: ModelId): ModelConfig {
  const replacement = hasOwn(REPLACED_ALIASES, model) ? REPLACED_ALIASES[model] : undefined;
  if (replacement && !warnedAliases.has(model)) {
    warnedAliases.add(model);
    void Logger.warnAlways(`"${model}" is a short name for a model that is no longer offered, so "${replacement}" is used. Write a full name, such as "${replacement}", to choose the model yourself.`);
  }
  return parseModel(model);
}

/**
 * A model of any other provider we know, from its own AI SDK package. A name we
 * do not know stays with the OpenAI provider: it may be served at `OPENAI_BASE_URL`.
 */
async function otherModel(
  { provider, modelId }: ModelConfig, options?: { baseURL?: string; apiKey?: string; headers?: Record<string, string> },
): Promise<any> {
  const { createAISDKProvider, isProviderSupported, parseModelString: parse } = await import('../llm/providers/ai-sdk/provider-map');
  if (!isProviderSupported(provider)) return undefined;
  const vendor: any = await createAISDKProvider(provider, options);
  // Some vendors have short names for their models, such as `nvidia/nemotron-super`.
  const name = parse(`${provider}/${modelId}`).modelId;
  return typeof vendor === 'function' ? vendor(name) : vendor.languageModel(name);
}

/**
 * Get a model instance from a model string.
 * 
 * @example
 * ```typescript
 * const model = await getModel('gpt-6-luna');
 * const result = await generateText({ model, prompt: 'Hello' });
 * ```
 */
export async function getModel(model: ModelId): Promise<any> {
  const config = parseModelForUse(model);
  
  let providerModule: any;
  try {
    switch (config.provider) {
      case 'openai':
        return (await loadOpenAIProvider())(config.modelId);
      case 'anthropic':
        providerModule = await import('@ai-sdk/anthropic');
        return providerModule.anthropic(config.modelId);
      case 'google':
        return (await loadGoogleProvider())(config.modelId);
      case 'groq':
        // @ts-ignore - Optional dependency
        providerModule = await import('@ai-sdk/groq');
        return providerModule.groq(config.modelId);
      case 'deepseek':
        // @ts-ignore - Optional dependency
        providerModule = await import('@ai-sdk/deepseek');
        return providerModule.deepseek(config.modelId);
      default:
        return await otherModel(config) ?? (await loadOpenAIProvider())(config.modelId);
    }
  } catch (error: any) {
    if (error?.name === 'AISDKError') throw error; // It says what to do.
    const { getInstallHint } = await import('../llm/providers/ai-sdk/provider-map');
    throw new Error(
      `Failed to load provider '${config.provider}': ${error.message}. ${getInstallHint(config.provider)}`
    );
  }
}

/**
 * The model for `generateText()`, `generateObject()` and their streams: a model object
 * as it is, and a name read as an Agent reads it. So a name without a provider stays at
 * your own `OPENAI_BASE_URL`, and the aliases of `getModel()` do not apply.
 */
export async function resolveModel(model: unknown): Promise<any> {
  if (typeof model !== 'string') {
    checkModelObject(model as object);
    return model;
  }
  checkModelRequest(model);
  const { providerId, modelId } = parseModelString(model);
  return getModel(`${providerId}/${modelId}`);
}

/**
 * Create a model with custom configuration.
 * 
 * @example
 * ```typescript
 * const model = await createModel('gpt-6-luna', {
 *   baseURL: 'https://custom-endpoint.com/v1',
 *   apiKey: 'custom-key'
 * });
 * ```
 */
export async function createModel(
  model: ModelId,
  options?: {
    baseURL?: string;
    apiKey?: string;
    headers?: Record<string, string>;
  }
): Promise<any> {
  const config = parseModelForUse(model);
  
  let providerModule: any;
  try {
    if (config.provider === 'anthropic') {
      providerModule = await import('@ai-sdk/anthropic');
      return providerModule.createAnthropic({
        baseURL: options?.baseURL,
        apiKey: options?.apiKey,
        headers: options?.headers,
      })(config.modelId);
    }
    if (config.provider === 'google') {
      providerModule = await import('@ai-sdk/google');
      return providerModule.createGoogleGenerativeAI({
        baseURL: options?.baseURL,
        apiKey: options?.apiKey ?? googleKeyForAISDK(),
        headers: options?.headers,
      })(config.modelId);
    }
    if (config.provider !== 'openai') {
      const other = await otherModel(config, options);
      if (other) return other;
    }
    providerModule = await import('@ai-sdk/openai');
    return providerModule.createOpenAI({
      baseURL: options?.baseURL || getEnv('OPENAI_BASE_URL'),
      apiKey: resolveOpenAIApiKey(options?.apiKey, options?.baseURL),
      headers: options?.headers,
    })(config.modelId);
  } catch (error: any) {
    throw new Error(
      `Failed to create model '${model}': ${error.message}`
    );
  }
}

/**
 * List all available model aliases.
 */
export function listModelAliases(): string[] {
  return Object.keys(MODEL_ALIASES);
}

/**
 * Check if a model alias exists.
 */
export function hasModelAlias(alias: string): boolean {
  return hasOwn(MODEL_ALIASES, alias);
}

/**
 * Resolve a model alias to its full provider/model format.
 */
export function resolveModelAlias(alias: string): string {
  return hasOwn(MODEL_ALIASES, alias) ? MODEL_ALIASES[alias] : alias;
}
