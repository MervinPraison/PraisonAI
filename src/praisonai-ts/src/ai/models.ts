/**
 * Models - AI SDK Wrapper
 * 
 * Provides model aliases and utilities for model resolution.
 */

import { parseModelString } from '../llm/model-string';
import { getEnv, resolveOpenAIApiKey } from '../llm/openaiClientOptions';
import { checkModelObject, checkModelRequest } from '../model-harness/guard';
import { googleKeyForAISDK, loadGoogleProvider, loadOpenAIProvider } from './load-ai-sdk';

/**
 * Model aliases for common models across providers.
 * Maps friendly names to provider/model format.
 */
const SOL = 'openai/gpt-6.2-sol';
const LUNA = 'openai/gpt-6-luna';
const SONNET = 'anthropic/claude-sonnet-5-5';
const OPUS = 'anthropic/claude-opus-5-5';
const FLASH = 'google/gemini-3.8-flash';
const DEEPSEEK = 'deepseek/deepseek-flash';
const GROQ_BIG = 'groq/openai/gpt-oss-120b';
const GPT_IMG = 'openai/gpt-image-2.5-flare';

export const MODEL_ALIASES: Record<string, string> = {
  // OpenAI
  'gpt-4o': SOL,
  'gpt-4o-mini': LUNA,
  'gpt-4-turbo': SOL,
  'gpt-4': SOL,
  'gpt-3.5-turbo': LUNA,
  'gpt-5': SOL,
  'gpt-6-luna': LUNA,
  'o1': SOL,
  'o1-mini': LUNA,
  'o1-preview': SOL,
  'o3': SOL,
  'o3-mini': LUNA,
  
  // Anthropic
  'claude-4': SONNET,
  'claude-4-opus': OPUS,
  'claude-4-sonnet': SONNET,
  'claude-3.7-sonnet': SONNET,
  'claude-3.5-sonnet': SONNET,
  'claude-3-sonnet': SONNET,
  'claude-3-opus': OPUS,
  'claude-3-haiku': 'anthropic/claude-haiku-5-5',
  
  // Google
  'gemini-3': FLASH,
  'gemini-2.5-pro': 'google/gemini-2.5-pro',
  'gemini-2.5-flash': 'google/gemini-2.5-flash',
  'gemini-2.0-flash': FLASH,
  'gemini-1.5-pro': FLASH,
  'gemini-1.5-flash': FLASH,
  
  // DeepSeek
  'deepseek-r1': DEEPSEEK,
  'deepseek-v3': DEEPSEEK,
  'deepseek-v3.2': DEEPSEEK,
  
  // Meta Llama
  'llama-3.1': GROQ_BIG,
  'llama-3.1-8b': 'groq/openai/gpt-oss-20b',
  'llama-3.1-70b': GROQ_BIG,
  'llama-3.1-405b': 'together/deepseek-ai/DeepSeek-V4.1-Flash',
  
  // Embedding models
  'text-embedding-3-small': 'openai/text-embedding-3-small',
  'text-embedding-3-large': 'openai/text-embedding-3-large',
  'text-embedding-004': 'google/gemini-embedding-2',
  'gemini-embedding-001': 'google/gemini-embedding-001',
  'gemini-embedding-2': 'google/gemini-embedding-2',
  
  // Image models
  'dall-e-3': GPT_IMG,
  'dall-e-2': GPT_IMG,
  'imagen-3': 'google/gemini-nano-banana-3',
};

const warned = new Set<string>();
const hasOwn = (k: string) => Object.prototype.hasOwnProperty.call(MODEL_ALIASES, k);

function lookupAlias(alias: string): string | undefined {
  if (!hasOwn(alias)) return undefined;
  const target = MODEL_ALIASES[alias];
  if (target.slice(target.indexOf('/') + 1) !== alias && !warned.has(alias)) {
    warned.add(alias);
    console.warn(`Model alias '${alias}' is retired; using '${target}'.`);
  }
  return target;
}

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
  const aliased = lookupAlias(model);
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
  const config = parseModel(model);
  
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
  const config = parseModel(model);
  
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
  return hasOwn(alias);
}

/**
 * Resolve a model alias to its full provider/model format.
 */
export function resolveModelAlias(alias: string): string {
  return lookupAlias(alias) || alias;
}
