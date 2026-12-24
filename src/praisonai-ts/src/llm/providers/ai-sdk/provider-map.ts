/**
 * AI SDK Provider Map
 * 
 * Maps model strings to AI SDK providers with lazy loading.
 * Supports formats: "provider/model" or "model" (uses default provider)
 */

import { 
  AISDKError, 
  AISDKProviderOptions, 
  AISDK_PROVIDERS, 
  PROVIDER_ALIASES,
  UNPUBLISHED_PROVIDER_PACKAGES
} from './types';
import { getEnv } from '../../openaiClientOptions';
import { isLocalServerProvider, resolveLocalServer } from '../../local-server';
import { withFinishReasons } from '../../sse';
import { getAISDKVersion } from './version';
import { createNvidiaNimProvider, toNvidiaNimModelId } from './nvidia-nim';

/**
 * Parsed model string result
 */
export interface ParsedModel {
  providerId: string;
  modelId: string;
}

/**
 * Provider factory function type
 */
export type ProviderFactory = (options?: AISDKProviderOptions) => unknown;

/**
 * Custom provider registration
 */
const customProviders = new Map<string, ProviderFactory>();

/** Factory exports that are not `create<ProviderId>` (compared without case or dashes). */
const FACTORY_EXPORTS: Record<string, string> = {
  google: 'createGoogleGenerativeAI',
  'google-vertex': 'createVertex',
  'azure-ai': 'createAzure',
  'ai-gateway': 'createGateway',
  'voyage-ai': 'createVoyage',
  friendliai: 'createFriendli',
};

/** Key variables for packages that read another name, or none, by themselves. */
const API_KEY_ENV: Record<string, readonly string[]> = {
  google: ['GOOGLE_GENERATIVE_AI_API_KEY', 'GOOGLE_API_KEY', 'GEMINI_API_KEY'],
  togetherai: ['TOGETHER_API_KEY'],
  'openai-compatible': ['OPENAI_COMPATIBLE_API_KEY'],
};

/** First AI SDK major whose package takes an apiKey; older ones quietly use other credentials. */
const API_KEY_SINCE: Record<string, number> = { 'amazon-bedrock': 5, 'google-vertex': 6 };

function getApiKeyFromEnv(providerId: string): string | undefined {
  return API_KEY_ENV[providerId]?.map(getEnv).find(Boolean);
}

/**
 * Parse a model string into provider and model ID
 * 
 * @example
 * parseModelString("openai/gpt-6-luna") // { providerId: "openai", modelId: "gpt-6-luna" }
 * parseModelString("gpt-6-luna") // { providerId: "openai", modelId: "gpt-6-luna" }
 * parseModelString("claude-3-5-sonnet") // { providerId: "anthropic", modelId: "claude-3-5-sonnet" }
 */
export function parseModelString(model: string, defaultProvider: string = 'openai'): ParsedModel {
  if (model.includes('/')) {
    const [providerId, ...rest] = model.split('/');
    const resolvedProvider = resolveProviderAlias(providerId.toLowerCase());
    const modelId = rest.join('/');
    return { 
      providerId: resolvedProvider, 
      modelId: resolvedProvider === 'nvidia-nim' ? toNvidiaNimModelId(modelId) : modelId
    };
  }
  
  // Infer provider from model prefix
  const providerId = inferProviderFromModel(model) || resolveProviderAlias(defaultProvider);
  return { 
    providerId, 
    modelId: providerId === 'nvidia-nim' ? toNvidiaNimModelId(model) : model 
  };
}

/**
 * Resolve provider alias to canonical name
 */
export function resolveProviderAlias(providerId: string): string {
  return PROVIDER_ALIASES[providerId] || providerId;
}

/**
 * Infer provider from model name prefix
 */
function inferProviderFromModel(model: string): string | null {
  const lowerModel = model.toLowerCase();
  
  // OpenAI models
  if (lowerModel.startsWith('gpt-') || 
      lowerModel.startsWith('o1') || 
      lowerModel.startsWith('o3') ||
      lowerModel.startsWith('o4') ||
      lowerModel.startsWith('text-') ||
      lowerModel.startsWith('davinci') ||
      lowerModel.startsWith('curie') ||
      lowerModel.startsWith('babbage') ||
      lowerModel.startsWith('ada')) {
    return 'openai';
  }
  
  // Anthropic models
  if (lowerModel.startsWith('claude-')) {
    return 'anthropic';
  }
  
  // Google models
  if (lowerModel.startsWith('gemini-') || 
      lowerModel.startsWith('palm-') ||
      lowerModel.startsWith('bison')) {
    return 'google';
  }
  
  // Mistral models
  if (lowerModel.startsWith('mistral-') || 
      lowerModel.startsWith('mixtral-') ||
      lowerModel.startsWith('codestral')) {
    return 'mistral';
  }
  
  // Cohere models
  if (lowerModel.startsWith('command-')) {
    return 'cohere';
  }
  
  // DeepSeek models
  if (lowerModel.startsWith('deepseek-')) {
    return 'deepseek';
  }
  
  // Groq models (llama, mixtral via groq)
  if (lowerModel.startsWith('llama-') || lowerModel.includes('groq')) {
    return 'groq';
  }
  
  return null;
}

/**
 * Check if a provider is supported
 */
export function isProviderSupported(providerId: string): boolean {
  const resolved = resolveProviderAlias(providerId);
  return resolved in AISDK_PROVIDERS || customProviders.has(resolved);
}

/**
 * Get the package name for a provider
 */
export function getProviderPackage(providerId: string): string | null {
  const resolved = resolveProviderAlias(providerId);
  return AISDK_PROVIDERS[resolved]?.package || null;
}

/**
 * Get the environment variable key for a provider's API key
 */
export function getProviderEnvKey(providerId: string): string | null {
  const resolved = resolveProviderAlias(providerId);
  return AISDK_PROVIDERS[resolved]?.envKey || null;
}

/**
 * List all supported providers
 */
export function listSupportedProviders(): string[] {
  const builtIn = Object.keys(AISDK_PROVIDERS);
  const custom = Array.from(customProviders.keys());
  return [...new Set([...builtIn, ...custom])];
}

/**
 * Register a custom provider factory
 * 
 * @example
 * registerCustomProvider('my-provider', (options) => createMyProvider(options));
 */
export function registerCustomProvider(
  providerId: string, 
  factory: ProviderFactory
): void {
  customProviders.set(providerId.toLowerCase(), factory);
}

/**
 * Unregister a custom provider
 */
export function unregisterCustomProvider(providerId: string): boolean {
  return customProviders.delete(providerId.toLowerCase());
}

/**
 * Get a custom provider factory
 */
export function getCustomProvider(providerId: string): ProviderFactory | undefined {
  return customProviders.get(providerId.toLowerCase());
}

/**
 * Dynamically import and create an AI SDK provider
 * Uses lazy loading to avoid importing AI SDK packages until needed
 */
export async function createAISDKProvider(
  providerId: string,
  options?: AISDKProviderOptions
): Promise<unknown> {
  const resolved = resolveProviderAlias(providerId);
  
  // Check for custom provider first
  const customFactory = customProviders.get(resolved);
  if (customFactory) {
    return customFactory(options);
  }
  
  // Check if provider is supported
  const providerInfo = AISDK_PROVIDERS[resolved];
  if (!providerInfo) {
    throw new AISDKError(
      `Provider '${providerId}' is not supported. ` +
      `Supported providers: ${listSupportedProviders().join(', ')}`,
      'PROVIDER_NOT_FOUND',
      false
    );
  }
  
  // Other packages may not take a fetch option.
  if (/^@(?:ai-sdk|openrouter)\//.test(providerInfo.package)) {
    options = { ...options, fetch: withFinishReasons(options?.fetch) };
  }

  // Dynamically import the provider package. The comments make bundlers leave
  // these imports to Node: they cannot follow a computed name, and webpack and
  // Turbopack would put an always failing "not found" in its place.
  try {
    if (resolved === 'nvidia-nim') {
      return await createNvidiaNimProvider(options, providerInfo.package);
    }

    if (isLocalServerProvider(resolved)) {
      const settings = { ...options, ...resolveLocalServer(resolved, options) };
      try {
        const { createOpenAICompatible } = await import(/* webpackIgnore: true */ /* turbopackIgnore: true */ /* @vite-ignore */ providerInfo.package);
        return createOpenAICompatible({ ...settings, name: resolved });
      } catch (error) {
        // Earlier releases used this package (AI SDK 4 only, Ollama's own protocol).
        // A variable, so bundlers do not try to resolve it.
        const legacyPackage = 'ollama-ai-provider';
        const legacy = resolved === 'ollama' ? await import(/* webpackIgnore: true */ /* turbopackIgnore: true */ /* @vite-ignore */ legacyPackage).catch(() => null) : null;
        if (!legacy) throw error;
        return legacy.createOllama({ ...settings, baseURL: settings.baseURL.replace(/\/v\d+$/, '/api') });
      }
    }

    const keySince = API_KEY_SINCE[resolved];
    if (options?.apiKey && keySince) {
      const version = await getAISDKVersion();
      if (Number.parseInt(version ?? '', 10) < keySince) {
        throw new AISDKError(
          `Provider '${resolved}' takes an apiKey from AI SDK ${keySince} on (installed: ${version}). ` +
          `Upgrade 'ai' and '${providerInfo.package}', or leave apiKey out to use your cloud credentials.`,
          'AUTHENTICATION',
          false
        );
      }
    }

    const providerModule = await import(/* webpackIgnore: true */ /* turbopackIgnore: true */ /* @vite-ignore */ providerInfo.package);
    const createFn = findProviderFactory(providerModule, resolved);
    
    if (!createFn) {
      // Try direct provider export (some packages export the provider directly)
      const directProvider = providerModule[resolved.replace(/-/g, '')];
      if (directProvider) {
        const given = (['apiKey', 'baseURL', 'headers'] as const).filter(key => options?.[key]);
        if (given.length > 0) {
          // The ready-made instance only knows its own address and key.
          throw new AISDKError(
            `'${providerInfo.package}' has no factory function, so ${given.join(', ')} ` +
            `cannot be applied to provider '${resolved}'. Use registerAISDKCustomProvider() to supply a configured one.`,
            'PROVIDER_ERROR',
            false
          );
        }
        return directProvider;
      }
      
      throw new AISDKError(
        `Could not find provider factory in '${providerInfo.package}'`,
        'PROVIDER_ERROR',
        false
      );
    }
    
    const apiKey = options?.apiKey || getApiKeyFromEnv(resolved);
    const settings = { ...options, ...(apiKey ? { apiKey } : {}) };
    if (resolved === 'openai-compatible') {
      if (!settings.baseURL) {
        throw new AISDKError(`Provider '${resolved}' needs a baseURL.`, 'INVALID_REQUEST', false);
      }
      return createFn({ name: resolved, ...settings } as AISDKProviderOptions);
    }
    return createFn(settings);
  } catch (error: unknown) {
    if (error instanceof AISDKError) {
      throw error;
    }
    
    const errorMessage = error instanceof Error ? error.message : String(error);
    
    // Check if it's a missing dependency error
    if (errorMessage.includes('Cannot find module') || 
        errorMessage.includes('MODULE_NOT_FOUND') ||
        (error as { code?: unknown } | null)?.code === 'ERR_MODULE_NOT_FOUND') {
      throw new AISDKError(
        `AI SDK provider package '${providerInfo.package}' is not installed. ` +
        getInstallHint(resolved),
        'MISSING_DEPENDENCY',
        false,
        error
      );
    }
    
    throw new AISDKError(
      `Failed to create AI SDK provider '${providerId}': ${errorMessage}`,
      'PROVIDER_ERROR',
      false,
      error
    );
  }
}

/**
 * How to get the package for a provider. An install command is offered only for
 * packages in our own list that have an npm release.
 */
export function getInstallHint(providerId: string): string {
  const resolved = resolveProviderAlias(providerId.toLowerCase());
  const info = AISDK_PROVIDERS[resolved];
  if (!info) {
    return 'Check the provider name, or add your own with registerProvider().';
  }
  if (UNPUBLISHED_PROVIDER_PACKAGES.has(info.package)) {
    return `'${info.package}' is not on npm. If the service is OpenAI-compatible, pass its baseURL and the model name ` +
      `without the '${resolved}/' prefix; otherwise use registerAISDKCustomProvider().`;
  }
  return `Install it with: npm install ai ${info.package}`;
}

/** Find the package's create function, whatever its capitalisation (createDeepSeek, createTogetherAI). */
function findProviderFactory(providerModule: any, providerId: string): ProviderFactory | undefined {
  // A CommonJS package imported from ESM can carry its exports on `default`.
  const sources = [providerModule, providerModule.default].filter(source => source && typeof source === 'object');
  for (const name of [FACTORY_EXPORTS[providerId], `create${providerId.replace(/-/g, '')}`]) {
    if (!name) continue;
    for (const source of sources) {
      const key = Object.keys(source).find(candidate => candidate.toLowerCase() === name.toLowerCase());
      if (key && typeof source[key] === 'function') return source[key];
    }
  }
  return typeof providerModule.default === 'function' ? providerModule.default : undefined;
}

/**
 * Validate that a provider has the required API key
 */
export function validateProviderApiKey(providerId: string, explicitApiKey?: string): boolean {
  // A key passed programmatically (e.g. new Agent({ apiKey })) is as valid as
  // one in the environment; the AI SDK provider receives it directly.
  if (explicitApiKey) {
    return true;
  }
  // NIM resolves its own key (NVIDIA_NIM_API_KEY / NVIDIA_API_KEY, or none for
  // a local container) when the provider is created. Ollama and LM Studio need none.
  const resolved = resolveProviderAlias(providerId);
  if (resolved === 'nvidia-nim' || isLocalServerProvider(resolved) || getApiKeyFromEnv(resolved)) {
    return true;
  }
  const envKey = getProviderEnvKey(providerId);
  if (!envKey) {
    return true; // Custom providers may not need env keys
  }
  return !!getEnv(envKey);
}

/**
 * Get missing API key message for a provider
 */
export function getMissingApiKeyMessage(providerId: string): string {
  const envKey = getProviderEnvKey(providerId);
  if (!envKey) {
    return `Provider '${providerId}' may require authentication. Check provider documentation.`;
  }
  return `Missing API key for provider '${providerId}'. Set the ${envKey} environment variable.`;
}
