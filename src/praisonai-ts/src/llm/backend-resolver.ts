/**
 * Backend Resolver - which client serves a model
 * 
 * Resolution order, unless 'ai-sdk' or 'native' is asked for:
 * 0. Built-in client for local servers (ollama/, lm-studio/)
 * 1. Our own client: OpenAI, Anthropic, Google, or one added with registerProvider().
 *    Installing the `ai` package does not change these.
 * 2. AI SDK backend, for every other provider
 * 3. Error with actionable guidance
 * 
 * Environment variables:
 * - PRAISONAI_BACKEND: 'ai-sdk' | 'native' | 'auto' (default: 'auto')
 */

import type { LLMProvider, ProviderConfig } from './providers/types';
import { getEnv, isOpenAIHost } from './openaiClientOptions';
// Static imports. resolveBackendSync() used to `require()` these inside its
// body, which in the ESM build made scripts/esm-shim.js prepend a top-level-
// await createRequire banner -- unbuildable for the Android 8 WebView that
// `praisonai/mobile` targets -- and, worse, the shim repointed the require at
// the CommonJS twin in dist/, so an ESM caller of the sync path got a SECOND
// copy of the provider registry that could not see providers registered on the
// first. Neither module imports this file back (no cycle), and neither loads
// the AI SDK itself: backend.ts defers `import('ai')` until the first call.
import { createAISDKBackend, getCustomProvider, resolveProviderAlias } from './providers/ai-sdk';
import { getInstallHint, isProviderSupported, parseModelString as parseAISDKModelString } from './providers/ai-sdk/provider-map';
import type { AISDKBackendConfig, AttributionContext } from './providers/ai-sdk';
import { fetchWithAttribution } from './attribution';
import { createProvider, hasProvider, OpenAIProvider } from './providers';
import { importAISDK } from './providers/ai-sdk/import-ai';
import { isLocalServerProvider, resolveLocalServer } from './local-server';
import { resolveDefaultModel } from './default-model';
import { parseModelString } from './model-string';

export { parseModelString };

export type BackendSource = 'ai-sdk' | 'native' | 'custom' | 'legacy';

export interface BackendResolutionResult {
  provider: LLMProvider;
  source: BackendSource;
  providerId: string;
  modelId: string;
  warnings?: string[];
}

export interface ResolveBackendOptions {
  /** Force a specific backend: 'ai-sdk' | 'native' | 'auto' (default: 'auto') */
  backend?: 'ai-sdk' | 'native' | 'auto';
  /** Provider configuration (API keys, timeouts, etc.) */
  config?: ProviderConfig;
  /** Ids to send with each request, as `X-Agent-Id`, `X-Run-Id`, `X-Session-Id` and so on. Without it none are sent. */
  attribution?: AttributionContext;
}

// Cached availability check
let _aiSdkAvailable: boolean | null = null;
let _aiSdkCheckPromise: Promise<boolean> | null = null;

/**
 * Check if AI SDK is available (installed)
 * Result is cached after first check
 */
export async function isAISDKAvailable(): Promise<boolean> {
  if (_aiSdkAvailable !== null) {
    return _aiSdkAvailable;
  }
  
  if (_aiSdkCheckPromise) {
    return _aiSdkCheckPromise;
  }
  
  _aiSdkCheckPromise = (async () => {
    try {
      await importAISDK();
      _aiSdkAvailable = true;
      return true;
    } catch {
      _aiSdkAvailable = false;
      return false;
    }
  })();
  
  return _aiSdkCheckPromise;
}

/**
 * Reset the AI SDK availability cache (for testing)
 */
export function resetAISDKAvailabilityCache(): void {
  _aiSdkAvailable = null;
  _aiSdkCheckPromise = null;
}

/**
 * Get the preferred backend from environment
 */
export function getPreferredBackend(): 'ai-sdk' | 'native' | 'auto' {
  const env = getEnv('PRAISONAI_BACKEND')?.toLowerCase();
  if (env === 'ai-sdk' || env === 'aisdk') return 'ai-sdk';
  if (env === 'native' || env === 'legacy') return 'native';
  return 'auto';
}

/**
 * AI SDK backend config from a resolve call. The backend keys credentials by
 * provider id (config.providers[id]) while ProviderConfig is flat, so map the
 * flat values onto the provider the backend itself will pick for this model.
 * `fetch` carries any subscription `auth` headers wrapped onto it, so it must
 * reach the AI SDK provider too.
 */
function toAISDKConfig(modelString: string, options: ResolveBackendOptions): AISDKBackendConfig {
  const { apiKey, baseUrl, fetch, maxTokens } = options.config ?? {};
  return {
    ...options.config,
    ...(maxTokens ? { maxOutputTokens: maxTokens } : {}),
    providers: apiKey || baseUrl || fetch
      ? {
          [parseAISDKModelString(modelString).providerId]: {
            ...(apiKey ? { apiKey } : {}),
            ...(baseUrl ? { baseURL: baseUrl } : {}),
            ...(fetch ? { fetch } : {}),
          },
        }
      : undefined,
    attribution: options.attribution,
  };
}

/** Provider config for a client of our own; its requests all go through `fetch`. */
function toOwnConfig({ config, attribution }: ResolveBackendOptions): ProviderConfig | undefined {
  return attribution ? { ...config, fetch: fetchWithAttribution(config?.fetch, () => attribution) } : config;
}

/**
 * Built-in client for `ollama/<model>` and `lm-studio/<model>`: no extra
 * package and no key. A provider the caller registered under that name wins.
 */
function createLocalProvider(
  providerId: string,
  modelId: string,
  config?: ProviderConfig
): LLMProvider | undefined {
  const localId = resolveProviderAlias(providerId);
  if (!isLocalServerProvider(localId)) return undefined;
  if ([providerId, localId].some(id => hasProvider(id) || getCustomProvider(id))) return undefined;
  const { baseURL, apiKey } = resolveLocalServer(localId, { apiKey: config?.apiKey, baseURL: config?.baseUrl });
  return Object.assign(new OpenAIProvider(modelId, { ...config, baseUrl: baseURL, apiKey }), { providerId: localId });
}

const isOwnServer = (baseURL?: string): boolean => Boolean(baseURL?.trim()) && !isOpenAIHost(baseURL!.trim());

/**
 * Whether we have a client of our own for this model. A provider that the
 * caller gave to the AI SDK under that name wins, and a bare name such as
 * `mistral-large` belongs to the provider that the AI SDK reads in it, unless
 * it is meant for the server at `OPENAI_BASE_URL`.
 */
function hasOwnClient(modelString: string, providerId: string): boolean {
  return hasProvider(providerId)
    && ![providerId, resolveProviderAlias(providerId)].some(getCustomProvider)
    && (modelString.includes('/') || providerId === 'openai' && isOwnServer(getEnv('OPENAI_BASE_URL')) || parseAISDKModelString(modelString).providerId === providerId);
}

/**
 * Whether `model`, such as `meta-llama/Llama-3.3-70B`, is a whole name on a server of
 * the caller's own: what is before the slash is no provider. Qwen's models have such
 * names too, and the package of the provider `qwen` is not on npm.
 */
export function isNameOnOwnServer(model: string, baseUrl = getEnv('OPENAI_BASE_URL')?.trim()): boolean {
  if (!baseUrl || isOpenAIHost(baseUrl) || !model.includes('/')) return false;
  const { providerId } = parseModelString(model);
  return !hasProvider(providerId) && !getCustomProvider(providerId) && (providerId === 'qwen' || !isProviderSupported(providerId));
}

/** Such a model, asked with the built-in client. */
function createOnOwnServer(model: string, options: ResolveBackendOptions): BackendResolutionResult | undefined {
  if (!isNameOnOwnServer(model, options.config?.baseUrl)) return undefined;
  return { provider: new OpenAIProvider(model, toOwnConfig(options)), source: 'native', providerId: 'openai', modelId: model };
}

/**
 * Resolve the best available backend for a model
 * 
 * @param modelString - Model string in format "provider/model" or just "model"
 * @param options - Resolution options
 * @returns Backend resolution result with provider instance
 * 
 * @example
 * ```typescript
 * const { provider, source } = await resolveBackend('openai/gpt-6-luna');
 * const result = await provider.generateText({ messages: [...] });
 * ```
 */
export async function resolveBackend(
  modelString: string,
  options: ResolveBackendOptions = {}
): Promise<BackendResolutionResult> {
  const onOwnServer = createOnOwnServer(modelString, options);
  if (onOwnServer) return onOwnServer;
  const { providerId, modelId } = parseModelString(modelString, options.config?.baseUrl);
  const preferredBackend = options.backend || getPreferredBackend();
  const warnings: string[] = [];

  const local = preferredBackend === 'ai-sdk' ? undefined : createLocalProvider(providerId, modelId, toOwnConfig(options));
  if (local) {
    return { provider: local, source: 'native', providerId, modelId };
  }
  
  const ownClient = hasOwnClient(modelString, providerId);
  if (preferredBackend === 'ai-sdk' || (preferredBackend === 'auto' && !ownClient)) {
    const aiSdkAvailable = await isAISDKAvailable();
    
    if (aiSdkAvailable) {
      try {
        const backend = createAISDKBackend(modelString, toAISDKConfig(modelString, options));
        
        return {
          provider: backend,
          source: 'ai-sdk',
          providerId,
          modelId,
          warnings: warnings.length > 0 ? warnings : undefined,
        };
      } catch (error: any) {
        if (preferredBackend === 'ai-sdk') {
          // User explicitly requested AI SDK, throw error
          throw new Error(
            `AI SDK backend failed for '${modelString}': ${error.message}. ` +
            `Set PRAISONAI_BACKEND=native to use native providers.`
          );
        }
        // Auto mode: fall through to native
        warnings.push(`AI SDK failed: ${error.message}, falling back to native provider`);
      }
    } else if (preferredBackend === 'ai-sdk') {
      throw new Error(
        `AI SDK is not installed but PRAISONAI_BACKEND=ai-sdk is set. ` +
        `Install with: npm install ai @ai-sdk/openai @ai-sdk/anthropic @ai-sdk/google`
      );
    }
  }
  
  // Try native provider registry
  try {
    const provider = createProvider(modelString, toOwnConfig(options));
    
    return {
      provider,
      source: 'native',
      providerId,
      modelId,
      warnings: warnings.length > 0 ? warnings : undefined,
    };
  } catch (error: any) {
    // Such as a missing key: no other package would help.
    if (ownClient) throw new Error(`Cannot resolve backend for '${modelString}': ${error.message}`);
    throw new Error(
      `Cannot resolve backend for '${modelString}'. ` +
      `Neither AI SDK nor native provider available. ` +
      `${getInstallHint(providerId)} -- ` +
      `Original error: ${error.message}`
    );
  }
}

/**
 * Resolve backend synchronously using cached availability
 * Only works if isAISDKAvailable() has been called before
 * Falls back to native if cache is not populated
 */
export function resolveBackendSync(
  modelString: string,
  options: ResolveBackendOptions = {}
): BackendResolutionResult {
  const onOwnServer = createOnOwnServer(modelString, options);
  if (onOwnServer) return onOwnServer;
  const { providerId, modelId } = parseModelString(modelString, options.config?.baseUrl);
  const preferredBackend = options.backend || getPreferredBackend();

  const local = preferredBackend === 'ai-sdk' ? undefined : createLocalProvider(providerId, modelId, toOwnConfig(options));
  if (local) {
    return { provider: local, source: 'native', providerId, modelId };
  }
  
  if (_aiSdkAvailable === true && (preferredBackend === 'ai-sdk'
    || (preferredBackend === 'auto' && !hasOwnClient(modelString, providerId)))) {
    try {
      const backend = createAISDKBackend(modelString, toAISDKConfig(modelString, options));
      
      return {
        provider: backend,
        source: 'ai-sdk',
        providerId,
        modelId,
      };
    } catch {
      // Fall through to native
    }
  }
  
  // Use native provider
  const provider = createProvider(modelString, toOwnConfig(options));
  
  return {
    provider,
    source: 'native',
    providerId,
    modelId,
  };
}

/** Whose key and which server the model calls of an agent use. */
export interface ConnectionOptions {
  /** API key of the model's provider. Default: its environment variable, such as `OPENAI_API_KEY`. */
  apiKey?: string;
  /** Address of the provider, for a server that speaks its protocol. */
  baseURL?: string;
}

/** The client for `model`, on a key and an address of its own when there are any. */
export async function providerFor(model: string, connection: ConnectionOptions): Promise<LLMProvider> {
  return (await backendFor(model, connection)).provider;
}

/** {@link providerFor}, and whether it is the AI SDK (`source`), which checks answers against a schema object itself. */
export async function backendFor(model: string, { apiKey, baseURL }: ConnectionOptions) {
  // A server of your own is taken to speak OpenAI's protocol, as in Agent.
  const name = baseURL && !model.includes('/') ? `openai/${model}` : model;
  return resolveBackend(name, {
    config: { ...(apiKey ? { apiKey } : {}), ...(baseURL ? { baseUrl: baseURL } : {}) },
  });
}

/**
 * Get default model string
 */
export function getDefaultModel(): string {
  // Delegates to the shared provider walk so this and `new Agent({})` cannot
  // disagree about what "the default model" is (Python parity:
  // `Agent._resolve_default_model`). The bare `gpt-6-luna` fallback parses to
  // the openai provider, exactly as the old `openai/gpt-6-luna` did.
  return resolveDefaultModel();
}

// Re-export types
export type { LLMProvider, ProviderConfig };
