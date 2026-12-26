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
import { inferProviderFromModel } from '../../model-string';
import { withFinishReasons } from '../../sse';
import { getAISDKVersion } from './version';
import { createNvidiaNimProvider, toNvidiaNimModelId } from './nvidia-nim';
import { withStreamUsage } from './stream-usage';
import { withEarlierTools } from './earlier-tools';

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
  'google-vertex': ['GOOGLE_VERTEX_API_KEY'],
  'amazon-bedrock': ['AWS_BEARER_TOKEN_BEDROCK'],
};

/** Any of these says that a cloud finds the credentials by itself. */
const CLOUD_SIGN_IN: Record<string, readonly string[]> = {
  'google-vertex': ['GOOGLE_APPLICATION_CREDENTIALS', 'GOOGLE_VERTEX_PROJECT'],
  'amazon-bedrock': ['AWS_PROFILE', 'AWS_WEB_IDENTITY_TOKEN_FILE', 'AWS_CONTAINER_CREDENTIALS_RELATIVE_URI', 'AWS_CONTAINER_CREDENTIALS_FULL_URI'],
};

/** First AI SDK major whose package takes an apiKey; older ones quietly use other credentials. */
const API_KEY_SINCE: Record<string, number> = { 'amazon-bedrock': 5, 'google-vertex': 6 };

export function getApiKeyFromEnv(providerId: string): string | undefined {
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
 * The variables that can hold a provider's key, the one to recommend first.
 * Empty for a server on your own machine: it needs none.
 */
export function getProviderKeyVariables(providerId: string): string[] {
  const resolved = resolveProviderAlias(providerId);
  const envKey = AISDK_PROVIDERS[resolved]?.envKey;
  if (!envKey || isLocalServerProvider(resolved)) return [];
  const others = resolved === 'nvidia-nim' ? ['NVIDIA_NIM_API_KEY'] : API_KEY_ENV[resolved] ?? [];
  return [...new Set([envKey, ...others])];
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
      `Supported providers: ${listSupportedProviders().join(', ')}. ${getInstallHint(resolved)}`,
      'PROVIDER_NOT_FOUND',
      false
    );
  }
  
  // Other packages may not take a fetch option.
  if (/^@(?:ai-sdk|openrouter)\//.test(providerInfo.package)) {
    const fetchImpl = withFinishReasons(options?.fetch);
    options = { ...options, fetch: resolved === 'anthropic' ? withEarlierTools(fetchImpl) : fetchImpl };
  }
  // The only one of them that has to be asked for the tokens of a stream.
  const counted = providerInfo.package === '@ai-sdk/openai-compatible' && { includeUsage: true, fetch: withStreamUsage(options?.fetch) };

  // Dynamically import the provider package. The comments make bundlers leave
  // these imports to Node: they cannot follow a computed name, and webpack and
  // Turbopack would put an always failing "not found" in its place.
  try {
    if (resolved === 'nvidia-nim') {
      return await createNvidiaNimProvider({ ...options, ...counted }, providerInfo.package);
    }

    if (isLocalServerProvider(resolved)) {
      const settings = { ...options, ...resolveLocalServer(resolved, options) };
      try {
        const { createOpenAICompatible } = await import(/* webpackIgnore: true */ /* turbopackIgnore: true */ /* @vite-ignore */ providerInfo.package);
        return createOpenAICompatible({ ...settings, ...counted, name: resolved });
      } catch (error) {
        // Earlier releases used this package (AI SDK 4 only, Ollama's own protocol).
        // Put together, so that no bundler resolves it: Vite's dev server read a plain
        // constant, and then loaded no provider at all.
        const legacyPackage = ['ollama', 'ai', 'provider'].join('-');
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
    if (resolved === 'amazon-bedrock' && !apiKey && !getEnv('AWS_ACCESS_KEY_ID') && usesCloudSignIn(resolved)) {
      return createFn({ credentialProvider: await awsSignIn(), ...settings } as AISDKProviderOptions);
    }
    if (resolved === 'openai-compatible') {
      settings.baseURL ||= getEnv('OPENAI_COMPATIBLE_BASE_URL')?.trim();
      if (!settings.baseURL) {
        throw new AISDKError(`Provider '${resolved}' needs a baseURL, or its address in OPENAI_COMPATIBLE_BASE_URL.`, 'INVALID_REQUEST', false);
      }
      return createFn({ name: resolved, ...settings, ...counted } as AISDKProviderOptions);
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
    return 'Check the provider name, or add your own with registerProvider(). ' +
      "For a model on a server of your own, set its baseURL and write 'openai/' before the name.";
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

/** AWS profiles, SSO and roles, as the AWS SDK finds them. The provider package knows only keys. */
async function awsSignIn(): Promise<unknown> {
  const packageName = ['@aws-sdk', 'credential-providers'].join('/'); // Not for a bundler to resolve.
  try {
    const aws = await import(/* webpackIgnore: true */ /* turbopackIgnore: true */ /* @vite-ignore */ packageName);
    return aws.fromNodeProviderChain();
  } catch (error) {
    throw new AISDKError(
      `To use your AWS sign-in (AWS_PROFILE or a role), run: npm install ${packageName}. ` +
      'Without it, set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY, or AWS_BEARER_TOKEN_BEDROCK.',
      'MISSING_DEPENDENCY', false, error
    );
  }
}

/**
 * Whether a cloud's own sign-in is set up: for Vertex a service account file, `gcloud` or
 * the machine it runs on; for Bedrock an AWS profile or role. It is tried at the first request.
 */
export function usesCloudSignIn(providerId: string): boolean {
  return CLOUD_SIGN_IN[resolveProviderAlias(providerId)]?.some((name) => getEnv(name)) ?? false;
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
  // a local container) when the provider is created. Ollama and LM Studio need
  // none, and neither do many servers behind openai-compatible.
  const resolved = resolveProviderAlias(providerId);
  if (['nvidia-nim', 'openai-compatible'].includes(resolved) || isLocalServerProvider(resolved)
    || getApiKeyFromEnv(resolved) || usesCloudSignIn(resolved)) {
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
  const signIn: Record<string, string> = {
    'google-vertex': ' To use your Google Cloud sign-in, set GOOGLE_VERTEX_PROJECT and GOOGLE_VERTEX_LOCATION.',
    'amazon-bedrock': ' Or set AWS_BEARER_TOKEN_BEDROCK, or AWS_PROFILE to use your AWS sign-in.',
  };
  return `Missing API key for provider '${providerId}'. Set the ${envKey} environment variable.${signIn[resolveProviderAlias(providerId)] ?? ''}`;
}
