/**
 * Embeddings - AI SDK-backed embedding utilities
 * 
 * OpenAI models use the built-in client; other providers use the AI SDK.
 * Integrates with existing EmbeddingProvider interface in knowledge/rag.ts and memory/memory.ts
 */

import type { CreateEmbeddingResponse } from 'openai/resources/embeddings';
import type { EmbeddingProvider } from '../knowledge/rag';
import { isAISDKAvailable, getPreferredBackend } from './backend-resolver';
import { DEFAULT_EMBEDDING_MODELS, goesToOpenAI, oneSpelling, settingsOf, vendorOf } from '../embeddings';
import { isLocalServerProvider, resolveLocalServer } from './local-server';
import { buildOpenAIClientOptions, getEnv, resolveOpenAIApiKey } from './openaiClientOptions';
import { OpenAIFetchClient } from './openai-fetch';
import { withRetries } from './retry';
import { getCustomProvider } from './providers/ai-sdk/provider-map';
import { importAISDK } from './providers/ai-sdk/import-ai';
import { checkModelRequest } from '../model-harness/guard';

export interface EmbeddingOptions {
  /** Model to use for embeddings (default: text-embedding-3-small) */
  model?: string;
  /**
   * Requested output dimensions. Forwarded to the provider (OpenAI
   * `dimensions`, Google `outputDimensionality`) for models that support
   * truncation. Omit to use the model default; passing a value an
   * unsupported model ignores is the provider's error to raise, not something
   * this layer silently drops.
   */
  dimensions?: number;
  /** Provider to use: openai, google, cohere, mistral, voyage or ollama (default: that of the model) */
  provider?: string;
  /** API key (default: the provider's environment variable) */
  apiKey?: string;
  /** Address of the embedding API (default: the provider's own) */
  baseUrl?: string;
  /** The same as `baseUrl` */
  baseURL?: string;
  /** The same as `baseUrl` */
  apiBase?: string;
  /** Maximum retries (default: 2) */
  maxRetries?: number;
  /** Abort signal for cancellation */
  abortSignal?: AbortSignal;
  /** Additional headers */
  headers?: Record<string, string>;
  /** Force specific backend: 'ai-sdk' | 'native' | 'auto' */
  backend?: 'ai-sdk' | 'native' | 'auto';
  /** Sends the requests (default: the global `fetch`) */
  fetch?: typeof fetch;
}

export interface EmbeddingResult {
  embedding: number[];
  usage?: {
    tokens: number;
  };
  /** The model that made it, with its provider where the name alone does not say it. */
  model?: string;
  /** What sent the request: the built-in client or the AI SDK. */
  backend?: 'ai-sdk' | 'native';
}

export interface EmbeddingBatchResult {
  embeddings: number[][];
  usage?: {
    tokens: number;
  };
  model?: string;
  backend?: 'ai-sdk' | 'native';
}

/** Vendors that speak OpenAI's format at their own address, so that no package is needed. */
const OWN_SERVERS: Record<string, { baseUrl: string; keyName: string }> = {
  mistral: { baseUrl: 'https://api.mistral.ai/v1', keyName: 'MISTRAL_API_KEY' },
  voyage: { baseUrl: 'https://api.voyageai.com/v1', keyName: 'VOYAGE_API_KEY' },
};

/**
 * Get the default embedding model for a provider
 */
export function getDefaultEmbeddingModel(provider: string = 'openai', apiKey?: string): string {
  const id = provider.toLowerCase();
  const own = OWN_SERVERS[id];
  // Without a key the call goes to a gateway, if anywhere.
  if (own && !apiKey && !getEnv(own.keyName)) return DEFAULT_EMBEDDING_MODELS.openai;
  return DEFAULT_EMBEDDING_MODELS[AI_SDK_EMBEDDING_PROVIDERS[id] ?? id] || DEFAULT_EMBEDDING_MODELS.openai;
}

/**
 * Parse embedding model string into provider and model
 */
export function parseEmbeddingModel(model: string): { provider: string; model: string } {
  if (model.includes('/')) {
    const [provider, ...rest] = model.split('/');
    return { provider: provider.toLowerCase(), model: rest.join('/') };
  }
  
  // Infer provider from model name
  if (model.startsWith('text-embedding-') || model.startsWith('ada')) {
    return { provider: 'openai', model };
  }
  if (model.startsWith('voyage-')) {
    return { provider: 'anthropic', model };
  }
  if (model.startsWith('embed-')) {
    return { provider: 'cohere', model };
  }
  
  // Default to OpenAI
  return { provider: 'openai', model };
}

/**
 * The model to use. A name without a prefix belongs to `options.provider`, when
 * we know it, and gets that prefix if the name alone would say otherwise.
 * Throws when an apiKey for that provider would go to another one.
 */
export function resolveEmbeddingModel(options: EmbeddingOptions): string {
  const named = options.provider?.toLowerCase() ?? '';
  const known = AI_SDK_EMBEDDING_PROVIDERS[named];
  let model = options.model || getDefaultEmbeddingModel(known ?? options.provider);
  if (known && !model.includes('/') && parseEmbeddingModel(model).provider !== known) model = `${known}/${model}`;

  const { provider } = parseEmbeddingModel(model);
  if (named && options.apiKey && !options.baseUrl && (known ?? named) !== (AI_SDK_EMBEDDING_PROVIDERS[provider] ?? provider)) {
    throw new Error(
      `The apiKey for provider '${options.provider}' was not sent: embedding model '${model}' goes to '${provider}'. ` +
      `If '${options.provider}' is OpenAI-compatible, pass its baseUrl.`
    );
  }
  return model;
}

/**
 * Address, key and model for Mistral, Voyage and a local server. Without a key for
 * them the call stays as it is for a gateway in OPENAI_BASE_URL, which may have the
 * model, and is refused otherwise: OpenAI has not. So is a provider nobody knows.
 */
function forOwnServer(given: EmbeddingOptions): { options: EmbeddingOptions; own: boolean } {
  const options = oneSpelling(given);
  const named = options.provider?.toLowerCase();
  const model = options.model?.replace(/^anthropic\/(?=voyage-)/i, '') ?? (named === 'anthropic' ? DEFAULT_EMBEDDING_MODELS.anthropic : undefined);
  const prefix = model?.includes('/') ? model.split('/')[0].toLowerCase() : model?.startsWith('voyage-') ? 'voyage' : undefined;
  const vendor = prefix ?? named ?? vendorOf(options) ?? '';
  const local = [named, vendor].find((each) => each && isLocalServerProvider(each));
  if (local && (options.baseUrl || goesToOpenAI())) {
    const { baseURL, apiKey } = resolveLocalServer(local, { baseURL: options.baseUrl, apiKey: options.apiKey });
    return { options: { ...options, apiKey, baseUrl: baseURL, backend: 'native' }, own: false };
  }
  if (!options.baseUrl && goesToOpenAI()) {
    const unknown = [prefix, named].find((each) => each && !AI_SDK_EMBEDDING_PROVIDERS[each] && !OWN_SERVERS[each]
      && !(each === 'anthropic' && vendor === 'voyage'));
    if (unknown) {
      throw new Error(
        `Unknown embedding provider '${unknown}'. Known: openai, google, cohere, mistral, voyage, ollama. ` +
        `If '${unknown}' is OpenAI-compatible, pass its baseUrl${options.apiKey ? ': its apiKey was not sent' : ''}.`
      );
    }
  }
  const server: (typeof OWN_SERVERS)[string] | undefined = OWN_SERVERS[vendor];
  // The name alone would say OpenAI.
  if (!named && !prefix && vendor === 'google') return { options: { ...options, provider: vendor }, own: false };
  if (!server || options.baseUrl) return { options, own: false };

  // A key given for another provider is not for this one.
  const apiKey = (!named || named === vendor ? options.apiKey : undefined) ?? getEnv(server.keyName);
  if (!apiKey) {
    if (goesToOpenAI()) {
      throw new Error(`Embedding model '${model ?? DEFAULT_EMBEDDING_MODELS[vendor]}' needs a key. Set ${server.keyName}, or pass \`apiKey\`.`);
    }
    return { options, own: false };
  }
  const bare = model?.toLowerCase().startsWith(`${vendor}/`) ? model.slice(vendor.length + 1) : model ?? DEFAULT_EMBEDDING_MODELS[vendor];
  return { options: { ...options, model: bare, provider: vendor, apiKey, baseUrl: server.baseUrl, backend: 'native' }, own: true };
}

/**
 * Why the native client may not serve this call, if so. It speaks OpenAI's
 * format and defaults to OpenAI's address and key, so a key or address given
 * for another vendor must not be mixed with those, and another vendor's model
 * goes there only when OPENAI_BASE_URL names a gateway that may have it.
 */
function nativeRefusal(model: string, backend: string, { apiKey, baseUrl }: EmbeddingOptions): Error | undefined {
  const { provider } = parseEmbeddingModel(model);
  const known = AI_SDK_EMBEDDING_PROVIDERS[provider];
  if (known === 'openai') return undefined;
  if (!apiKey && !baseUrl && (!known || getEnv('OPENAI_BASE_URL'))) return undefined;
  if (baseUrl && (!known || backend === 'native')) return undefined;
  return new Error(known
    ? `The built-in embedding client does not support provider '${provider}'. Use the AI SDK: npm install ai @ai-sdk/${known}`
    : `The built-in embedding client cannot use an apiKey for provider '${provider}'. ` +
      `If the service is OpenAI-compatible, pass its baseUrl.`
  );
}

/**
 * The key for a client that would otherwise read OPENAI_API_KEY. That key is
 * not for the server of another provider the call names, and a local one may
 * need none.
 */
function openAIClientKey({ apiKey, baseUrl, provider }: EmbeddingOptions, modelProvider: string): string | undefined {
  const vendor = AI_SDK_EMBEDDING_PROVIDERS[modelProvider] ?? 'openai';
  const other = vendor !== 'openai' || (provider && AI_SDK_EMBEDDING_PROVIDERS[provider.toLowerCase()] !== 'openai');
  return !apiKey && baseUrl && other ? 'not-needed' : apiKey;
}

/** OpenAI models use the built-in client, installed AI SDK or not, unless the caller gave the AI SDK its own `openai`. */
function usesAISDK(model: string, backend: string): boolean {
  if (backend !== 'auto') return backend === 'ai-sdk';
  return AI_SDK_EMBEDDING_PROVIDERS[parseEmbeddingModel(model).provider] !== 'openai' || !!getCustomProvider('openai');
}

/**
 * Embed a single text: OpenAI models with the built-in client, others with the AI SDK
 */
export async function embed(
  text: string,
  given: EmbeddingOptions = {}
): Promise<EmbeddingResult> {
  const { options, own } = forOwnServer(given);
  const modelString = resolveEmbeddingModel(options);
  checkModelRequest(modelString);
  const preferredBackend = options.backend || getPreferredBackend();
  const refusal = nativeRefusal(modelString, preferredBackend, options);
  
  if (usesAISDK(modelString, preferredBackend)) {
    const aiSdkAvailable = await isAISDKAvailable();
    
    if (aiSdkAvailable) {
      try {
        return await embedWithAISDK(text, modelString, options);
      } catch (error: any) {
        if (preferredBackend === 'ai-sdk' || options.abortSignal?.aborted || refusal) {
          throw error;
        }
        // Fall through to native
      }
    }
  }
  
  // Fall back to native OpenAI
  if (refusal) throw refusal;
  return await embedWithNative(text, modelString, options, own);
}

/**
 * Embed multiple texts: OpenAI models with the built-in client, others with the AI SDK
 */
export async function embedMany(
  texts: string[],
  given: EmbeddingOptions = {}
): Promise<EmbeddingBatchResult> {
  if (texts.length === 0) {
    return { embeddings: [] };
  }
  
  const { options, own } = forOwnServer(given);
  const modelString = resolveEmbeddingModel(options);
  checkModelRequest(modelString);
  const preferredBackend = options.backend || getPreferredBackend();
  const refusal = nativeRefusal(modelString, preferredBackend, options);
  
  if (usesAISDK(modelString, preferredBackend)) {
    const aiSdkAvailable = await isAISDKAvailable();
    
    if (aiSdkAvailable) {
      try {
        return await embedManyWithAISDK(texts, modelString, options);
      } catch (error: any) {
        if (preferredBackend === 'ai-sdk' || options.abortSignal?.aborted || refusal) {
          throw error;
        }
        // Fall through to native
      }
    }
  }
  
  // Fall back to native OpenAI
  if (refusal) throw refusal;
  return await embedManyWithNative(texts, modelString, options, own);
}

/**
 * Embed using AI SDK
 */
async function embedWithAISDK(
  text: string,
  model: string,
  options: EmbeddingOptions
): Promise<EmbeddingResult> {
  const { provider, model: modelId } = parseEmbeddingModel(model);
  
  const ai = await importAISDK();
  
  // Get the embedding model from the appropriate provider
  const embeddingModel = await getAISDKEmbeddingModel(provider, modelId, options);
  
  const result = await ai.embed({
    model: embeddingModel,
    value: text,
    maxRetries: options.maxRetries ?? 2,
    abortSignal: options.abortSignal,
    headers: options.headers,
    ...providerDimensionsOption(provider, options.dimensions),
  });
  
  return {
    embedding: result.embedding,
    usage: result.usage ? { tokens: result.usage.tokens } : undefined,
    model,
    backend: 'ai-sdk',
  };
}

/**
 * Embed many using AI SDK
 */
async function embedManyWithAISDK(
  texts: string[],
  model: string,
  options: EmbeddingOptions
): Promise<EmbeddingBatchResult> {
  const { provider, model: modelId } = parseEmbeddingModel(model);
  
  const ai = await importAISDK();
  
  // Get the embedding model from the appropriate provider
  const embeddingModel = await getAISDKEmbeddingModel(provider, modelId, options);
  
  const result = await ai.embedMany({
    model: embeddingModel,
    values: texts,
    maxRetries: options.maxRetries ?? 2,
    abortSignal: options.abortSignal,
    headers: options.headers,
    ...providerDimensionsOption(provider, options.dimensions),
  });
  
  return {
    embeddings: result.embeddings,
    usage: result.usage ? { tokens: result.usage.tokens } : undefined,
    model,
    backend: 'ai-sdk',
  };
}

/** Provider ids this function accepts, after alias folding. Kept as an
 *  explicit list so an unsupported provider still fails with the message it
 *  always did, rather than with whatever `createAISDKProvider` says about a
 *  chat-only package that has no embedding model. */
const AI_SDK_EMBEDDING_PROVIDERS: Record<string, string> = {
  openai: 'openai',
  oai: 'openai',
  google: 'google',
  gemini: 'google',
  cohere: 'cohere',
};

/**
 * Build the AI SDK `providerOptions` fragment that carries a requested
 * embedding dimension, or `{}` when none was requested. Only providers whose
 * models support dimension truncation (OpenAI and Google) receive it; for the
 * rest the request is left off so the provider uses its native size.
 */
function providerDimensionsOption(
  provider: string,
  dimensions?: number
): { providerOptions?: Record<string, Record<string, unknown>> } {
  if (dimensions === undefined) {
    return {};
  }
  switch (AI_SDK_EMBEDDING_PROVIDERS[provider]) {
    case 'openai': return { providerOptions: { openai: { dimensions } } };
    case 'google': return { providerOptions: { google: { outputDimensionality: dimensions } } };
    default: return {};
  }
}

/**
 * Get AI SDK embedding model for a provider.
 *
 * The provider package is obtained through {@link createAISDKProvider} -- the
 * registry `llm/providers/ai-sdk/provider-map.ts` already uses for every CHAT
 * provider -- rather than by naming `@ai-sdk/openai`, `@ai-sdk/google` and
 * `@ai-sdk/cohere` in three literal `import()` calls here.
 *
 * Two reasons, and the second is why it changed:
 *
 *  1. ONE way to load a provider. Chat went through the registry and
 *     embeddings did not, so `registerCustomProvider('openai', ...)` took
 *     effect for a completion and was ignored for an embedding of the same
 *     provider.
 *  2. A literal `import()` is a BUNDLER instruction, not only a runtime one.
 *     esbuild follows it and emits the package as a chunk whether or not any
 *     reachable code path calls it -- so praisonai-mobile's webview bundle
 *     carried 326.7kB of `@ai-sdk/openai` + `@ai-sdk/google` + `@ai-sdk/cohere`
 *     for a phone that never embeds anything, against a 1600kB budget with
 *     23.6kB left. `provider-map.ts` resolves `providerInfo.package`, which a
 *     bundler cannot follow, so the package is loaded by the HOST at runtime --
 *     which is what "optional peer dependency" was supposed to mean.
 *
 * Node behaviour is unchanged: `createAISDKProvider('openai')` imports
 * `@ai-sdk/openai` and calls `createOpenAI({})`, exactly as the three literal
 * branches did. What is genuinely gone is embedding through a BUNDLED AI SDK
 * provider in an environment with no module resolver (a browser with no import
 * map) -- an environment where the CHAT path could never load a provider
 * either, because it has always gone through this same registry.
 */
async function getAISDKEmbeddingModel(
  provider: string,
  modelId: string,
  options: EmbeddingOptions
): Promise<any> {
  const resolved = AI_SDK_EMBEDDING_PROVIDERS[provider.toLowerCase()];
  if (!resolved) {
    throw new Error(
      `Embedding provider '${provider}' not supported via AI SDK. ` +
      `Supported: openai, google, cohere`
    );
  }

  const { createAISDKProvider } = await import('./providers/ai-sdk/provider-map');
  const { baseUrl } = options;
  const apiKey = resolved === 'openai' ? openAIClientKey(options, resolved) : options.apiKey;
  let sdkProvider: any;
  try {
    sdkProvider = await createAISDKProvider(resolved, {
      ...(apiKey ? { apiKey } : {}),
      ...(baseUrl ? { baseURL: baseUrl } : {}),
      ...(options.fetch ? { fetch: options.fetch } : {}),
    });
  } catch (error: unknown) {
    // Preserved verbatim: cohere is the one provider praisonai-ts does not
    // itself depend on, and "not installed" is actionable where the registry's
    // generic MISSING_DEPENDENCY wording was not.
    if (resolved === 'cohere') {
      throw new Error(`Cohere provider not installed. Install with: npm install @ai-sdk/cohere`);
    }
    throw error;
  }

  // `textEmbeddingModel` is the AI SDK's ProviderV2 member; `embedding` is the
  // older per-package alias the branches above used. Try both rather than
  // assume, so a provider shipping only one still works.
  const factory = sdkProvider?.textEmbeddingModel ?? sdkProvider?.embedding;
  if (typeof factory !== 'function') {
    throw new Error(
      `AI SDK provider '${resolved}' exposes no embedding model factory ` +
      `(expected textEmbeddingModel or embedding)`
    );
  }
  return factory.call(sdkProvider, modelId);
}

function createNativeClient(options: EmbeddingOptions, provider: string): OpenAIFetchClient {
  return new OpenAIFetchClient(buildOpenAIClientOptions({
    apiKey: resolveOpenAIApiKey(openAIClientKey(options, provider), options.baseUrl),
    baseURL: options.baseUrl,
  }, { fetch: options.fetch }));
}

/** Send one embeddings request, and again after a passing failure. */
function requestEmbeddings(
  client: OpenAIFetchClient,
  model: string,
  input: string | string[],
  { dimensions, abortSignal: signal, headers, maxRetries }: EmbeddingOptions,
  own: boolean
): Promise<CreateEmbeddingResponse> {
  // Mistral and Voyage have another name for the size, and Voyage refuses the word `float`.
  const body = own ? { model, input, output_dimension: dimensions } : { model, input, encoding_format: 'float', dimensions };
  return withRetries(() => client.post('/embeddings', body, { signal, headers }), { maxRetries, signal });
}

/** OpenAI refuses more in one request; Voyage refuses more than 1,000. */
const MAX_TEXTS_PER_REQUEST = 2048;
const MAX_TEXTS_FOR_OWN_SERVER = 1000;

/** Vendors also limit the tokens of one request (OpenAI: 300,000), which only they can count. */
const isTooManyTokens = (error: any): boolean =>
  [400, 413, 422].includes(error?.status) && /per request|per submitted batch|more batches/i.test(error.message);

/**
 * Embed using native OpenAI client
 */
async function embedWithNative(
  text: string,
  model: string,
  options: EmbeddingOptions,
  own: boolean
): Promise<EmbeddingResult> {
  const { model: modelId, provider } = parseEmbeddingModel(model);
  
  const response = await requestEmbeddings(createNativeClient(options, provider), modelId, text, options, own);
  return {
    embedding: response.data[0].embedding,
    usage: response.usage ? { tokens: response.usage.total_tokens } : undefined,
    model: own ? `${options.provider}/${model}` : model,
    backend: 'native',
  };
}

/**
 * Embed many using native OpenAI client
 */
async function embedManyWithNative(
  texts: string[],
  model: string,
  options: EmbeddingOptions,
  own: boolean
): Promise<EmbeddingBatchResult> {
  const { model: modelId, provider } = parseEmbeddingModel(model);
  
  const client = createNativeClient(options, provider);
  
  const embeddings: number[][] = [];
  let tokens: number | undefined;
  let most = own ? MAX_TEXTS_FOR_OWN_SERVER : MAX_TEXTS_PER_REQUEST;
  for (let from = 0; from < texts.length;) {
    const part = texts.slice(from, from + most);
    let response: CreateEmbeddingResponse;
    try {
      response = await requestEmbeddings(client, modelId, part, options, own);
    } catch (error) {
      if (part.length === 1 || !isTooManyTokens(error)) throw error;
      most = Math.ceil(part.length / 2);
      continue;
    }
    from += part.length;
    // Sort by index to ensure correct order
    embeddings.push(...response.data.sort((a, b) => a.index - b.index).map(d => d.embedding));
    if (response.usage) tokens = (tokens ?? 0) + response.usage.total_tokens;
  }
  
  return {
    embeddings,
    usage: tokens === undefined ? undefined : { tokens },
    model: own ? `${options.provider}/${model}` : model,
    backend: 'native',
  };
}

/**
 * Create an EmbeddingProvider for KnowledgeBase, Memory and Chunking. What the
 * options do not say comes from `setEmbeddingConfig()`, as for `embed()`.
 */
export function createEmbeddingProvider(options: EmbeddingOptions = {}): EmbeddingProvider {
  return {
    async embed(text: string): Promise<number[]> {
      const result = await embed(text, settingsOf(options));
      return result.embedding;
    },
    async embedBatch(texts: string[]): Promise<number[][]> {
      const result = await embedMany(texts, settingsOf(options));
      return result.embeddings;
    },
  };
}

/**
 * Cosine similarity between two vectors
 */
export function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length) {
    throw new Error('Vectors must have the same length');
  }
  
  let dotProduct = 0;
  let normA = 0;
  let normB = 0;
  
  for (let i = 0; i < a.length; i++) {
    dotProduct += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  
  if (normA === 0 || normB === 0) {
    return 0;
  }
  
  return dotProduct / (Math.sqrt(normA) * Math.sqrt(normB));
}

/**
 * Euclidean distance between two vectors
 */
export function euclideanDistance(a: number[], b: number[]): number {
  if (a.length !== b.length) {
    throw new Error('Vectors must have the same length');
  }
  
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const diff = a[i] - b[i];
    sum += diff * diff;
  }
  
  return Math.sqrt(sum);
}

// Re-export types
export type { EmbeddingProvider };
