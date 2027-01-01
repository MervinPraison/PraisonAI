/**
 * Embed - AI SDK Wrapper
 * 
 * Provides embed and embedMany functions for text embeddings.
 */

import { loadGoogleProvider, loadOpenAIProvider, requireAISDK } from './load-ai-sdk';
import { embed as embedWithSettings, embedMany as embedManyWithSettings, settingsOf, vendorOf } from '../embeddings';
import { checkModelRequest } from '../model-harness/guard';
import { MissingDependencyError } from '../tools/registry/types';
import { isMissingPackage } from '../utils/optional-import';

export interface EmbedOptions {
  /** Model to use (e.g., 'text-embedding-3-small', 'mistral/mistral-embed'). Default: that of `setEmbeddingConfig()` */
  model?: string;
  /** Text to embed */
  value: string;
  /** Maximum retries */
  maxRetries?: number;
  /** Abort signal */
  abortSignal?: AbortSignal;
  /** Additional headers */
  headers?: Record<string, string>;
}

export interface EmbedResult {
  /** Embedding vector */
  embedding: number[];
  /** Token usage */
  usage: {
    tokens: number;
  };
}

export interface EmbedManyOptions {
  /** Model to use. Default: that of `setEmbeddingConfig()` */
  model?: string;
  /** Texts to embed */
  values: string[];
  /** Maximum retries */
  maxRetries?: number;
  /** Abort signal */
  abortSignal?: AbortSignal;
  /** Additional headers */
  headers?: Record<string, string>;
}

export interface EmbedManyResult {
  /** Embedding vectors */
  embeddings: number[][];
  /** Token usage */
  usage: {
    tokens: number;
  };
}

const LOADERS: Record<string, () => Promise<any>> = { openai: loadOpenAIProvider, google: loadGoogleProvider };

/**
 * The AI SDK's model and resolved settings, for OpenAI and Google with the keys of the environment.
 * Every other vendor, and one with a key, an address or a size of its own, is for `embed()` of the package.
 */
async function resolveAISDKEmbedding(
  options: EmbedOptions | EmbedManyOptions,
  caller: 'aiEmbed' | 'aiEmbedMany',
): Promise<{ sdk: any; model: any; maxRetries?: number } | undefined> {
  const settings = settingsOf({ ...options, headers: undefined });
  const provider = vendorOf(settings) ?? 'openai';
  if (!settings.model || !LOADERS[provider] || settings.apiKey || settings.baseUrl || settings.dimensions || settings.headers || settings.fetch || settings.backend === 'native') return undefined;
  checkModelRequest(settings.model);
  try {
    const sdk = await requireAISDK(caller);
    const model = (await LOADERS[provider]()).embedding(settings.model.replace(/^[^/]*\//, ''));
    return { sdk, model, maxRetries: settings.maxRetries };
  } catch (error: any) {
    // The package's own client has OpenAI's models, and says what to install for the others.
    if (error instanceof MissingDependencyError || isMissingPackage(error, `@ai-sdk/${provider}`)) return undefined;
    throw new Error(`Failed to load embedding provider '${provider}': ${error.message}`);
  }
}

/**
 * Embed a single text using an embedding model.
 * 
 * @example
 * ```typescript
 * const result = await embed({
 *   model: 'text-embedding-3-small',
 *   value: 'Hello, world!'
 * });
 * console.log(result.embedding); // [0.1, 0.2, ...]
 * ```
 */
export async function embed(options: EmbedOptions): Promise<EmbedResult> {
  const resolved = await resolveAISDKEmbedding(options, 'aiEmbed');
  if (!resolved) {
    const { value, ...rest } = options;
    const { embedding, usage } = await embedWithSettings(value, rest);
    return { embedding, usage: { tokens: usage?.tokens ?? 0 } };
  }

  const result = await resolved.sdk.embed({
    model: resolved.model,
    value: options.value,
    maxRetries: resolved.maxRetries,
    abortSignal: options.abortSignal,
    headers: options.headers,
  });

  return {
    embedding: result.embedding,
    usage: result.usage || { tokens: 0 },
  };
}

/**
 * Embed multiple texts using an embedding model.
 * 
 * @example
 * ```typescript
 * const result = await embedMany({
 *   model: 'text-embedding-3-small',
 *   values: ['Hello', 'World']
 * });
 * console.log(result.embeddings); // [[0.1, ...], [0.2, ...]]
 * ```
 */
export async function embedMany(options: EmbedManyOptions): Promise<EmbedManyResult> {
  const resolved = await resolveAISDKEmbedding(options, 'aiEmbedMany');
  if (!resolved) {
    const { values, ...rest } = options;
    const { embeddings, usage } = await embedManyWithSettings(values, rest);
    return { embeddings, usage: usage ?? { tokens: 0 } };
  }

  const result = await resolved.sdk.embedMany({
    model: resolved.model,
    values: options.values,
    maxRetries: resolved.maxRetries,
    abortSignal: options.abortSignal,
    headers: options.headers,
  });

  return {
    embeddings: result.embeddings,
    usage: result.usage || { tokens: 0 },
  };
}
