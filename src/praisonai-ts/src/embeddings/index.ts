/**
 * Embeddings Module for PraisonAI TypeScript SDK
 * 
 * Python parity with praisonaiagents embedding functions
 * 
 * Provides:
 * - Embedding generation functions
 * - Async embedding variants
 * - Embedding result types
 */

import type { EmbeddingBatchResult, EmbeddingOptions } from '../llm/embeddings';
import { connectionOf, getEnv, isOpenAIHost } from '../llm/openaiClientOptions';
import { isLocalServerProvider, resolveLocalServer } from '../llm/local-server';
import { warnUnknownFields } from '../utils/parity-notice';

// ============================================================================
// Embedding Result Types
// ============================================================================

/**
 * Embedding result.
 * Python parity: praisonaiagents/knowledge
 */
export interface EmbeddingResult {
  embedding: number[];
  model: string;
  dimensions: number;
  usage?: {
    tokens?: number;
    promptTokens: number;
    totalTokens: number;
  };
}

/**
 * Batch embedding result.
 */
export interface BatchEmbeddingResult {
  embeddings: number[][];
  model: string;
  dimensions: number;
  usage?: {
    tokens?: number;
    promptTokens: number;
    totalTokens: number;
  };
}

// ============================================================================
// Embedding Configuration
// ============================================================================

/**
 * Embedding configuration.
 */
export interface EmbeddingConfig extends EmbeddingOptions {
  apiKey?: string;
  baseUrl?: string;
}

let _globalConfig: EmbeddingConfig = {};

/**
 * Set global embedding configuration: for everything that embeds and is not told otherwise.
 * A key, an address and dimensions are only for the vendor they were set with.
 */
export function setEmbeddingConfig(config: Partial<EmbeddingConfig>): void {
  _globalConfig = { ..._globalConfig, ...oneSpelling(config) };
}

/** What `setEmbeddingConfig()` was given. @internal */
export function getEmbeddingConfig(): Readonly<EmbeddingConfig> {
  return _globalConfig;
}

const OTHER_SPELLINGS = ['api_key', 'baseURL', 'base_url', 'apiBase', 'api_base', 'embeddingDims', 'embedding_dims'];

/** The same options with the key as `apiKey`, the address as `baseUrl` and the size as `dimensions`. @internal */
export function oneSpelling(options: object): EmbeddingOptions {
  const given = options as Record<string, any>;
  const named = OTHER_SPELLINGS.filter((name) => name in given);
  if (named.length === 0) return given;
  const { apiKey, baseURL } = connectionOf(given);
  const dimensions = given.dimensions ?? given.embeddingDims ?? given.embedding_dims;
  const rest = Object.fromEntries(Object.entries(given).filter(([name]) => !named.includes(name)));
  return {
    ...rest,
    ...(named.includes('api_key') ? { apiKey } : {}),
    ...(named.some((name) => /base/i.test(name)) ? { baseUrl: baseURL } : {}),
    ...(named.some((name) => /dims/i.test(name)) ? { dimensions } : {}),
  };
}

/** Whether a call without another address goes to OpenAI itself, and not to a server that `OPENAI_BASE_URL` names. @internal */
export function goesToOpenAI(baseUrl?: string): boolean {
  return isOpenAIHost(baseUrl || getEnv('OPENAI_BASE_URL')?.trim() || 'https://api.openai.com/v1');
}

/** What each vendor is asked for when nothing names a model. @internal */
export const DEFAULT_EMBEDDING_MODELS: Record<string, string> = {
  openai: 'text-embedding-3-small',
  anthropic: 'voyage-3', // Anthropic uses Voyage for embeddings
  google: 'gemini-embedding-2',
  cohere: 'embed-english-v3.0',
  mistral: 'mistral-embed',
  voyage: 'voyage-4',
};

const VENDOR_ALIASES: Record<string, string> = { oai: 'openai', gemini: 'google' };

/**
 * Whose model this is, as far as its prefix, the provider or a well-known name says it.
 * On a server of your own a name of Google or Mistral says nothing: it may have that model.
 * @internal
 */
export function vendorOf({ model = '', provider, baseUrl }: EmbeddingOptions): string | undefined {
  const named = (model.includes('/') ? model.split('/')[0] : provider)?.toLowerCase();
  if (named) return VENDOR_ALIASES[named] ?? named;
  if (model.startsWith('voyage-')) return 'voyage';
  if (model.startsWith('embed-')) return 'cohere';
  const vendor = /^(mistral|codestral)-embed/.test(model) ? 'mistral' : /^(gemini-embedding|text-embedding-00[45])/.test(model) ? 'google' : undefined;
  if (vendor) return goesToOpenAI(baseUrl) ? vendor : undefined;
  return /^(text-embedding-|ada)/.test(model) ? 'openai' : undefined;
}

/**
 * The options of a call over the settings it starts from. When the call names another
 * vendor, the model, dimensions, key and address of those settings are not for it. An
 * address of your own in OpenAI's format stays, with its key: it can serve any model.
 * @internal
 */
export function mergeSettings(shared: EmbeddingOptions, given: EmbeddingOptions = {}): EmbeddingOptions {
  const own: EmbeddingOptions = Object.fromEntries(Object.entries(oneSpelling(given)).filter(([, value]) => value !== undefined));
  const { model, provider, dimensions, apiKey, baseUrl, headers, ...rest } = shared;
  const connection = own.baseUrl && baseUrl && own.baseUrl !== baseUrl ? {} : { apiKey, baseUrl, headers };
  const before = vendorOf(shared) ?? 'openai';
  const now = own.model || own.provider
    ? vendorOf({ ...own, baseUrl: own.baseUrl ?? baseUrl }) ?? vendorOf({ provider }) ?? 'openai'
    : before;
  if (now === before) return { ...rest, model, provider, dimensions, ...connection, ...own };
  const ownServer = baseUrl && !isOpenAIHost(baseUrl) && !['google', 'cohere'].includes(before);
  return { ...rest, ...(ownServer && !own.provider && !own.baseUrl ? { provider, ...connection } : {}), ...own };
}

/** The settings of one call: its own, else those of `setEmbeddingConfig()`. @internal */
export function settingsOf(own?: EmbeddingOptions): EmbeddingConfig {
  return mergeSettings(_globalConfig, own);
}

/**
 * Shared embedding settings for an agent that named no model of its own:
 * `setEmbeddingConfig()`, then `PRAISONAI_EMBEDDING_MODEL`, `OPENAI_EMBEDDING_MODEL`,
 * and `fallback`. When the agent has its own connection (`apiKey`/`baseUrl`),
 * global connection credentials are omitted so they are not mixed.
 * @internal
 */
export function sharedEmbeddingSettings(
  ownConnection: boolean,
  fallback: string = DEFAULT_EMBEDDING_MODELS.openai,
): EmbeddingOptions {
  const { apiKey, baseUrl, headers, ...shared } = _globalConfig;
  const model = shared.model || (shared.provider ? undefined
    : getEnv('PRAISONAI_EMBEDDING_MODEL') || getEnv('OPENAI_EMBEDDING_MODEL') || fallback);
  return { ...shared, model, ...(ownConnection ? {} : { apiKey, baseUrl, headers }) };
}

/**
 * The settings of `agent.embed()`. A key or an address of `setEmbeddingConfig()` comes first. Else those
 * of the agent serve the models of its own provider, and an address of its own in OpenAI's format also
 * the names that say nothing. A Claude key is not for Voyage.
 * @internal
 */
export function settingsOfAgent(agent: EmbeddingOptions & { provider: string }, own?: EmbeddingOptions): EmbeddingConfig {
  const settings = settingsOf(own);
  const provider = vendorOf({ provider: agent.provider })!;
  if (settings.apiKey !== undefined || settings.baseUrl || settings.headers || provider === 'anthropic') return settings;
  const address = provider === 'openai' ? agent.baseUrl : undefined;
  const wanted = vendorOf({ ...settings, baseUrl: address }) ?? 'openai';
  const unknown = !(wanted in DEFAULT_EMBEDDING_MODELS) && !isLocalServerProvider(wanted);
  return wanted === provider || (address && unknown) ? { ...settings, ...agent, provider } : settings;
}

const EMBEDDER_FIELDS = ['model', 'dimensions', 'apiKey', 'baseUrl', 'headers', 'maxRetries', 'backend'];

/** The options in an `embedder` setting: a provider, or Python's block `{ provider, config }`. @internal */
export function embedderOptions(embedder: unknown): EmbeddingOptions {
  const { provider, config } = (typeof embedder === 'string' ? { provider: embedder } : embedder ?? {}) as { provider?: string; config?: Record<string, any> };
  const { openai_base_url, ollama_base_url, ...settings } = config ?? {};
  const options = oneSpelling(settings);
  warnUnknownFields('embedder config', options as Record<string, unknown>, EMBEDDER_FIELDS);
  const own = { ...options, provider, baseUrl: options.baseUrl ?? openai_base_url ?? ollama_base_url };
  const local = provider?.toLowerCase();
  // A model on this computer stays here, also when OPENAI_BASE_URL names another server.
  if (local && isLocalServerProvider(local)) own.baseUrl ??= settingsOf(own).baseUrl ?? resolveLocalServer(local).baseURL;
  return own;
}

/** Python's table (`embedding/dimensions.py`), and the default models of Google, Voyage and Mistral. */
const MODEL_DIMENSIONS: Record<string, number> = {
  'text-embedding-3-small': 1536,
  'text-embedding-3-large': 3072,
  'text-embedding-ada-002': 1536,
  'text-embedding-002': 1536,
  'embed-english-v3.0': 1024,
  'embed-multilingual-v3.0': 1024,
  'embed-english-light-v3.0': 384,
  'embed-multilingual-light-v3.0': 384,
  'gemini-embedding': 3072,
  'text-embedding-004': 768,
  'voyage-3-lite': 512,
  'voyage-3': 1024,
  'voyage-4': 1024,
  'voyage-code-3': 1024,
  'mistral-embed': 1024,
  'codestral-embed': 1536,
  'jina-embeddings-v3': 1024,
  'jina-embeddings-v2-base-en': 768,
  'nomic-embed-text': 768,
  'bge-m3': 1024,
  'bge-large': 1024,
  'bge-base': 768,
  'bge-small': 384,
  'snowflake-arctic-embed': 1024,
  'granite-embedding': 384,
  'paraphrase-multilingual': 768,
  'qwen3-embedding': 1024,
  'mxbai-embed-large': 1024,
  'all-minilm': 384,
  'all-mpnet-base-v2': 768,
};

/**
 * How many numbers a vector of this model has, from a table: "mistral/mistral-embed" and
 * "nomic-embed-text:v1.5" are found too. For a model that is not in it: the `dimensions` of
 * `setEmbeddingConfig()`, else 1536. The `dimensions` of an `embed()` result are always right.
 * Python parity: praisonaiagents/embedding/dimensions.py
 */
export function getDimensions(model?: string): number {
  const name = (model ?? _globalConfig.model ?? DEFAULT_EMBEDDING_MODELS[vendorOf(_globalConfig) ?? 'openai'] ?? DEFAULT_EMBEDDING_MODELS.openai).toLowerCase();
  // The longest name that fits, so that "voyage-3-lite" is not taken for "voyage-3".
  const [known] = Object.keys(MODEL_DIMENSIONS).filter((each) => name.includes(each)).sort((a, b) => b.length - a.length);
  return MODEL_DIMENSIONS[known] ?? _globalConfig.dimensions ?? 1536;
}

// ============================================================================
// Embedding Functions
// ============================================================================

/** Token counts in both spellings; an embedding request has no output tokens. */
function toUsage(usage?: { tokens: number }): EmbeddingResult['usage'] {
  return usage && { tokens: usage.tokens, promptTokens: usage.tokens, totalTokens: usage.tokens };
}

/**
 * Generate embedding for a single text.
 *
 * Delegates to the network-backed embedder in `../llm/embeddings` (OpenAI,
 * Mistral and Voyage with the built-in client, others with the AI SDK), loaded on first use. The returned
 * `dimensions` is the real vector length, not a lookup.
 *
 * Python parity: praisonaiagents/knowledge
 */
export async function aembed(text: string, config?: EmbeddingConfig): Promise<EmbeddingResult> {
  const cfg = settingsOf(config);
  const { embed: embedAsync, getDefaultEmbeddingModel } = await import('../llm/embeddings');
  const { embedding, usage } = await embedAsync(text, cfg);
  return {
    embedding,
    model: cfg.model ?? getDefaultEmbeddingModel(cfg.provider, cfg.apiKey),
    dimensions: embedding.length,
    usage: toUsage(usage),
  };
}

/**
 * Alias for aembed.
 * Python parity: praisonaiagents/knowledge
 */
export async function aembedding(text: string, config?: EmbeddingConfig): Promise<EmbeddingResult> {
  return aembed(text, config);
}

/**
 * Generate embeddings for multiple texts in one request.
 *
 * Python parity: praisonaiagents/knowledge
 */
export async function aembeddings(texts: string[], config?: EmbeddingConfig): Promise<BatchEmbeddingResult> {
  const cfg = settingsOf(config);
  const { embedMany, getDefaultEmbeddingModel } = await import('../llm/embeddings');
  const { embeddings: vectors, usage } = await embedMany(texts, cfg);
  return {
    embeddings: vectors,
    model: cfg.model ?? getDefaultEmbeddingModel(cfg.provider, cfg.apiKey),
    dimensions: vectors[0]?.length ?? getDimensions(cfg.model),
    usage: toUsage(usage),
  };
}

/** Generate embeddings for multiple texts, with the settings of `setEmbeddingConfig()` like `embed()`. */
export async function embedMany(texts: string[], options?: EmbeddingOptions): Promise<EmbeddingBatchResult> {
  return (await import('../llm/embeddings')).embedMany(texts, settingsOf(options));
}

/** Same as aembed(): an embedding needs the network, so this returns a promise too. */
export const embed = aembed;

/** Alias for embed. */
export const embedding = aembedding;

/** Same as aembeddings(). */
export const embeddings = aembeddings;

// ============================================================================
// Utility Functions
// ============================================================================

/**
 * Cosine similarity between two vectors; returns 0 on length mismatch or zero-norm vectors.
 * @internal
 */
export function cosineSimilaritySafe(a: number[], b: number[]): number {
  if (a.length !== b.length) return 0;

  let dotProduct = 0;
  let normA = 0;
  let normB = 0;

  for (let i = 0; i < a.length; i++) {
    dotProduct += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }

  return normA === 0 || normB === 0 ? 0 : dotProduct / (Math.sqrt(normA) * Math.sqrt(normB));
}

/**
 * Calculate cosine similarity between two embeddings.
 */
export function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length) {
    throw new Error('Embeddings must have same dimensions');
  }
  return cosineSimilaritySafe(a, b);
}

/**
 * Calculate euclidean distance between two embeddings.
 */
export function euclideanDistance(a: number[], b: number[]): number {
  if (a.length !== b.length) {
    throw new Error('Embeddings must have same dimensions');
  }
  
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const diff = a[i] - b[i];
    sum += diff * diff;
  }
  
  return Math.sqrt(sum);
}

/**
 * Normalize an embedding vector.
 */
export function normalizeEmbedding(embedding: number[]): number[] {
  const norm = Math.sqrt(embedding.reduce((sum, val) => sum + val * val, 0));
  return norm === 0 ? [...embedding] : embedding.map(val => val / norm);
}
