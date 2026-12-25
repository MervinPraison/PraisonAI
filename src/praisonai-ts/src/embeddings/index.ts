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
 * Set global embedding configuration.
 */
export function setEmbeddingConfig(config: Partial<EmbeddingConfig>): void {
  _globalConfig = { ..._globalConfig, ...config };
}

/** What `setEmbeddingConfig()` was given. @internal */
export function getEmbeddingConfig(): Readonly<EmbeddingConfig> {
  return _globalConfig;
}

/** The settings of one call: its own, else those of `setEmbeddingConfig()`. */
function settingsOf(own: EmbeddingConfig = {}): EmbeddingConfig {
  return { ..._globalConfig, ...Object.fromEntries(Object.entries(own).filter(([, value]) => value !== undefined)) };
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
  const name = (model ?? _globalConfig.model ?? 'text-embedding-3-small').toLowerCase();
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
 * Calculate cosine similarity between two embeddings.
 */
export function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length) {
    throw new Error('Embeddings must have same dimensions');
  }
  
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
