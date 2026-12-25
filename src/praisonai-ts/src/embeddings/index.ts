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

import type { EmbeddingOptions } from '../llm/embeddings';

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

/**
 * Get embedding dimensions for a model.
 * Python parity: praisonaiagents/knowledge
 */
export function getDimensions(model?: string): number {
  const modelName = model ?? _globalConfig.model ?? 'text-embedding-3-small';
  
  const dimensionMap: Record<string, number> = {
    'text-embedding-3-small': 1536,
    'text-embedding-3-large': 3072,
    'text-embedding-ada-002': 1536,
    'embed-english-v3.0': 1024,
    'embed-multilingual-v3.0': 1024,
  };
  
  return dimensionMap[modelName] ?? _globalConfig.dimensions ?? 1536;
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
  const cfg = { ..._globalConfig, ...config };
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
  const cfg = { ..._globalConfig, ...config };
  const { embedMany, getDefaultEmbeddingModel } = await import('../llm/embeddings');
  const { embeddings: vectors, usage } = await embedMany(texts, cfg);
  return {
    embeddings: vectors,
    model: cfg.model ?? getDefaultEmbeddingModel(cfg.provider, cfg.apiKey),
    dimensions: vectors[0]?.length ?? getDimensions(cfg.model),
    usage: toUsage(usage),
  };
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
