/**
 * EmbeddingAgent - Text embedding generation agent
 * 
 * Python parity with praisonaiagents/agent/embedding_agent.py
 * Generates embeddings for text using embedding models.
 */

import { getEmbeddingConfig } from '../embeddings';
import { connectionOf, getEnv } from '../llm/openaiClientOptions';
import type { EmbeddingOptions } from '../llm/embeddings';
import { setHidden } from '../utils/hidden';

// ============================================================================
// Configuration Types
// ============================================================================

/**
 * Configuration for Embedding settings.
 */
export interface EmbeddingConfig {
  /** Embedding model to use, when the agent names none */
  model?: string;
  /** Dimensions for the embedding */
  dimensions?: number;
  /** Most texts in one request (default: as many as the vendor takes) */
  batchSize?: number;
  /** Seconds after which a call gives up, retries included (default: no limit) */
  timeout?: number;
  /** The same as `baseUrl` of the agent */
  apiBase?: string;
  /** The same as `apiKey` of the agent */
  apiKey?: string;
}

/**
 * Result of embedding generation.
 */
export interface EmbeddingResult {
  /** The embedding vector */
  embedding: number[];
  /** Model used */
  model: string;
  /** Token usage */
  usage?: {
    promptTokens: number;
    totalTokens: number;
  };
}

/**
 * Result of batch embedding generation.
 */
export interface BatchEmbeddingResult {
  /** Array of embeddings */
  embeddings: number[][];
  /** Model used */
  model: string;
  /** Total token usage */
  usage?: {
    promptTokens: number;
    totalTokens: number;
  };
}

/** One result of `findMostSimilar()`. */
export interface SimilarText {
  text: string;
  similarity: number;
  /** Its place in the list of candidates */
  index: number;
}

/**
 * Configuration for creating an EmbeddingAgent.
 */
export interface EmbeddingAgentConfig {
  /** Agent name */
  name?: string;
  /** Embedding model. Default: that of `setEmbeddingConfig()`, PRAISONAI_EMBEDDING_MODEL, OPENAI_EMBEDDING_MODEL, then `text-embedding-3-small` */
  llm?: string;
  /** Alias for llm */
  model?: string;
  /** Default: the environment variable of the vendor */
  apiKey?: string;
  /** Address of the embedding API */
  baseUrl?: string;
  /** Embedding configuration */
  embedding?: boolean | EmbeddingConfig;
  /** Enable verbose output */
  verbose?: boolean;
}

// ============================================================================
// EmbeddingAgent Class
// ============================================================================

/**
 * Agent for generating text embeddings.
 * 
 * @example
 * ```typescript
 * import { EmbeddingAgent } from 'praisonai';
 * 
 * const agent = new EmbeddingAgent({});
 * 
 * // Generate embedding for text
 * const result = await agent.embed('Hello, world!');
 * console.log(result.embedding.length); // 1536
 * 
 * // Generate embeddings for multiple texts
 * const results = await agent.embedMany(['Hello', 'World']);
 * ```
 */
export class EmbeddingAgent {
  static readonly DEFAULT_MODEL = 'text-embedding-3-small';

  readonly name: string;
  private readonly model?: string;
  private readonly verbose: boolean;
  private readonly embeddingConfig!: EmbeddingConfig;

  constructor(config: EmbeddingAgentConfig = {}) {
    const embedding = typeof config.embedding === 'object' ? config.embedding : {};
    this.name = config.name || 'EmbeddingAgent';
    this.model = config.llm || config.model || embedding.model;
    this.verbose = config.verbose ?? true;
    const { batchSize } = embedding;
    if (batchSize !== undefined && !(Number.isInteger(batchSize) && batchSize > 0)) {
      throw new TypeError(`EmbeddingAgent: batchSize must be a whole number above 0, not ${batchSize}.`);
    }
    const own = connectionOf(config);
    const more = connectionOf(embedding);
    // It may hold a key.
    setHidden(this, {
      embeddingConfig: { ...embedding, apiKey: own.apiKey ?? more.apiKey, apiBase: own.baseURL ?? more.baseURL },
    });
  }

  /**
   * What is sent on to the embedding provider: only what was asked for, so a
   * default model keeps its native size and the provider is not given a value
   * it may reject.
   */
  private embedOptions(own: EmbeddingOptions): EmbeddingOptions {
    const { dimensions, apiKey, apiBase, timeout } = this.embeddingConfig;
    const signals = [own.abortSignal, timeout ? AbortSignal.timeout(timeout * 1000) : undefined].filter((each) => each !== undefined);
    return {
      ...(this.model || own.model ? { model: this.model } : this.sharedSettings(Boolean(apiKey || apiBase || own.apiKey || own.baseUrl))),
      ...(dimensions === undefined ? {} : { dimensions }),
      ...(apiKey ? { apiKey } : {}),
      ...(apiBase ? { baseUrl: apiBase } : {}),
      ...own,
      ...(signals.length > 0 ? { abortSignal: signals.length > 1 ? AbortSignal.any(signals) : signals[0] } : {}),
    };
  }

  /**
   * The model of `setEmbeddingConfig()`, for an agent that names none, so that its vectors
   * match those of `embed()`. A key and an address belong together: with one of its own, the
   * agent does not get the other from there.
   */
  private sharedSettings(ownConnection: boolean): EmbeddingOptions {
    const { apiKey, baseUrl, headers, ...shared } = getEmbeddingConfig();
    // A provider without a model has a default of its own.
    const model = shared.model || (shared.provider ? undefined
      : getEnv('PRAISONAI_EMBEDDING_MODEL') || getEnv('OPENAI_EMBEDDING_MODEL') || EmbeddingAgent.DEFAULT_MODEL);
    return { ...shared, model, ...(ownConnection ? {} : { apiKey, baseUrl, headers }) };
  }

  private log(message: string): void {
    if (this.verbose) {
      console.log(message);
    }
  }

  /**
   * Generate embedding for a single text.
   * 
   * @param text - Text to embed
   * @param options - Another model, size, key and so on for this call
   * @returns EmbeddingResult with the embedding vector
   */
  async embed(text: string, options: EmbeddingOptions = {}): Promise<EmbeddingResult> {
    this.log(`Generating embedding for text (${text.length} chars)...`);

    // Delegates to the real network-backed embedder. This previously returned `Math.random()` vectors tagged
    // with the configured model name, so every similarity score computed from
    // them was noise that looked like a successful result. There is no random
    // fallback: if the provider cannot be reached the error propagates.
    const { embed: embedAsync } = await import('../llm/embeddings');
    const sent = this.embedOptions(options);
    const result = await embedAsync(text, sent);

    return {
      embedding: result.embedding,
      model: sent.model ?? result.model!,
      usage: result.usage
        ? { promptTokens: result.usage.tokens, totalTokens: result.usage.tokens }
        : undefined,
    };
  }

  /**
   * Generate embeddings for multiple texts.
   * 
   * @param texts - Array of texts to embed
   * @param options - Another model, size, key and so on for this call
   * @returns BatchEmbeddingResult with all embeddings
   */
  async embedMany(texts: string[], options: EmbeddingOptions = {}): Promise<BatchEmbeddingResult> {
    this.log(`Generating embeddings for ${texts.length} texts...`);

    // One batched provider call rather than N sequential ones. Same honesty
    // rule as embed(): a provider failure throws, it never degrades to noise.
    const { embedMany: embedManyAsync } = await import('../llm/embeddings');
    const sent = this.embedOptions(options);
    const size = this.embeddingConfig.batchSize ?? Math.max(texts.length, 1);
    const embeddings: number[][] = [];
    let tokens: number | undefined;
    let { model } = sent;
    for (let from = 0; from < texts.length; from += size) {
      const result = await embedManyAsync(texts.slice(from, from + size), sent);
      embeddings.push(...result.embeddings);
      model ??= result.model;
      if (result.usage) tokens = (tokens ?? 0) + result.usage.tokens;
    }

    return {
      embeddings,
      model: model!,
      usage: tokens === undefined ? undefined : { promptTokens: tokens, totalTokens: tokens },
    };
  }

  /** The same as `embedMany()`, but only the vectors. */
  async embedBatch(texts: string[], options?: EmbeddingOptions): Promise<number[][]> {
    return (await this.embedMany(texts, options)).embeddings;
  }

  /** How close two texts are in meaning: 1 for the same, around 0 for nothing in common. */
  async similarity(text1: string, text2: string, options?: EmbeddingOptions): Promise<number> {
    const [a, b] = await this.embedBatch([text1, text2], options);
    return this.cosineSimilarity(a, b);
  }

  /** The same as `embed()`, under Python's name. */
  aembed(text: string, options?: EmbeddingOptions): Promise<EmbeddingResult> {
    return this.embed(text, options);
  }

  /** The same as `embedBatch()`, under Python's name. */
  aembedBatch(texts: string[], options?: EmbeddingOptions): Promise<number[][]> {
    return this.embedBatch(texts, options);
  }

  /** The same as `similarity()`, under Python's name. */
  asimilarity(text1: string, text2: string, options?: EmbeddingOptions): Promise<number> {
    return this.similarity(text1, text2, options);
  }

  /**
   * Calculate cosine similarity between two embeddings.
   */
  cosineSimilarity(a: number[], b: number[]): number {
    if (a.length !== b.length) {
      throw new Error('Embeddings must have the same dimensions');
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
   * Find the most similar text from a list, or with `topK` the closest ones, best first.
   */
  findMostSimilar(query: string, candidates: string[]): Promise<SimilarText>;
  findMostSimilar(query: string, candidates: string[], topK: number, options?: EmbeddingOptions): Promise<SimilarText[]>;
  async findMostSimilar(query: string, candidates: string[], topK?: number, options?: EmbeddingOptions): Promise<SimilarText | SimilarText[]> {
    if (candidates.length === 0) {
      if (topK !== undefined) return [];
      throw new Error('findMostSimilar: there are no candidates to compare with.');
    }
    const [wanted, ...vectors] = await this.embedBatch([query, ...candidates], options);
    const ranked = vectors
      .map((vector, index) => ({ text: candidates[index], similarity: this.cosineSimilarity(wanted, vector), index }))
      .sort((a, b) => b.similarity - a.similarity);
    return topK === undefined ? ranked[0] : ranked.slice(0, topK);
  }
}

// ============================================================================
// Factory Function
// ============================================================================

/**
 * Create an EmbeddingAgent instance.
 */
export function createEmbeddingAgent(config: EmbeddingAgentConfig = {}): EmbeddingAgent {
  return new EmbeddingAgent(config);
}
