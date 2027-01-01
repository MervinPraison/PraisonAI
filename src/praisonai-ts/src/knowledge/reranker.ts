/**
 * Reranker - Rerank search results for improved relevance
 * Inspired by mastra's rerank module
 */

import { cosineSimilarity } from '../search/entries';
import { createKeywordSearch } from '../search/keyword';
import { connectionOf } from '../llm/openaiClientOptions';
import { setHidden } from '../utils/hidden';

export interface RerankResult {
  id: string;
  score: number;
  content: string;
  metadata?: Record<string, any>;
  originalRank: number;
  newRank: number;
}

export interface RerankConfig {
  model?: string;
  topK?: number;
  threshold?: number;
  /** Cancels the requests. */
  signal?: AbortSignal;
}

/**
 * Abstract base class for rerankers
 */
export abstract class BaseReranker {
  readonly name: string;

  constructor(name: string) {
    this.name = name;
  }

  abstract rerank(
    query: string,
    documents: Array<{ id: string; content: string; metadata?: Record<string, any> }>,
    config?: RerankConfig
  ): Promise<RerankResult[]>;
}

/** Whether there are no documents to rank or `config` asks for no results, so no reranker need do any work. */
const nothingToRank = (documents: readonly unknown[], config?: RerankConfig) =>
  documents.length === 0 || (config?.topK !== undefined && config.topK <= 0);

/** The results for these scores: best first, those below the threshold left out, `topK` at most. */
function ranked(
  documents: Array<{ id: string; content: string; metadata?: Record<string, any> }>,
  scores: Array<{ index: number; score: number }>,
  config?: RerankConfig
): RerankResult[] {
  const threshold = config?.threshold || 0;
  const topK = Math.max(0, config?.topK ?? documents.length);

  return scores
    .sort((a, b) => b.score - a.score)
    .filter(s => s.score >= threshold)
    .slice(0, topK)
    .map((s, newRank) => ({
      id: documents[s.index].id,
      score: s.score,
      content: documents[s.index].content,
      metadata: documents[s.index].metadata,
      originalRank: s.index,
      newRank
    }));
}

/**
 * Cohere Reranker - Uses Cohere's rerank API
 */
export class CohereReranker extends BaseReranker {
  private apiKey!: string;
  private model: string;

  constructor(config: { apiKey?: string; model?: string } = {}) {
    super('CohereReranker');
    setHidden(this, { apiKey: config.apiKey || process.env.COHERE_API_KEY || '' });
    this.model = config.model || 'rerank-english-v3.0';
  }

  async rerank(
    query: string,
    documents: Array<{ id: string; content: string; metadata?: Record<string, any> }>,
    config?: RerankConfig
  ): Promise<RerankResult[]> {
    if (nothingToRank(documents, config)) return [];
    if (!this.apiKey) {
      throw new Error('Cohere API key required for reranking');
    }

    const response = await fetch('https://api.cohere.ai/v1/rerank', {
      method: 'POST',
      headers: {
        'Authorization': `Bearer ${this.apiKey}`,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
        model: config?.model || this.model,
        query,
        documents: documents.map(d => d.content),
        top_n: config?.topK ?? documents.length,
        return_documents: true
      }),
      signal: config?.signal,
    });

    if (!response.ok) {
      const error = await response.text();
      throw new Error(`Cohere rerank error: ${response.status} - ${error}`);
    }

    const data = await response.json();
    const scores = (data.results || []).map((r: any) => ({ index: r.index, score: r.relevance_score }));
    return ranked(documents, scores, config);
  }
}

/**
 * Cross-Encoder Reranker - Uses sentence similarity for reranking
 * This is a simple implementation using cosine similarity
 */
export class CrossEncoderReranker extends BaseReranker {
  private embedFn?: (texts: string[]) => Promise<number[][]>;

  constructor(config: { embedFn?: (texts: string[]) => Promise<number[][]> } = {}) {
    super('CrossEncoderReranker');
    this.embedFn = config.embedFn;
  }

  async rerank(
    query: string,
    documents: Array<{ id: string; content: string; metadata?: Record<string, any> }>,
    config?: RerankConfig
  ): Promise<RerankResult[]> {
    if (nothingToRank(documents, config)) return [];
    if (!this.embedFn) {
      // Fallback to simple keyword matching
      return this.keywordRerank(query, documents, config);
    }

    // Get embeddings for query and all documents
    const texts = [query, ...documents.map(d => d.content)];
    const embeddings = await this.embedFn(texts);
    
    const queryEmbedding = embeddings[0];
    const docEmbeddings = embeddings.slice(1);

    // Calculate similarity scores
    const scores = docEmbeddings.map((docEmb, i) => ({
      index: i,
      score: cosineSimilarity(queryEmbedding, docEmb)
    }));

    return ranked(documents, scores, config);
  }

  private keywordRerank(
    query: string,
    documents: Array<{ id: string; content: string; metadata?: Record<string, any> }>,
    config?: RerankConfig
  ): RerankResult[] {
    // By position, not by id: ids may repeat. A document that does not match keeps its place at the end.
    const items = documents.map((doc, i) => ({ id: String(i), content: doc.content, index: i }));
    const found = new Map(createKeywordSearch<(typeof items)[number]>().search(items, query, items.length)
      .map((hit) => [hit.item.index, hit.score]));
    const scores = documents.map((_, i) => ({ index: i, score: found.get(i) ?? 0 }));

    return ranked(documents, scores, config);
  }

}

type GenerateFn = (prompt: string, signal?: AbortSignal) => Promise<string>;

/**
 * LLM Reranker - Uses an LLM to score relevance
 */
export class LLMReranker extends BaseReranker {
  private generateFn: GenerateFn;

  constructor(config: { generateFn: GenerateFn }) {
    super('LLMReranker');
    this.generateFn = config.generateFn;
  }

  async rerank(
    query: string,
    documents: Array<{ id: string; content: string; metadata?: Record<string, any> }>,
    config?: RerankConfig
  ): Promise<RerankResult[]> {
    if (nothingToRank(documents, config)) return [];
    const scores: Array<{ index: number; score: number }> = [];

    // Score each document
    for (let i = 0; i < documents.length; i++) {
      const doc = documents[i];
      const prompt = `Rate the relevance of the following document to the query on a scale of 0 to 10.
Query: ${query}
Document: ${doc.content.slice(0, 500)}

Respond with only a number between 0 and 10.`;

      // A failed call is thrown: as a score of 0 it would look like a text that does not fit.
      const response = await this.generateFn(prompt, config?.signal);
      const score = parseFloat(response.trim()) / 10;
      scores.push({ index: i, score: isNaN(score) ? 0 : Math.min(1, Math.max(0, score)) });
    }

    return ranked(documents, scores, config);
  }
}

/** Who ranks with this model, when no provider is named: Cohere's have "rerank" in front, any other chat model scores each text. */
function providerOf(model: string | undefined): string {
  if (!model) return 'simple';
  const [prefix] = model.split('/');
  if (['cohere', 'llm', 'simple'].includes(prefix)) return prefix;
  if (/^rerank-/.test(model)) return 'cohere';
  return /rerank|cross-encoder/i.test(model) ? model : 'llm';
}

/**
 * The reranker that a Python `reranker` block names: `{ provider: "cohere", config: { model } }`,
 * or "llm" with a model of yours. Without a provider the name of the model says it: "cohere/rerank-v3.5",
 * "gpt-6-luna". Without either: by the words of the query, no service needed. A chat model is asked with
 * `api_key` and `base_url` of `config`, else through `ask` (an agent passes its own), else as the environment says.
 */
export function createReranker(
  settings: { provider?: string; config?: Record<string, any> } = {}, ask?: (prompt: string, model?: string, signal?: AbortSignal) => Promise<string>,
): BaseReranker {
  const { model: named, api_key: apiKey } = settings.config ?? {};
  const provider = settings.provider ?? providerOf(named);
  const model = named === provider ? undefined : named?.startsWith(`${provider}/`) ? named.slice(provider.length + 1) : named;
  switch (provider) {
    case 'simple':
      return new CrossEncoderReranker();
    case 'cohere':
      return new CohereReranker({ apiKey, model });
    case 'llm':
      return new LLMReranker({
        generateFn: async (prompt, signal) => {
          const { apiKey, baseURL } = connectionOf(settings.config ?? {});
          if (ask && !apiKey && !baseURL) return ask(prompt, model, signal);
          const { providerFor } = await import('../llm/backend-resolver');
          const { parseModelString } = await import('../llm/model-string');
          const { resolveDefaultModel } = await import('../llm/default-model');
          const name = model ?? resolveDefaultModel();
          // Claude and Gemini keep their own protocol at an address of yours.
          const asked = baseURL && !name.includes('/') ? `${parseModelString(name, baseURL).providerId}/${name}` : name;
          return (await (await providerFor(asked, { apiKey, baseURL })).generateText({ messages: [{ role: 'user', content: prompt }], signal })).text;
        },
      });
    default:
      throw new Error(`Unknown reranker "${provider}". Use "cohere", "llm" or "simple", a chat model, or pass a reranker object.`);
  }
}

// Factory functions
export function createCohereReranker(config?: { apiKey?: string; model?: string }): CohereReranker {
  return new CohereReranker(config);
}

export function createCrossEncoderReranker(config?: { embedFn?: (texts: string[]) => Promise<number[][]> }): CrossEncoderReranker {
  return new CrossEncoderReranker(config);
}

export function createLLMReranker(config: { generateFn: GenerateFn }): LLMReranker {
  return new LLMReranker(config);
}
