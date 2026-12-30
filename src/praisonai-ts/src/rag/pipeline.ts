/**
 * Retrieval augmented generation: find the texts that answer a question, let a
 * model answer from them, and name the sources.
 *
 * Port of `praisonaiagents/rag/pipeline.py`. The texts in the prompt carry the
 * numbers of the citations, so `[1]` in an answer is `citations[0]`.
 */
import { ConfiguredKnowledge, isVectorStore } from '../agent/features/knowledge-store';
import { KnowledgeBase } from '../knowledge/rag';
import type { BaseReranker } from '../knowledge/reranker';
import type { LLMProvider, Message } from '../llm/providers/types';
import { Logger } from '../utils/logger';
import { notYetHonoured } from '../utils/parity-notice';
import { createContextPack, createRAGConfig, createRAGResult, type Citation, type ContextPack, type RAGConfig, type RAGResult } from './models';

/** One text that was found, whatever store it came from. */
export interface RetrievedText {
  id: string;
  text: string;
  score: number;
  metadata: Record<string, any>;
}

/**
 * What writes the answer: a model name ("gpt-4o-mini", "anthropic/claude-sonnet-4-5"), a
 * provider, an agent or anything with `chat()`, or a function.
 */
export type RAGModel =
  | string
  | LLMProvider
  | { chat(prompt: string): Promise<unknown> }
  | ((prompt: string, options: { systemPrompt?: string; signal?: AbortSignal }) => string | Promise<string>);

export interface RAGOptions {
  /** `Knowledge`, `KnowledgeBase`, a vector store, or any object with `search(query, limit)`. */
  knowledge?: any;
  /** Default: `config.model`, else the SDK's default model. */
  llm?: RAGModel;
  config?: Partial<RAGConfig>;
  /** Used when `config.rerank` is on. Default: that of the `Knowledge`, else by the words of the question. */
  reranker?: BaseReranker;
  contextBuilder?: { build(results: RetrievedText[], maxTokens: number): string };
  citationFormatter?: { format(results: RetrievedText[]): Citation[] };
}

/** Options of one call. They change nothing for the next one. */
export interface RAGQueryOptions {
  topK?: number;
  /** True: rank what was found, with the reranker of the `Knowledge` if it has one, and keep `rerankTopK` texts. False: no ranking, not even by a `Knowledge` that does it by default. */
  rerank?: boolean;
  maxContextTokens?: number;
  /** Only texts whose metadata has these values. */
  filters?: Record<string, any>;
  userId?: string;
  agentId?: string;
  runId?: string;
  signal?: AbortSignal;
}

const NO_KNOWLEDGE = 'No knowledge base configured.';
const NOTHING_FOUND = 'No relevant information found.';

const CITING_PROMPT =
  'Answer only from the numbered texts of the context. After each statement, name the texts it comes from, like [1] or [1][3]. ' +
  'If the context does not answer the question, say so.';

const SEPARATOR = '\n\n---\n\n';

/** Python's estimate: about 4 characters in a token. */
const tokensOf = (text: string): number => Math.floor(text.length / 4) + 1;

const sourceOf = ({ metadata }: RetrievedText, number: number): string =>
  String(metadata.filename || metadata.source || `Source ${number}`);

function normalize(hit: any): RetrievedText {
  if (typeof hit === 'string') return { id: '', text: hit, score: 0, metadata: {} };
  const document = hit?.document;
  const metadata = { ...(hit?.metadata ?? document?.metadata) };
  if (metadata.source === undefined && hit?.source) metadata.source = hit.source;
  return {
    id: String(hit?.id ?? document?.id ?? metadata.doc_id ?? ''),
    text: String(hit?.text ?? hit?.memory ?? hit?.excerpt ?? hit?.content ?? document?.content ?? ''),
    score: Number(hit?.score) || 0,
    metadata,
  };
}

/** The texts that fit into `maxTokens`, best first and each one once. The last one may be cut. */
function fit(results: RetrievedText[], maxTokens: number): { context: string; used: RetrievedText[] } {
  const parts: string[] = [];
  const used: RetrievedText[] = [];
  const seen = new Set<string>();
  let left = maxTokens;
  for (const result of results) {
    const key = JSON.stringify([result.metadata.source, result.text]);
    if (!result.text || seen.has(key)) continue;
    seen.add(key);
    const number = used.length + 1;
    const text = `[${number}] ${sourceOf(result, number)}\n${result.text}`;
    const room = left - tokensOf(SEPARATOR);
    if (tokensOf(text) > room) {
      if (room > 100) {
        const cut = text.slice(0, room * 4 - 8);
        const space = cut.lastIndexOf(' ');
        parts.push(`${space > cut.length * 0.8 ? cut.slice(0, space) : cut}...`);
        used.push(result);
      }
      break;
    }
    parts.push(text);
    used.push(result);
    left = room - tokensOf(text);
  }
  return { context: parts.join(SEPARATOR), used };
}

function cite(results: RetrievedText[]): Citation[] {
  return results.map((result, i) => ({
    id: String(i + 1),
    source: sourceOf(result, i + 1),
    text: result.text.slice(0, 500),
    score: result.score,
    docId: result.id || undefined,
    chunkId: result.metadata.chunk_id === undefined ? undefined : String(result.metadata.chunk_id),
    metadata: result.metadata,
  }));
}

export class RAG {
  private readonly config: RAGConfig;
  private readonly knowledge: any;
  private readonly llm?: RAGModel;
  private readonly contextBuilder?: RAGOptions['contextBuilder'];
  private readonly citationFormatter: NonNullable<RAGOptions['citationFormatter']>;
  private reranker?: BaseReranker;
  private provider?: Promise<LLMProvider>;

  constructor(options: RAGOptions = {}) {
    this.config = createRAGConfig(options.config);
    this.knowledge = isVectorStore(options.knowledge) ? new ConfiguredKnowledge({ vectorStore: options.knowledge }) : options.knowledge;
    this.llm = options.llm;
    this.reranker = options.reranker;
    this.contextBuilder = options.contextBuilder;
    this.citationFormatter = options.citationFormatter ?? { format: cite };
    if (this.config.retrievalStrategy !== 'basic') {
      notYetHonoured('RAG', 'retrievalStrategy', 'Texts are found the way the knowledge store finds them.');
    }
  }

  /**
   * Answer a question from the knowledge, with citations. An error of the model is thrown.
   * Without `llm` or `config.model` it asks the default model, which needs a key: `retrieve()` needs none.
   */
  async query(question: string, options: RAGQueryOptions = {}): Promise<RAGResult> {
    const stream = this.answer(question, options, async function* (this: RAG, prompt: string) {
      yield await this.generate(prompt, options.signal);
    });
    for (;;) {
      const step = await stream.next();
      if (step.done) return step.value;
    }
  }

  /** The answer piece by piece. The generator returns what `query()` does. */
  stream(question: string, options: RAGQueryOptions = {}): AsyncGenerator<string, RAGResult> {
    return this.answer(question, options, (prompt) => this.generateStream(prompt, options.signal));
  }

  /** Find the texts and cite them, without asking a model. For `agent.chatWithContext()`. */
  async retrieve(question: string, options: RAGQueryOptions = {}): Promise<ContextPack> {
    if (!this.knowledge) return createContextPack({ query: question });
    const started = Date.now();
    const topK = options.topK ?? this.config.topK;
    const maxContextTokens = options.maxContextTokens ?? this.config.maxContextTokens;
    const { results, reranked } = await this.search(question, topK, options);
    const { context, used } = this.contextBuilder
      ? { context: this.contextBuilder.build(results, maxContextTokens), used: results }
      : fit(results, maxContextTokens);
    const citations = this.config.includeCitations ? this.citationFormatter.format(used) : [];
    return createContextPack({
      context, citations, query: question,
      metadata: {
        elapsed_seconds: (Date.now() - started) / 1000,
        num_results: results.length,
        num_citations: citations.length,
        retrieval_strategy: this.config.retrievalStrategy,
        reranked,
        top_k: topK,
      },
    });
  }

  /** Only the sources that would be used for a question. */
  async getCitations(question: string, options: RAGQueryOptions = {}): Promise<Citation[]> {
    return (await this.retrieve(question, options)).citations;
  }

  /** Get the current configuration. */
  getConfig(): RAGConfig {
    return { ...this.config };
  }

  private async *answer(
    question: string, options: RAGQueryOptions, write: (this: RAG, prompt: string) => AsyncIterable<string>,
  ): AsyncGenerator<string, RAGResult> {
    const started = Date.now();
    const { context, citations, metadata } = await this.retrieve(question, options);
    let answer = '';
    if (!context) {
      answer = this.knowledge ? NOTHING_FOUND : NO_KNOWLEDGE; // a model could only guess
      yield answer;
    } else {
      const values: Record<string, string> = { context, question };
      const prompt = this.config.template.replace(/\{(context|question)\}/g, (_, name: string) => values[name]);
      for await (const piece of write.call(this, prompt)) {
        answer += piece;
        yield piece;
      }
    }
    return createRAGResult({
      answer, citations, contextUsed: context, query: question,
      metadata: { ...metadata, elapsed_seconds: (Date.now() - started) / 1000 },
    });
  }

  // ----------------------------------------------------------------- searching

  private async search(question: string, topK: number, options: RAGQueryOptions): Promise<{ results: RetrievedText[]; reranked: boolean }> {
    const rerank = options.rerank ?? this.config.rerank;
    const scope = { user_id: options.userId, agent_id: options.agentId, run_id: options.runId, ...options.filters };
    const conditions = Object.entries(scope).filter(([, value]) => value !== undefined && value !== null);

    const store = this.knowledge instanceof ConfiguredKnowledge ? await this.knowledge.open() : this.knowledge;
    // A `Knowledge` with its own reranker ranks, unless this RAG was given one. Ranking twice would lose the first order.
    const ranksItself = rerank && !this.reranker && store.hasReranker === true;
    const { minScore } = this.config;
    const wanted = rerank && !ranksItself ? topK * 4 : topK; // a reranker needs something to choose from; `Knowledge` sees to that itself
    let found: any;
    let reranked = rerank;
    if (typeof store.agetAll === 'function') { // Knowledge applies the scope and the filters itself
      const { userId, agentId, runId, filters } = options;
      // Its own ranking stays as it is set up, unless this call wants none or it is done here.
      // `minScore` is about the search, and the scores of a reranker are on another scale.
      const own = rerank ? { rerank: ranksItself, ...(ranksItself && minScore > 0 && { minScore }) } : options.rerank === false ? { rerank: false } : {};
      found = await store.search(question, { limit: wanted, userId, agentId, runId, filters, ...own, ...(options.signal && { signal: options.signal }) });
      reranked = options.rerank ?? (rerank || Boolean(store.config?.reranker?.default_rerank));
    } else {
      const limit = conditions.length === 0 ? wanted : store instanceof KnowledgeBase ? Math.max(store.size, 1) : wanted * 4;
      found = await store.search(question, limit);
    }
    const hits: any[] = Array.isArray(found) ? found : Array.isArray(found?.results) ? found.results : [];
    const results = hits.map(normalize)
      .filter(({ metadata }) => conditions.every(([key, value]) => metadata[key] === value))
      .filter(({ score }) => ranksItself || minScore <= 0 || score >= minScore)
      .slice(0, wanted);
    if (ranksItself) return { results: results.slice(0, this.config.rerankTopK), reranked };
    return { results: (rerank ? await this.reranked(question, results, options.signal) : results).slice(0, topK), reranked };
  }

  private async reranked(question: string, results: RetrievedText[], signal?: AbortSignal): Promise<RetrievedText[]> {
    if (results.length === 0) return results;
    try {
      this.reranker ??= (await import('../knowledge/reranker')).createReranker();
      const ranked = await this.reranker.rerank(
        question, results.map((result, i) => ({ id: String(i), content: result.text, metadata: result.metadata })), { topK: this.config.rerankTopK, ...(signal && { signal }) },
      );
      return ranked.map(({ id, score }) => ({ ...results[Number(id)], score }));
    } catch (error) {
      if (signal?.aborted) throw error;
      await Logger.warn('Reranking failed, so the order of the search is used:', error);
      return results;
    }
  }

  // ------------------------------------------------------------------ answering

  private get systemPrompt(): string | undefined {
    return this.config.systemPrompt ?? (this.config.includeCitations ? CITING_PROMPT : undefined);
  }

  private messages(prompt: string): Message[] {
    const { systemPrompt } = this;
    return [...(systemPrompt ? [{ role: 'system' as const, content: systemPrompt }] : []), { role: 'user' as const, content: prompt }];
  }

  /** The provider that answers, unless `llm` is a function or an agent. */
  private model(): Promise<LLMProvider> {
    this.provider ??= (async () => {
      if (typeof this.llm === 'object') return this.llm as LLMProvider;
      const { providerFor } = await import('../llm/backend-resolver');
      const { resolveDefaultModel } = await import('../llm/default-model');
      return providerFor((this.llm as string | undefined) ?? this.config.model ?? resolveDefaultModel(), {});
    })().catch((error) => {
      this.provider = undefined; // a key may be set later
      throw Object.assign(new Error(
        `RAG cannot ask a model for the answer: ${(error as Error)?.message ?? error} ` +
        'Name one with `llm`, and set its key. To get the texts that were found without a model, call retrieve() instead.',
      ), { cause: error });
    });
    return this.provider;
  }

  private async generate(prompt: string, signal?: AbortSignal): Promise<string> {
    const { llm, systemPrompt } = this;
    if (typeof llm === 'function') return llm(prompt, { systemPrompt, signal });
    if (typeof llm === 'object' && 'chat' in llm) {
      return String(await llm.chat(systemPrompt ? `${systemPrompt}\n\n${prompt}` : prompt));
    }
    return (await (await this.model()).generateText({ messages: this.messages(prompt), signal })).text;
  }

  private async *generateStream(prompt: string, signal?: AbortSignal): AsyncGenerator<string> {
    if (typeof this.llm === 'function' || (typeof this.llm === 'object' && 'chat' in this.llm)) {
      yield await this.generate(prompt, signal);
      return;
    }
    for await (const chunk of await (await this.model()).streamText({ messages: this.messages(prompt), signal })) {
      if (chunk.text) yield chunk.text;
    }
  }
}

/** Create a RAG instance. */
export function createRAG(options?: RAGOptions): RAG {
  return new RAG(options);
}
