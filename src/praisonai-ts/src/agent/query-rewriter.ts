/**
 * QueryRewriterAgent - Rewrite and optimize queries
 *
 * Python parity: praisonaiagents/agent/query_rewriter_agent.py
 */

import { type LLMProvider } from '../llm/providers';
import { FALLBACK_DEFAULT_MODEL } from '../llm/default-model';
import { connectionOf } from '../llm/openaiClientOptions';
import { providerFor, type ConnectionOptions } from '../llm/provider-for';
import { setHidden } from '../utils/hidden';
import type { Agent } from './simple';

/**
 * How to rewrite:
 * - `basic`: one clearer version, with abbreviations written out
 * - `hyde`: a made-up document that would answer the query, to search for similar ones
 * - `step_back`: a clearer version and a more general question
 * - `sub_queries`: one query for each part of the question
 * - `multi_query`: several versions in other words
 * - `contextual`: a follow-up question that no longer needs the chat before it
 * - `expand`, `simplify`, `decompose`, `rephrase`: a few versions each; not in Python
 * - `auto`: chosen from the length and the words of the query
 */
export const RewriteStrategy = {
  BASIC: 'basic',
  HYDE: 'hyde',
  STEP_BACK: 'step_back',
  SUB_QUERIES: 'sub_queries',
  MULTI_QUERY: 'multi_query',
  CONTEXTUAL: 'contextual',
  EXPAND: 'expand',
  SIMPLIFY: 'simplify',
  DECOMPOSE: 'decompose',
  REPHRASE: 'rephrase',
  AUTO: 'auto',
} as const;
export type RewriteStrategy = (typeof RewriteStrategy)[keyof typeof RewriteStrategy];

export interface RewriteResult {
  original: string;
  rewritten: string[];
  strategy: RewriteStrategy;
  /** @deprecated Not measured: 0.85 whenever there is a rewritten query, else 0.5. */
  confidence: number;
  /** The first rewritten query, or the original one. */
  primaryQuery: string;
  /** The original, the rewritten and the step-back query, each once. */
  allQueries: string[];
  /** Strategy `hyde`: the whole document. `rewritten` has its first 500 characters. */
  hypotheticalDocument?: string;
  /** Strategy `step_back` */
  stepBackQuestion?: string;
  /** Strategy `sub_queries` */
  subQueries?: string[];
}

export interface RewriteOptions {
  strategy?: RewriteStrategy;
  /** The conversation so far, for follow-up questions. The last 10 messages are used. */
  chatHistory?: Array<{ role: string; content: string }>;
  /** What the model should know about your documents. */
  context?: string;
  /** How many versions `multi_query` makes. Default: `maxQueries` */
  numQueries?: number;
}

export interface QueryRewriterConfig extends ConnectionOptions {
  name?: string;
  llm?: string;
  /** The same as `llm`, under Python's name */
  model?: string;
  /** Added to what every strategy tells the model. */
  instructions?: string;
  defaultStrategy?: RewriteStrategy;
  /** Most versions that `multi_query` makes. Default: 5 */
  maxQueries?: number;
  /** Used by `basic` and `step_back` in place of the built-in list (AI, ML, RAG, API and so on). */
  abbreviations?: Record<string, string>;
  temperature?: number;
  maxTokens?: number;
  /** Tools that the model may call before it answers, such as a web search. */
  tools?: any[];
  verbose?: boolean;
}

/** One place to fill in is written {like_this}. The texts are the same as in Python. */
const PROMPTS = {
  basic: `You are an expert at improving prompts and queries.

Given the following input, improve it while preserving its original intent and type.

Guidelines:
- If it's a TASK (e.g., "write X", "create Y", "generate Z"), keep it as a task - do NOT convert to a question
- If it's a QUESTION (e.g., "what is X?", "how does Y work?"), keep it as a question
- Expand abbreviations and acronyms
- Fix typos and grammatical errors
- Add relevant context if too short
- Keep the original intent and action intact

IMPORTANT: If the input is a command/task to DO something, the output must also be a command/task to DO that thing.

Input: {query}

Improved version:`,

  hyde: `You are an expert at generating hypothetical documents.

Given the following query, write a detailed hypothetical document that would perfectly answer this query. This document will be used to find similar real documents in a knowledge base.

Guidelines:
- Write as if you are answering the query directly
- Include specific details, facts, and terminology
- Use the same style and vocabulary as the target documents
- Be comprehensive but focused on the query topic

Query: {query}

Hypothetical document:`,

  step_back: `You are an expert at generating step-back questions.

Given the following query, generate a more general, higher-level question that captures the broader concept. This helps retrieve background information needed to answer the specific query.

Guidelines:
- Identify the underlying concept or principle
- Create a question about fundamentals or general knowledge
- The step-back question should provide context for the original query

Query: {query}

Step-back question:`,

  sub_queries: `You are an expert at decomposing complex queries.

Given the following query, break it down into simpler, focused sub-queries. Each sub-query should address one specific aspect of the original question.

Guidelines:
- Identify distinct aspects or components of the query
- Create independent, self-contained sub-queries
- Each sub-query should be answerable on its own
- Return as a JSON array of strings

Query: {query}

Sub-queries (JSON array):`,

  multi_query: `You are an expert at query expansion and paraphrasing.

Given the following query, generate {num_queries} different versions that capture the same intent but use different words, phrases, or perspectives.

Guidelines:
- Use synonyms and alternative phrasings
- Try different question formats (what, how, why, etc.)
- Include both formal and informal versions
- Add relevant context or specificity
- Return as a JSON array of strings

Query: {query}

Alternative queries (JSON array):`,

  contextual: `You are an expert at understanding conversational context.

Given the conversation history and a follow-up query, rewrite the query as a standalone question that captures all relevant context.

Guidelines:
- Resolve pronouns and references (it, this, that, etc.)
- Include relevant context from the conversation
- Keep entity names and important details
- Make the query self-contained and clear

Conversation history:
{chat_history}

Follow-up query: {query}

Standalone question:`,
};

const VERSIONS: Record<string, string> = {
  expand: 'Expand this query with more context and detail. Generate 3 expanded versions.',
  simplify: 'Simplify this query to its core intent. Generate 3 simpler versions.',
  decompose: 'Break this query into smaller, focused sub-queries. Generate 3-5 sub-queries.',
  rephrase: 'Rephrase this query in different ways while keeping the same meaning. Generate 3 versions.',
};

const ABBREVIATIONS = {
  AI: 'Artificial Intelligence',
  ML: 'Machine Learning',
  NLP: 'Natural Language Processing',
  LLM: 'Large Language Model',
  RAG: 'Retrieval Augmented Generation',
  API: 'Application Programming Interface',
  DB: 'Database',
  UI: 'User Interface',
  UX: 'User Experience',
  SDK: 'Software Development Kit',
  CLI: 'Command Line Interface',
};

const FOLLOW_UP = /\b(?:it|its|this|that|these|those|they|them|their|what about|how about|and|also|more|same|similar|related)\b/i;

/**
 * QueryRewriterAgent - Optimize and rewrite queries
 *
 * @example
 * ```typescript
 * const agent = new QueryRewriterAgent();
 * const { rewritten } = await agent.rewrite('RAG best practices', 'multi_query');
 * ```
 */
export class QueryRewriterAgent {
  readonly name: string;
  private providerPromise: Promise<LLMProvider> | null = null;
  private agent: Agent | null = null;
  private llmModel: string;
  private readonly connection!: ConnectionOptions;
  private defaultStrategy: RewriteStrategy;
  private verbose: boolean;
  private abbreviations: Map<string, string>;
  private readonly config!: QueryRewriterConfig;

  constructor(config: QueryRewriterConfig = {}) {
    setHidden(this, { config, connection: connectionOf(config) });
    this.name = config.name || `QueryRewriter_${Math.random().toString(36).substr(2, 9)}`;
    this.llmModel = config.model || config.llm || `openai/${FALLBACK_DEFAULT_MODEL}`;
    this.defaultStrategy = config.defaultStrategy || 'auto';
    this.verbose = config.verbose ?? false;
    this.abbreviations = new Map();
    this.addAbbreviations(config.abbreviations ?? ABBREVIATIONS);
  }

  private getProvider(): Promise<LLMProvider> {
    this.providerPromise ??= providerFor(this.llmModel, this.connection);
    return this.providerPromise;
  }

  /** Ask the model; with `tools`, through an Agent that can call them. */
  private async ask(user: string, system?: string): Promise<string> {
    const { instructions, temperature, maxTokens, tools } = this.config;
    const told = [instructions, system].filter(Boolean).join('\n\n');
    if (tools?.length) {
      if (!this.agent) {
        const { Agent } = await import('./simple');
        this.agent = new Agent({
          name: this.name,
          instructions: 'You rewrite queries for better search results. Use the tools when they help you to understand the query. ' +
            `Your last answer is only what was asked for.${instructions ? `\n\n${instructions}` : ''}`,
          llm: { model: this.llmModel, ...this.connection, temperature, maxTokens },
          tools,
          verbose: this.verbose,
        });
      }
      return (await this.agent.start(system ? `${system}\n\n${user}` : user)).trim();
    }
    const provider = await this.getProvider();
    const { text } = await provider.generateText({
      messages: [...(told ? [{ role: 'system' as const, content: told }] : []), { role: 'user', content: user }],
      ...(temperature === undefined ? {} : { temperature }),
      ...(maxTokens === undefined ? {} : { maxTokens }),
    });
    return text.trim();
  }

  /**
   * Rewrite a query
   *
   * @example
   * ```typescript
   * await agent.rewrite('What about its speed?', { chatHistory });
   * ```
   */
  async rewrite(query: string, strategy?: RewriteStrategy | RewriteOptions, more: RewriteOptions = {}): Promise<RewriteResult> {
    const options: RewriteOptions = typeof strategy === 'string' ? { ...more, strategy } : { ...more, ...strategy };
    const wanted = options.strategy || this.defaultStrategy;
    if (!Object.values(RewriteStrategy).includes(wanted)) {
      throw new TypeError(`Unknown rewrite strategy '${wanted}'. Use one of: ${Object.values(RewriteStrategy).join(', ')}.`);
    }
    const used = wanted === 'auto' ? this.detectStrategy(query, options.chatHistory) : wanted;
    const { rewritten, ...details } = await this.apply(used, query, options);

    if (this.verbose) {
      console.log(`[QueryRewriter] Strategy: ${used}, Rewrites: ${rewritten.length}`);
    }
    return {
      original: query,
      rewritten,
      strategy: used,
      confidence: rewritten.length > 0 ? 0.85 : 0.5,
      primaryQuery: rewritten[0] ?? query,
      allQueries: [...new Set([query, ...rewritten, ...(details.stepBackQuestion ? [details.stepBackQuestion] : [])])],
      ...details,
    };
  }

  private async apply(
    strategy: RewriteStrategy, query: string, { chatHistory = [], context, numQueries }: RewriteOptions
  ): Promise<Pick<RewriteResult, 'rewritten' | 'hypotheticalDocument' | 'stepBackQuestion' | 'subQueries'>> {
    const ask = (name: keyof typeof PROMPTS, values: Record<string, string | number> = {}) => {
      const prompt = PROMPTS[name].replace(/\{(\w+)\}/g, (_, key) => String(key in values ? values[key] : query));
      return this.ask(context ? `${prompt}\n\nAdditional context:\n${context}` : prompt);
    };
    const basic = async () => [await ask('basic', { query: this.expandAbbreviations(query) })].filter(Boolean);

    switch (strategy) {
      case 'basic':
        return { rewritten: await basic() };
      case 'hyde': {
        const hypotheticalDocument = await ask('hyde');
        return { rewritten: [hypotheticalDocument.slice(0, 500)].filter(Boolean), hypotheticalDocument };
      }
      case 'step_back': {
        const [stepBackQuestion, rewritten] = await Promise.all([ask('step_back'), basic()]);
        return { rewritten, stepBackQuestion };
      }
      case 'sub_queries': {
        const found = this.parseRewrittenQueries(await ask('sub_queries'));
        const subQueries = found.length > 0 ? found : [query];
        return { rewritten: subQueries, subQueries };
      }
      case 'multi_query': {
        const count = numQueries ?? this.config.maxQueries ?? 5;
        const found = this.parseRewrittenQueries(await ask('multi_query', { num_queries: count }));
        return { rewritten: (found.length > 0 ? found : [query]).slice(0, count) };
      }
      case 'contextual': {
        const history = chatHistory.slice(-10).map(({ role, content }) => `${role.charAt(0).toUpperCase()}${role.slice(1)}: ${content}`);
        return { rewritten: [await ask('contextual', { chat_history: history.join('\n') })].filter(Boolean) };
      }
      default: {
        const system = `${VERSIONS[strategy]} Output one query per line.${context ? `\n\nAdditional context:\n${context}` : ''}`;
        const text = await this.ask(`Query: ${query}\n\nRewrite using ${strategy} strategy:`, system);
        return { rewritten: this.parseRewrittenQueries(text) };
      }
    }
  }

  private detectStrategy(query: string, chatHistory?: RewriteOptions['chatHistory']): RewriteStrategy {
    if (chatHistory?.length && FOLLOW_UP.test(query)) return 'contextual';
    const words = query.split(/\s+/).length;
    
    if (words < 3) return 'expand';
    if (words > 20) return 'simplify';
    if (query.includes(' and ') || query.includes(' or ')) return 'decompose';
    return 'rephrase';
  }

  private expandAbbreviations(query: string): string {
    return query.split(/\s+/).map((word) => {
      const bare = word.replace(/^[.,!?;:]+|[.,!?;:]+$/g, '');
      const meaning = this.abbreviations.get(bare.toUpperCase());
      return meaning ? word.replace(bare, () => `${bare} (${meaning})`) : word;
    }).join(' ');
  }

  /** Reads a JSON array, wherever it stands in the answer, or one query per line. */
  private parseRewrittenQueries(response: string): string[] {
    const from = response.indexOf('[');
    const to = response.lastIndexOf(']');
    if (from >= 0 && to > from) {
      try {
        return JSON.parse(response.slice(from, to + 1)).map(String).filter(Boolean);
      } catch {
        // Not JSON after all: one per line.
      }
    }
    return response
      .split('\n')
      .map(line => line.replace(/^\s*(?:\d+[.)]|[-*•])\s+/, '').trim())
      .filter(line => line.length > 0 && line.length < 500);
  }

  rewriteBasic(query: string): Promise<RewriteResult> {
    return this.rewrite(query, 'basic');
  }

  rewriteHyde(query: string): Promise<RewriteResult> {
    return this.rewrite(query, 'hyde');
  }

  rewriteStepBack(query: string): Promise<RewriteResult> {
    return this.rewrite(query, 'step_back');
  }

  rewriteSubQueries(query: string): Promise<RewriteResult> {
    return this.rewrite(query, 'sub_queries');
  }

  rewriteMultiQuery(query: string, numQueries?: number): Promise<RewriteResult> {
    return this.rewrite(query, 'multi_query', { numQueries });
  }

  rewriteContextual(query: string, chatHistory: NonNullable<RewriteOptions['chatHistory']>): Promise<RewriteResult> {
    return this.rewrite(query, 'contextual', { chatHistory });
  }

  addAbbreviation(abbreviation: string, meaning: string): void {
    this.abbreviations.set(abbreviation.toUpperCase(), meaning);
  }

  addAbbreviations(abbreviations: Record<string, string>): void {
    for (const [abbreviation, meaning] of Object.entries(abbreviations)) this.addAbbreviation(abbreviation, meaning);
  }
}

/**
 * Create a QueryRewriterAgent
 */
export function createQueryRewriterAgent(config?: QueryRewriterConfig): QueryRewriterAgent {
  return new QueryRewriterAgent(config);
}
