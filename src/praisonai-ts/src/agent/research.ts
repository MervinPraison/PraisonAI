/**
 * DeepResearchAgent - Agent for comprehensive research tasks
 *
 * Python parity: praisonaiagents/agent/deep_research_agent.py
 */

import { type LLMProvider } from '../llm/providers';
import { getPreferredBackend, parseModelString, resolveBackend } from '../llm/backend-resolver';
import { FALLBACK_DEFAULT_MODEL } from '../llm/default-model';
import { connectionOf, getEnv, isOpenAIHost } from '../llm/openaiClientOptions';
import { getCustomProvider } from '../llm/providers/ai-sdk/provider-map';
import { setHidden } from '../utils/hidden';
import { Logger } from '../utils/logger';
import type { HostedRequest } from './research-hosted';

export interface Citation {
  title: string;
  url: string;
  snippet?: string;
  /** Where in `answer` the cited text begins, when the vendor says so. */
  startIndex?: number;
  /** Where it ends (exclusive). */
  endIndex?: number;
}

export interface ReasoningStep {
  step: number;
  thought: string;
  action?: string;
  result?: string;
}

export interface ResearchResponse {
  answer: string;
  citations: Citation[];
  reasoning: ReasoningStep[];
  /** Only a count of the sources: 0.5 without any, 0.1 more for each, at most 0.95. The model does not rate its answer. */
  confidence: number;
}

/**
 * Python parity: DeepResearchResponse with additional fields
 */
export interface DeepResearchResponse extends ResearchResponse {
  /** Query that was researched */
  query: string;
  /** Total iterations performed */
  iterations: number;
  /** Time taken in seconds */
  duration?: number;
  /** Model used */
  model?: string;
  /** The same text as `answer`, under Python's name */
  report: string;
  /** Who did the research: `litellm` stands for this SDK's own search loop, with any model */
  provider: Provider;
  /** Pass it to `followUp()` to ask more about this research */
  interactionId?: string;
  webSearches: WebSearchCall[];
  codeExecutions: CodeExecutionStep[];
  mcpCalls: MCPCall[];
  fileSearches: FileSearchCall[];
  /** The vendor's own answer. Not enumerable, so it stays out of `JSON.stringify()` */
  rawResponse?: any;
}

/** A remote MCP server that the research may use. */
export interface ResearchMCPServer {
  url: string;
  /** Default: `mcp_server` */
  label?: string;
  /** OpenAI only. Default: `never` */
  requireApproval?: 'always' | 'never';
}

/** Options that one `research()` call can set for itself. */
export interface ResearchOptions {
  instructions?: string;
  /** Another model for this call, of the same vendor. */
  model?: string;
  /** How much of the reasoning is told (OpenAI). Default: `auto` */
  summaryMode?: 'auto' | 'detailed' | 'concise';
  /** Let the vendor search the web. Default: true */
  webSearch?: boolean;
  /** Let the model run code. Google's research agents always can. Default: false */
  codeInterpreter?: boolean;
  /** Uploaded files for the code interpreter (OpenAI) */
  fileIds?: string[];
  mcpServers?: ResearchMCPServer[];
  /** File search stores to look in (Gemini) */
  fileSearchStores?: string[];
}

/**
 * Python parity: Code execution step in research
 */
export interface CodeExecutionStep {
  /** Code that was executed */
  code: string;
  /** Language of the code */
  language: string;
  /** Output from execution */
  output?: string;
  /** Error if execution failed */
  error?: string;
  /** Whether execution succeeded */
  success: boolean;
}

/**
 * Python parity: File search call during research
 */
export interface FileSearchCall {
  /** Query used for file search */
  query: string;
  /** Files that matched */
  files: string[];
  /** Snippets from matched files */
  snippets?: Array<{ file: string; content: string; line?: number }>;
}

/**
 * Python parity: MCP (Model Context Protocol) call during research
 */
export interface MCPCall {
  /** Server name */
  server: string;
  /** Tool name */
  tool: string;
  /** Arguments passed */
  arguments: Record<string, any>;
  /** Result from the call */
  result?: any;
  /** Error if call failed */
  error?: string;
}

/**
 * Python parity: Web search call during research
 */
export interface WebSearchCall {
  /** Search query */
  query: string;
  /** Search engine used */
  engine?: string;
  /** Results returned */
  results: Citation[];
  /** Number of results */
  count: number;
}

/**
 * Supported Deep Research providers.
 *
 * Python parity: praisonaiagents/agent/deep_research_agent.py `class Provider(Enum)`
 * (OPENAI = "openai", GEMINI = "gemini", LITELLM = "litellm").
 *
 * Exposed as a const object plus a string-literal union so that both
 * `Provider.OPENAI` (value) and `Provider` (type) work, mirroring the enum.
 */
export const Provider = {
  OPENAI: 'openai',
  GEMINI: 'gemini',
  LITELLM: 'litellm',
} as const;
export type Provider = (typeof Provider)[keyof typeof Provider];

export interface DeepResearchConfig extends Omit<ResearchOptions, 'model' | 'fileIds'> {
  name?: string;
  /** Default: `openai/gpt-6-luna` */
  llm?: string;
  /** The same as `llm`, under Python's name */
  model?: string;
  /**
   * Who does the research. Default `auto`:
   * - with a `searchTool`: this SDK's own search loop, with any model
   * - a Google model or research agent (`deep-research-preview-04-2026`): `gemini`, Google's Interactions API
   * - an OpenAI model on OpenAI's own servers, or with `baseUrl`: `openai`, the Responses API with web search
   * - everything else: the search loop, which cannot look anything up without a `searchTool`
   *
   * `litellm` always means the search loop.
   */
  provider?: Provider | 'auto';
  /** Default: OPENAI_API_KEY, or GEMINI_API_KEY / GOOGLE_API_KEY for Gemini */
  apiKey?: string;
  baseUrl?: string;
  /** Most rounds of searching in the search loop (default 5); with OpenAI, most tool calls (default: no limit). */
  maxIterations?: number;
  searchTool?: (query: string) => Promise<Citation[]>;
  /** Longest pause in seconds between two questions whether the vendor is done (default 10) */
  pollInterval?: number;
  /** Seconds after which the vendor's work is cancelled (default 3600) */
  maxWaitTime?: number;
  verbose?: boolean;
}

/** Names of Google's agent that Python uses, and which Google has replaced. */
const GEMINI_AGENTS: Record<string, string> = {
  'deep-research-pro': 'deep-research-preview-04-2026',
  'deep-research-pro-preview': 'deep-research-preview-04-2026',
  'deep-research-pro-preview-12-2025': 'deep-research-preview-04-2026',
  'gemini-deep-research': 'deep-research-preview-04-2026',
};

const HOSTED = {
  openai: { baseUrl: 'https://api.openai.com/v1', baseUrlEnv: 'OPENAI_BASE_URL', keys: ['OPENAI_API_KEY'] },
  gemini: { baseUrl: 'https://generativelanguage.googleapis.com/v1beta', baseUrlEnv: undefined, keys: ['GEMINI_API_KEY', 'GOOGLE_API_KEY'] },
} as const;

const DEFAULT_MAX_ITERATIONS = 5;

/** Used when you give no `instructions`; the same text as in Python. */
const DEFAULT_INSTRUCTIONS = `You are a professional research analyst. When conducting research:
- Include specific figures, trends, statistics, and measurable outcomes
- Prioritize reliable, up-to-date sources: peer-reviewed research, official organizations, regulatory agencies
- Include inline citations and return all source metadata
- Be analytical, avoid generalities, and ensure data-backed reasoning
- Structure your response with clear headers and formatting
- If creating comparisons, use tables for clarity`;

const CLARIFY_PROMPT = `You will be given a research task by a user. Your job is NOT to complete the task yet, but to ask clarifying questions that would help produce a more specific, efficient, and relevant answer.

- Ask only what is necessary to scope the research: preferences, time frame, budget, audience
- Do not invent preferences; ask about them clearly and neutrally
- Ask the 3 to 6 questions that reduce ambiguity most, as a bulleted list, with examples where helpful`;

const REWRITE_PROMPT = `You will be given a research task by a user. Your job is to write instructions for a researcher that will complete the task. Do NOT complete the task yourself.

- Be as specific and detailed as possible: include all known preferences and key dimensions
- Leave necessary dimensions that the user did not state open-ended, and say that they are flexible
- Write in the first person, from the user's perspective
- Ask for tables where they help, and name the expected output format and its headers
- Name the sources to prioritize where that is relevant`;

/**
 * DeepResearchAgent - Comprehensive research with citations
 *
 * @example
 * ```typescript
 * const agent = new DeepResearchAgent();
 * const result = await agent.research('How do heat pumps perform below -20 °C?');
 * console.log(result.report, result.citations);
 * ```
 */
export class DeepResearchAgent {
  readonly name: string;
  private readonly providers = new Map<string, Promise<LLMProvider>>();
  private llmModel: string;
  private searchTool?: (query: string) => Promise<Citation[]>;
  private verbose: boolean;
  private readonly config!: DeepResearchConfig;

  constructor(config: DeepResearchConfig = {}) {
    this.name = config.name || `ResearchAgent_${Math.random().toString(36).substr(2, 9)}`;
    this.llmModel = config.model || config.llm || `openai/${FALLBACK_DEFAULT_MODEL}`;
    this.searchTool = config.searchTool;
    this.verbose = config.verbose ?? false;
    const { apiKey, baseURL: baseUrl } = connectionOf(config);
    setHidden(this, { config: { ...config, apiKey, baseUrl } });
    if (config.provider && config.provider !== 'auto' && !Object.values(Provider).includes(config.provider)) {
      throw new TypeError(`Unknown research provider '${config.provider}'. Use auto, ${Object.values(Provider).join(', ')}.`);
    }
  }

  private getProvider(model = this.llmModel): Promise<LLMProvider> {
    let provider = this.providers.get(model);
    if (!provider) {
      const { apiKey, baseUrl } = this.config;
      provider = resolveBackend(model, {
        ...(apiKey || baseUrl ? { config: { ...(apiKey ? { apiKey } : {}), ...(baseUrl ? { baseUrl } : {}) } } : {}),
      }).then((result) => result.provider);
      this.providers.set(model, provider);
      provider.catch(() => this.providers.delete(model));
    }
    return provider;
  }

  /** Who does the research for `model`; see {@link DeepResearchConfig.provider}. */
  private providerFor(model: string): Provider {
    const { provider, baseUrl } = this.config;
    if (provider && provider !== 'auto') return provider;
    if (this.searchTool) return Provider.LITELLM;
    const { providerId } = parseModelString(model, baseUrl);
    // A client that the caller chose for this vendor speaks chat only.
    if (getPreferredBackend() === 'ai-sdk' || getCustomProvider(providerId)) return Provider.LITELLM;
    if (['google', 'gemini'].includes(providerId) || /^deep-research|^gemini-/.test(model)) return Provider.GEMINI;
    const isOpenAI = providerId === 'openai' && (baseUrl || isOpenAIHost(getEnv('OPENAI_BASE_URL')?.trim() || HOSTED.openai.baseUrl));
    return isOpenAI ? Provider.OPENAI : Provider.LITELLM;
  }

  /**
   * Conduct deep research on a topic. With OpenAI and Google this takes from
   * seconds to many minutes, and the searches are billed on top of the tokens.
   */
  async research(query: string, options: ResearchOptions = {}): Promise<DeepResearchResponse> {
    const started = Date.now();
    const model = options.model || this.llmModel;
    const provider = this.providerFor(model);
    const result = provider === Provider.LITELLM
      ? await this.searchAndAnswer(query, model, options)
      : await this.askVendor(provider, query, model, options).catch((error) => {
        // Older OpenAI models have no hosted web search. They still answer, unless `provider` asks for OpenAI.
        if (this.config.provider === provider || error.status !== 400 || !/not supported|unsupported/i.test(error.message)) throw error;
        void Logger.warnAlways(`DeepResearchAgent: ${error.message}. Using the search loop of this SDK.`);
        return this.searchAndAnswer(query, model, options);
      });
    if (this.verbose) Logger.info(`[Research] ${result.citations.length} citations after ${Math.round((Date.now() - started) / 1000)} s`);
    return Object.assign(result, { duration: (Date.now() - started) / 1000 });
  }

  /** The same as `research()`, under Python's name. */
  aresearch(query: string, options?: ResearchOptions): Promise<DeepResearchResponse> {
    return this.research(query, options);
  }

  /** Ask more about an earlier research, by its `interactionId`, without starting it again. */
  async followUp(query: string, previousInteractionId: string, model?: string): Promise<DeepResearchResponse> {
    const provider = this.providerFor(this.llmModel);
    if (provider === Provider.LITELLM) {
      throw new Error('followUp() works with the providers openai and gemini, which remember their research. Call research() instead.');
    }
    // Google answers these with a model. Its agent would do the research again.
    const answering = model ?? (provider === Provider.GEMINI ? 'gemini-3.8-flash' : this.llmModel);
    return this.askVendor(provider, query, answering, { instructions: '' }, previousInteractionId);
  }

  /** Questions to ask the user before researching `query`. */
  clarify(query: string, model?: string): Promise<string> {
    return this.complete(CLARIFY_PROMPT, query, model ?? this.chatModel());
  }

  /** A more specific and detailed version of a research query. */
  rewriteQuery(query: string, model?: string): Promise<string> {
    return this.complete(REWRITE_PROMPT, query, model ?? this.chatModel());
  }

  /** The agent's own model, or one of the same vendor when that one only does research. */
  private chatModel(): string {
    if (!/deep-research/.test(this.llmModel)) return this.llmModel;
    return this.providerFor(this.llmModel) === Provider.GEMINI ? 'gemini/gemini-3.8-flash' : `openai/${FALLBACK_DEFAULT_MODEL}`;
  }

  private async complete(system: string, user: string, model?: string): Promise<string> {
    const provider = await this.getProvider(model);
    const { text } = await provider.generateText({ messages: [{ role: 'system', content: system }, { role: 'user', content: user }] });
    return text;
  }

  // ------------------------------------------------------ OpenAI and Gemini

  private async askVendor(
    provider: 'openai' | 'gemini', query: string, model: string, options: ResearchOptions, previousId?: string
  ): Promise<DeepResearchResponse> {
    const own = this.config;
    const vendor = HOSTED[provider];
    const apiKey = own.apiKey || vendor.keys.map(getEnv).find(Boolean);
    if (!apiKey) throw new Error(`Deep research with ${provider} needs a key. Set ${vendor.keys.join(' or ')}, or pass \`apiKey\`.`);
    const bare = model.replace(/^(?:openai|google|gemini)\//i, '');
    const request: HostedRequest = {
      query,
      model: provider === Provider.GEMINI ? GEMINI_AGENTS[bare] ?? bare : bare,
      instructions: options.instructions ?? own.instructions ?? DEFAULT_INSTRUCTIONS,
      apiKey,
      baseUrl: (own.baseUrl || (vendor.baseUrlEnv && getEnv(vendor.baseUrlEnv)?.trim()) || vendor.baseUrl).replace(/\/+$/, ''),
      summaryMode: options.summaryMode ?? own.summaryMode,
      webSearch: options.webSearch ?? own.webSearch ?? true,
      codeInterpreter: options.codeInterpreter ?? own.codeInterpreter,
      fileIds: options.fileIds,
      mcpServers: [...(options.mcpServers ?? []), ...(own.mcpServers ?? [])],
      fileSearchStores: options.fileSearchStores ?? own.fileSearchStores ?? [],
      maxToolCalls: own.maxIterations,
      previousId,
      pollIntervalMs: (own.pollInterval ?? 10) * 1000,
      maxWaitMs: (own.maxWaitTime ?? 3600) * 1000,
      onStart: (id) => { if (this.verbose) Logger.info(`[Research] ${provider} started ${id}`); },
    };
    const hosted = await import('./research-hosted');
    const { id, report, citations, reasoning, raw, ...calls } =
      await (provider === Provider.GEMINI ? hosted.researchWithGemini(request) : hosted.researchWithOpenAI(request));
    return setHidden({
      query, answer: report, report, citations, reasoning, confidence: confidenceIn(citations),
      iterations: calls.webSearches.length, model: request.model, provider, interactionId: id, ...calls,
    }, { rawResponse: raw });
  }

  // ------------------------------------------- the search loop, any model

  /** Not the loop of `agent/loop/`: it asks for search queries as text, so it also works with models that call no tools. */
  private async searchAndAnswer(query: string, model: string, options: ResearchOptions): Promise<DeepResearchResponse> {
    const reasoning: ReasoningStep[] = [];
    const citations: Citation[] = [];
    const webSearches: WebSearchCall[] = [];
    const think = (thought: string, action: string, result?: string) =>
      reasoning.push({ step: reasoning.length + 1, thought, action, ...(result === undefined ? {} : { result }) });
    const search = options.webSearch ?? this.config.webSearch ?? true ? this.searchTool : undefined;
    this.warnAboutVendorOptions(options);

    think(`Analyzing research query: "${query}"`, 'query_analysis');
    const maxIterations = Math.max(1, this.config.maxIterations ?? DEFAULT_MAX_ITERATIONS);
    const asked = new Set<string>();
    let iterations = 0;
    if (search) {
      while (iterations < maxIterations) {
        const queries = (await this.generateSearchQueries(query, model, citations, [...asked])).filter((each) => !asked.has(each));
        if (queries.length === 0) break;
        iterations++;
        think(`Generated ${queries.length} search queries`, 'generate_queries', queries.join(', '));
        const searches = await Promise.all(queries.map(async (each) => {
          asked.add(each);
          try {
            return { each, results: await search(each) };
          } catch (error: any) {
            return { each, results: [], failed: error?.message ?? String(error) };
          }
        }));
        for (const { each, results, failed } of searches) {
          if (failed !== undefined && this.verbose) Logger.warn(`[Research] Search failed for "${each}": ${failed}`);
          think(`Searched for: "${each}"`, 'web_search', failed === undefined ? `Found ${results.length} results` : `Search failed: ${failed}`);
          webSearches.push({ query: each, results, count: results.length });
          citations.push(...results.filter(({ url }) => !url || !citations.some((known) => known.url === url)));
        }
      }
    } else {
      Logger.warn(`DeepResearchAgent: nothing is looked up, ${model} answers from memory. Pass a searchTool to search the web.`);
      think('No search tool: answering from what the model knows', 'no_search');
    }

    const answer = await this.synthesizeAnswer(query, model, citations, options.instructions ?? this.config.instructions);
    think('Synthesizing final answer from gathered information', 'synthesize', 'Answer generated');
    return {
      query, answer, report: answer, citations, reasoning, confidence: confidenceIn(citations),
      iterations, model, provider: Provider.LITELLM, webSearches, codeExecutions: [], mcpCalls: [], fileSearches: [],
    };
  }

  private warnAboutVendorOptions(options: ResearchOptions): void {
    const set = { ...this.config, ...options };
    const unused = (['summaryMode', 'codeInterpreter', 'fileIds', 'mcpServers', 'fileSearchStores'] as const).filter((name) => set[name]);
    if (unused.length > 0) {
      Logger.warn(`DeepResearchAgent: ${unused.join(', ')} works only with the providers openai and gemini and was not used.`);
    }
  }

  private async generateSearchQueries(query: string, model: string, found: Citation[], asked: string[]): Promise<string[]> {
    const text = asked.length === 0
      ? await this.complete('Generate 3 search queries to research this topic. Output only the queries, one per line.', query, model)
      : await this.complete(
        'You are researching a topic with web searches. Look at what was found so far. If it is enough for a thorough answer, ' +
        'output only DONE. Otherwise output up to 3 new search queries for what is still missing, one per line and nothing else.',
        `Topic: ${query}\n\nSearches so far:\n${asked.map((each) => `- ${each}`).join('\n')}\n\nFound:\n${listSources(found) || 'nothing'}`,
        model
      );
    const lines = text.split('\n').map((line) => line.replace(/^\s*(?:[-*•]|\d+[.)])\s+/, '').trim()).filter(Boolean);
    return lines.some((line) => /^done\W*$/i.test(line)) ? [] : [...new Set(lines)].slice(0, 3);
  }

  private synthesizeAnswer(query: string, model: string, citations: Citation[], instructions?: string): Promise<string> {
    const context = citations.length > 0 ? `\n\nRelevant sources:\n${listSources(citations)}` : '';
    const base = 'You are a research assistant. Provide a comprehensive, well-structured answer based on the available information. ' +
      'Cite sources when available, by their number such as [1].';
    return this.complete(instructions ? `${base}\n\n${instructions}` : base, `${query}${context}`, model);
  }

  /**
   * Set search tool. With the provider `auto`, research then goes through it.
   */
  setSearchTool(tool: (query: string) => Promise<Citation[]>): void {
    this.searchTool = tool;
  }
}

function listSources(citations: Citation[]): string {
  return citations.map(({ title, url, snippet }, i) => `[${i + 1}] ${title} (${url}): ${snippet || ''}`).join('\n');
}

function confidenceIn(citations: Citation[]): number {
  return Math.min(0.5 + new Set(citations.map(({ url }) => url)).size * 0.1, 0.95);
}

/**
 * Create a DeepResearchAgent
 */
export function createDeepResearchAgent(config?: DeepResearchConfig): DeepResearchAgent {
  return new DeepResearchAgent(config);
}
