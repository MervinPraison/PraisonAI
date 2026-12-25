/**
 * Parallel Web Search Tool
 * 
 * Calls Parallel's search API with PARALLEL_API_KEY, and without a key its free
 * search MCP server, as Python's `search_web(providers="parallel")` does.
 * No package is needed.
 */

import type { ToolMetadata, PraisonTool, ToolExecutionContext } from '../registry/types';
import { fetchJson } from '../../utils/fetch-json';
import { linkAbortSignal } from '../../utils/abort-link';

export const PARALLEL_METADATA: ToolMetadata = {
  id: 'parallel',
  displayName: 'Parallel Web Search',
  description: 'Web search with extraction and context compression capabilities',
  tags: ['search', 'web', 'extraction'],
  requiredEnv: [],
  optionalEnv: ['PARALLEL_API_KEY'],
  install: {
    npm: 'npm install @parallel-web/ai-sdk-tools',
    pnpm: 'pnpm add @parallel-web/ai-sdk-tools',
    yarn: 'yarn add @parallel-web/ai-sdk-tools',
    bun: 'bun add @parallel-web/ai-sdk-tools',
  },
  docsSlug: 'tools/parallel',
  capabilities: {
    search: true,
    extract: true,
  },
  packageName: '@parallel-web/ai-sdk-tools',
  needsPackage: false,
};

export interface ParallelSearchConfig {
  /** Default: 5 */
  maxResults?: number;
  /** The same as `maxResults`. */
  numResults?: number;
  /** `false` returns titles and addresses only. */
  includeContent?: boolean;
  /** What the searches are for, in a sentence. Default: the query itself. */
  objective?: string;
}

export interface ParallelSearchInput {
  query: string;
}

export interface ParallelSearchResult {
  results: Array<{
    title: string;
    url: string;
    content?: string;
  }>;
}

const PARALLEL_API_URL = 'https://api.parallel.ai/v1/search';
const PARALLEL_MCP_URL = 'https://search.parallel.ai/mcp';
const TIMEOUT_MS = 30_000;

/** The keyless way: the `web_search` tool of Parallel's public MCP server. */
async function searchWithoutKey(objective: string, query: string, signal?: AbortSignal): Promise<unknown> {
  const { Client } = await import('@modelcontextprotocol/sdk/client/index.js');
  const { StreamableHTTPClientTransport } = await import('@modelcontextprotocol/sdk/client/streamableHttp.js');
  const client = new Client({ name: 'praisonai', version: '1.0.0' });
  const link = linkAbortSignal(signal);
  const options = { signal: link.signal, timeout: TIMEOUT_MS };
  try {
    await client.connect(new StreamableHTTPClientTransport(new URL(PARALLEL_MCP_URL)), options);
    const answer = await client.callTool({ name: 'web_search', arguments: { objective, search_queries: [query] } }, undefined, options);
    const text = (answer.content as Array<{ type: string; text?: string }>).map((part) => part.text ?? '').join('');
    if (answer.isError) throw new Error(`Parallel search failed: ${text.slice(0, 300)}`);
    try {
      return JSON.parse(text);
    } catch {
      throw new Error('Parallel search did not answer with JSON');
    }
  } finally {
    link.unlink();
    await client.close().catch(() => {});
  }
}

/** Search the web with Parallel. */
export async function searchParallel(query: string, config: ParallelSearchConfig = {}, signal?: AbortSignal): Promise<ParallelSearchResult> {
  const limit = Math.max(1, Math.trunc(config.maxResults ?? config.numResults ?? 5));
  const objective = config.objective ?? query;
  const key = process.env.PARALLEL_API_KEY;
  const answer = key
    ? await fetchJson('Parallel', PARALLEL_API_URL, {
      headers: { 'x-api-key': key },
      body: { objective, search_queries: [query], advanced_settings: { max_results: limit } },
      signal,
      timeoutMs: TIMEOUT_MS,
    })
    : await searchWithoutKey(objective, query, signal);
  const results = (answer as { results?: unknown })?.results;
  if (!Array.isArray(results)) throw new Error('Parallel search answered without results');
  return {
    results: results.filter((result) => typeof result?.url === 'string' && result.url).slice(0, limit).map((result) => ({
      title: String(result.title ?? ''),
      url: result.url,
      ...(config.includeContent !== false && { content: [result.excerpts ?? []].flat().join('\n').trim() }),
    })),
  };
}

/**
 * Create a Parallel Search tool
 */
export function parallelSearch(config?: ParallelSearchConfig): PraisonTool<ParallelSearchInput, ParallelSearchResult> {
  return {
    name: 'parallelSearch',
    description: 'Search the web using Parallel with content extraction capabilities.',
    parameters: {
      type: 'object',
      properties: {
        query: {
          type: 'string',
          description: 'The search query',
        },
      },
      required: ['query'],
    },
    execute: async (input: ParallelSearchInput, context?: ToolExecutionContext): Promise<ParallelSearchResult> => {
      return searchParallel(input.query, config, context?.signal);
    },
  };
}

/**
 * Factory function for registry
 */
export function createParallelSearchTool(config?: ParallelSearchConfig): PraisonTool<unknown, unknown> {
  return parallelSearch(config) as PraisonTool<unknown, unknown>;
}
