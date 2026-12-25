/**
 * Tavily Tools (Search, Extract, Crawl, Map)
 * 
 * Web search, content extraction, crawling, and site mapping.
 * Calls Tavily's API, so no package is needed. Only `getTavilyAISDKTool` loads
 * @tavily/ai-sdk.
 */

import type { ToolMetadata, PraisonTool, ToolExecutionContext } from '../registry/types';
import { MissingDependencyError, MissingEnvVarError } from '../registry/types';
import { fetchJson } from '../../utils/fetch-json';

export const TAVILY_METADATA: ToolMetadata = {
  id: 'tavily',
  displayName: 'Tavily',
  description: 'Web search, content extraction, crawling, and site mapping powered by Tavily',
  tags: ['search', 'web', 'extract', 'crawl'],
  requiredEnv: ['TAVILY_API_KEY'],
  optionalEnv: [],
  install: {
    npm: 'npm install @tavily/ai-sdk',
    pnpm: 'pnpm add @tavily/ai-sdk',
    yarn: 'yarn add @tavily/ai-sdk',
    bun: 'bun add @tavily/ai-sdk',
  },
  docsSlug: 'tools/tavily',
  capabilities: {
    search: true,
    extract: true,
    crawl: true,
  },
  packageName: '@tavily/ai-sdk',
  needsPackage: false,
};

// Search types
export interface TavilySearchConfig {
  apiKey?: string;
  searchDepth?: 'basic' | 'advanced';
  topic?: 'general' | 'news' | 'finance';
  includeAnswer?: boolean;
  maxResults?: number;
  includeImages?: boolean;
  timeRange?: 'year' | 'month' | 'week' | 'day';
  includeDomains?: string[];
  excludeDomains?: string[];
}

export interface TavilySearchInput {
  query: string;
  searchDepth?: 'basic' | 'advanced';
  timeRange?: 'year' | 'month' | 'week' | 'day';
}

export interface TavilySearchResult {
  results: Array<{
    title: string;
    url: string;
    content: string;
    score?: number;
  }>;
  answer?: string;
  images?: Array<{ url: string; description?: string }>;
  query?: string;
  responseTime?: number;
}

// Extract types
export interface TavilyExtractConfig {
  apiKey?: string;
  extractDepth?: 'basic' | 'advanced';
}

export interface TavilyExtractInput {
  urls: string[];
  extractDepth?: 'basic' | 'advanced';
  query?: string;
}

export interface TavilyExtractResult {
  results: Array<{
    url: string;
    rawContent: string;
  }>;
}

// Crawl types
export interface TavilyCrawlConfig {
  apiKey?: string;
  maxDepth?: number;
  extractDepth?: 'basic' | 'advanced';
  instructions?: string;
  allowExternal?: boolean;
}

export interface TavilyCrawlInput {
  url: string;
  maxDepth?: number;
  extractDepth?: 'basic' | 'advanced';
  instructions?: string;
  allowExternal?: boolean;
}

export interface TavilyCrawlResult {
  baseUrl: string;
  results: Array<{
    url: string;
    rawContent: string;
  }>;
}

function requireKey(given?: string): string {
  const key = given || process.env.TAVILY_API_KEY;
  if (key) return key;
  throw new MissingEnvVarError(
    TAVILY_METADATA.id,
    'TAVILY_API_KEY',
    TAVILY_METADATA.docsSlug
  );
}

/** Unset options are left out by JSON. */
async function callTavily(path: 'search' | 'extract' | 'crawl', apiKey: string | undefined, body: Record<string, unknown>, timeoutMs: number, signal?: AbortSignal) {
  return fetchJson('Tavily', `https://api.tavily.com/${path}`, {
    headers: { authorization: `Bearer ${requireKey(apiKey)}` },
    body,
    signal,
    timeoutMs,
  });
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const pages = (answer: any): Array<{ url: string; rawContent: string }> =>
  (answer.results || []).map((r: { url: string; raw_content: string }) => ({ url: r.url, rawContent: r.raw_content }));

// Helper to load the package
async function loadTavilyPackage() {
  try {
    // @ts-ignore - optional dependency
    return await import('@tavily/ai-sdk');
  } catch (error) {
    if ((error as { code?: string }).code === 'ERR_PACKAGE_PATH_NOT_EXPORTED') {
      throw new Error('@tavily/ai-sdk can only be loaded from an ES module: call getTavilyAISDKTool from one, or use tavilySearch, tavilyExtract or tavilyCrawl, which need no package.');
    }
    throw new MissingDependencyError(
      TAVILY_METADATA.id,
      TAVILY_METADATA.packageName,
      TAVILY_METADATA.install,
      TAVILY_METADATA.requiredEnv,
      TAVILY_METADATA.docsSlug
    );
  }
}

/**
 * Create a Tavily Search tool
 * Returns a PraisonTool that can be used with agents or directly
 */
export function tavilySearch(config?: TavilySearchConfig): PraisonTool<TavilySearchInput, TavilySearchResult> {
  return {
    name: 'tavilySearch',
    description: 'Search the web for information using Tavily. Returns relevant results with content snippets and optional AI-generated answers.',
    parameters: {
      type: 'object',
      properties: {
        query: {
          type: 'string',
          description: 'The search query',
        },
        searchDepth: {
          type: 'string',
          description: 'Search depth: basic or advanced',
          enum: ['basic', 'advanced'],
        },
        timeRange: {
          type: 'string',
          description: 'Time range filter: year, month, week, or day',
          enum: ['year', 'month', 'week', 'day'],
        },
      },
      required: ['query'],
    },
    execute: async (input: TavilySearchInput, context?: ToolExecutionContext): Promise<TavilySearchResult> => {
      const result = await callTavily('search', config?.apiKey, {
        query: input.query,
        search_depth: input.searchDepth ?? config?.searchDepth,
        topic: config?.topic,
        include_answer: config?.includeAnswer,
        max_results: config?.maxResults,
        include_images: config?.includeImages,
        time_range: input.timeRange ?? config?.timeRange,
        include_domains: config?.includeDomains,
        exclude_domains: config?.excludeDomains,
      }, 60_000, context?.signal);
      
      // Transform to our result type
      return {
        results: (result.results || []).map((r: { title: string; url: string; content: string; score?: number }) => ({
          title: r.title,
          url: r.url,
          content: r.content,
          score: r.score,
        })),
        answer: result.answer,
        images: result.images?.map((image: string | { url: string }) => (typeof image === 'string' ? { url: image } : image)),
        query: result.query,
        responseTime: result.response_time,
      };
    },
  };
}

/**
 * Create a Tavily Extract tool
 */
export function tavilyExtract(config?: TavilyExtractConfig): PraisonTool<TavilyExtractInput, TavilyExtractResult> {
  return {
    name: 'tavilyExtract',
    description: 'Extract structured content from web pages using Tavily. Provide URLs to extract their content.',
    parameters: {
      type: 'object',
      properties: {
        urls: {
          type: 'array',
          description: 'URLs to extract content from',
          items: { type: 'string' },
        },
        extractDepth: {
          type: 'string',
          description: 'Extraction depth: basic or advanced',
          enum: ['basic', 'advanced'],
        },
        query: {
          type: 'string',
          description: 'Optional query to focus extraction',
        },
      },
      required: ['urls'],
    },
    execute: async (input: TavilyExtractInput, context?: ToolExecutionContext): Promise<TavilyExtractResult> => {
      const result = await callTavily('extract', config?.apiKey, {
        urls: input.urls,
        extract_depth: input.extractDepth ?? config?.extractDepth,
        query: input.query,
      }, 60_000, context?.signal);
      return { results: pages(result) };
    },
  };
}

/**
 * Create a Tavily Crawl tool
 */
export function tavilyCrawl(config?: TavilyCrawlConfig): PraisonTool<TavilyCrawlInput, TavilyCrawlResult> {
  return {
    name: 'tavilyCrawl',
    description: 'Crawl a website using Tavily. Discovers and extracts content from multiple pages starting from a base URL.',
    parameters: {
      type: 'object',
      properties: {
        url: {
          type: 'string',
          description: 'The starting URL to crawl',
        },
        maxDepth: {
          type: 'number',
          description: 'Maximum crawl depth',
        },
        extractDepth: {
          type: 'string',
          description: 'Extraction depth: basic or advanced',
          enum: ['basic', 'advanced'],
        },
        instructions: {
          type: 'string',
          description: 'Instructions for the crawler',
        },
        allowExternal: {
          type: 'boolean',
          description: 'Allow crawling external links',
        },
      },
      required: ['url'],
    },
    execute: async (input: TavilyCrawlInput, context?: ToolExecutionContext): Promise<TavilyCrawlResult> => {
      const result = await callTavily('crawl', config?.apiKey, {
        url: input.url,
        max_depth: input.maxDepth ?? config?.maxDepth,
        extract_depth: input.extractDepth ?? config?.extractDepth,
        instructions: input.instructions ?? config?.instructions,
        allow_external: input.allowExternal ?? config?.allowExternal,
      }, 150_000, context?.signal);
      return { baseUrl: result.base_url || input.url, results: pages(result) };
    },
  };
}

/**
 * Get the raw AI SDK tool for use with generateText
 * This returns the native @tavily/ai-sdk tool
 */
export async function getTavilyAISDKTool(type: 'search' | 'extract' | 'crawl' | 'map' = 'search', config?: TavilySearchConfig) {
  const apiKey = requireKey(config?.apiKey);
  const pkg = await loadTavilyPackage();
  
  switch (type) {
    case 'search':
      return pkg.tavilySearch({ apiKey, searchDepth: config?.searchDepth, topic: config?.topic });
    case 'extract':
      return pkg.tavilyExtract({ apiKey });
    case 'crawl':
      return pkg.tavilyCrawl({ apiKey });
    case 'map':
      return pkg.tavilyMap({ apiKey });
    default:
      return pkg.tavilySearch({ apiKey });
  }
}

/**
 * Factory functions for registry
 */
export function createTavilySearchTool(config?: TavilySearchConfig): PraisonTool<unknown, unknown> {
  return tavilySearch(config) as PraisonTool<unknown, unknown>;
}

export function createTavilyExtractTool(config?: TavilyExtractConfig): PraisonTool<unknown, unknown> {
  return tavilyExtract(config) as PraisonTool<unknown, unknown>;
}

export function createTavilyCrawlTool(config?: TavilyCrawlConfig): PraisonTool<unknown, unknown> {
  return tavilyCrawl(config) as PraisonTool<unknown, unknown>;
}
