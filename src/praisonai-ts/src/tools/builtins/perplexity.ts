/**
 * Perplexity Search Tool
 * 
 * Web search with real-time results powered by Perplexity.
 * Calls Perplexity's search API; no package is needed.
 */

import type { ToolMetadata, PraisonTool, ToolExecutionContext } from '../registry/types';
import { MissingEnvVarError } from '../registry/types';
import { fetchJson } from '../../utils/fetch-json';

export const PERPLEXITY_METADATA: ToolMetadata = {
  id: 'perplexity',
  displayName: 'Perplexity Search',
  description: 'Web search with real-time results and advanced filtering powered by Perplexity',
  tags: ['search', 'web', 'realtime'],
  requiredEnv: ['PERPLEXITY_API_KEY'],
  optionalEnv: [],
  install: {
    npm: 'npm install @perplexity-ai/ai-sdk',
    pnpm: 'pnpm add @perplexity-ai/ai-sdk',
    yarn: 'yarn add @perplexity-ai/ai-sdk',
    bun: 'bun add @perplexity-ai/ai-sdk',
  },
  docsSlug: 'tools/perplexity',
  capabilities: {
    search: true,
  },
  packageName: '@perplexity-ai/ai-sdk',
  needsPackage: false,
};

export interface PerplexitySearchConfig {
  maxResults?: number;
  recencyFilter?: 'hour' | 'day' | 'week' | 'month' | 'year';
  domainFilter?: string[];
}

export interface PerplexitySearchInput {
  query: string;
}

export interface PerplexitySearchResult {
  results: Array<{
    title: string;
    url: string;
    snippet: string;
  }>;
  answer?: string;
}

/**
 * Create a Perplexity Search tool
 */
export function perplexitySearch(config?: PerplexitySearchConfig): PraisonTool<PerplexitySearchInput, PerplexitySearchResult> {
  return {
    name: 'perplexitySearch',
    description: 'Search the web using Perplexity for real-time information and answers.',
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
    execute: async (input: PerplexitySearchInput, context?: ToolExecutionContext): Promise<PerplexitySearchResult> => {
      const key = process.env.PERPLEXITY_API_KEY;
      if (!key) {
        throw new MissingEnvVarError(
          PERPLEXITY_METADATA.id,
          'PERPLEXITY_API_KEY',
          PERPLEXITY_METADATA.docsSlug
        );
      }
      return fetchJson<PerplexitySearchResult>('Perplexity', 'https://api.perplexity.ai/search', {
        headers: {
          authorization: `Bearer ${key}`,
          'X-Pplx-Integration': 'praisonai',
        },
        body: {
          query: input.query,
          max_results: config?.maxResults,
          search_recency_filter: config?.recencyFilter,
          search_domain_filter: config?.domainFilter?.length ? config.domainFilter : undefined,
        },
        signal: context?.signal,
      });
    },
  };
}

/**
 * Factory function for registry
 */
export function createPerplexitySearchTool(config?: PerplexitySearchConfig): PraisonTool<unknown, unknown> {
  return perplexitySearch(config) as PraisonTool<unknown, unknown>;
}
