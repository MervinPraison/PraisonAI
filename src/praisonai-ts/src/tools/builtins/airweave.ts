/**
 * Airweave Tool
 * 
 * Context retrieval and semantic search across connected data sources.
 * Calls the search API of Airweave with AIRWEAVE_API_KEY. No package is needed.
 */

import type { ToolMetadata, PraisonTool, ToolExecutionContext } from '../registry/types';
import { MissingEnvVarError } from '../registry/types';
import { fetchJson } from '../../utils/fetch-json';

export const AIRWEAVE_METADATA: ToolMetadata = {
  id: 'airweave',
  displayName: 'Airweave',
  description: 'Context retrieval and semantic search across connected data sources for RAG applications',
  tags: ['rag', 'semantic-search', 'retrieval', 'context'],
  requiredEnv: ['AIRWEAVE_API_KEY'],
  optionalEnv: ['AIRWEAVE_COLLECTION', 'AIRWEAVE_BASE_URL'],
  install: {
    npm: 'npm install @airweave/sdk',
    pnpm: 'pnpm add @airweave/sdk',
    yarn: 'yarn add @airweave/sdk',
    bun: 'bun add @airweave/sdk',
  },
  docsSlug: 'tools/airweave',
  capabilities: {
    rag: true,
    search: true,
  },
  packageName: '@airweave/sdk',
  needsPackage: false,
};

export interface AirweaveSearchConfig {
  /** The readable id of the collection to search. Default: AIRWEAVE_COLLECTION, or the only one the account has. */
  collection?: string;
  /** Default: 10 */
  limit?: number;
  /** The same as `limit`. */
  numResults?: number;
  /** Leave out results with a lower score. */
  threshold?: number;
  /** Only results from these sources, by their short name, such as `notion`. */
  sources?: string[];
}

export interface AirweaveSearchInput {
  query: string;
}

export interface AirweaveSearchResult {
  results: Array<{
    title?: string;
    content: string;
    source: string;
    url?: string;
    score: number;
    metadata?: Record<string, unknown>;
  }>;
}

/** One result of the API, as far as it is used here. */
interface AirweaveHit {
  name?: string;
  relevance_score?: number;
  textual_representation?: string;
  web_url?: string;
  url?: string | null;
  airweave_system_metadata?: { source_name?: string } & Record<string, unknown>;
}

async function searchAirweave(query: string, config: AirweaveSearchConfig, signal?: AbortSignal): Promise<AirweaveSearchResult> {
  const key = process.env.AIRWEAVE_API_KEY;
  if (!key) throw new MissingEnvVarError(AIRWEAVE_METADATA.id, 'AIRWEAVE_API_KEY', AIRWEAVE_METADATA.docsSlug);
  const base = (process.env.AIRWEAVE_BASE_URL || 'https://api.airweave.ai').replace(/\/+$/, '');
  const call = { headers: { 'x-api-key': key }, signal };

  let collection = config.collection ?? process.env.AIRWEAVE_COLLECTION;
  if (!collection) {
    const known = await fetchJson<Array<{ readable_id: string }>>('Airweave', `${base}/collections`, call);
    if (known.length !== 1) {
      throw new Error(
        'Say which Airweave collection to search: airweaveSearch({ collection }) or AIRWEAVE_COLLECTION. ' +
          `This account has ${known.length ? known.slice(0, 10).map((one) => one.readable_id).join(', ') : 'none'}.`,
      );
    }
    collection = known[0].readable_id;
  }

  const { results } = await fetchJson<{ results?: AirweaveHit[] }>('Airweave', `${base}/collections/${encodeURIComponent(collection)}/search/classic`, {
    ...call,
    body: {
      query,
      limit: config.limit ?? config.numResults ?? 10,
      ...(config.sources?.length && {
        filter: [{ conditions: [{ field: 'airweave_system_metadata.source_name', operator: 'in', value: config.sources }] }],
      }),
    },
  });
  if (!Array.isArray(results)) throw new Error('Airweave answered without results');
  return {
    results: results
      .map((hit) => ({
        title: hit.name ?? '',
        content: hit.textual_representation ?? '',
        source: hit.airweave_system_metadata?.source_name ?? '',
        ...((hit.web_url || hit.url) && { url: (hit.web_url || hit.url)! }),
        score: hit.relevance_score ?? 0,
        ...(hit.airweave_system_metadata && { metadata: hit.airweave_system_metadata }),
      }))
      .filter((result) => config.threshold === undefined || result.score >= config.threshold),
  };
}

/**
 * Create an Airweave Search tool
 */
export function airweaveSearch(config?: AirweaveSearchConfig): PraisonTool<AirweaveSearchInput, AirweaveSearchResult> {
  return {
    name: 'airweaveSearch',
    description: 'Search across connected data sources using semantic search. Returns relevant context for RAG applications.',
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
    execute: async (input: AirweaveSearchInput, context?: ToolExecutionContext): Promise<AirweaveSearchResult> => {
      return searchAirweave(input.query, config ?? {}, context?.signal);
    },
  };
}

/**
 * Factory function for registry
 */
export function createAirweaveSearchTool(config?: AirweaveSearchConfig): PraisonTool<unknown, unknown> {
  return airweaveSearch(config) as PraisonTool<unknown, unknown>;
}
