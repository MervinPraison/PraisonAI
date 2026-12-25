/**
 * Firecrawl Tool
 * 
 * Web scraping, crawling, and content extraction.
 * Package: @mendable/firecrawl-js
 */

import type { ToolMetadata, PraisonTool } from '../registry/types';
import { MissingDependencyError, MissingEnvVarError } from '../registry/types';
import { isMissingPackage } from '../../utils/optional-import';

export const FIRECRAWL_METADATA: ToolMetadata = {
  id: 'firecrawl',
  displayName: 'Firecrawl',
  description: 'Web scraping, crawling, and content extraction for LLM-ready data',
  tags: ['scrape', 'crawl', 'extract', 'web'],
  requiredEnv: ['FIRECRAWL_API_KEY'],
  optionalEnv: [],
  install: {
    npm: 'npm install @mendable/firecrawl-js',
    pnpm: 'pnpm add @mendable/firecrawl-js',
    yarn: 'yarn add @mendable/firecrawl-js',
    bun: 'bun add @mendable/firecrawl-js',
  },
  docsSlug: 'tools/firecrawl',
  capabilities: {
    crawl: true,
    extract: true,
  },
  packageName: '@mendable/firecrawl-js',
};

export interface FirecrawlScrapeConfig {
  /** Default: the variable FIRECRAWL_API_KEY. */
  apiKey?: string;
  formats?: ('markdown' | 'html' | 'rawHtml' | 'links' | 'screenshot')[];
  onlyMainContent?: boolean;
  includeTags?: string[];
  excludeTags?: string[];
  waitFor?: number;
}

export interface FirecrawlCrawlConfig {
  /** Default: the variable FIRECRAWL_API_KEY. */
  apiKey?: string;
  limit?: number;
  maxDepth?: number;
  includePaths?: string[];
  excludePaths?: string[];
  allowBackwardLinks?: boolean;
  allowExternalLinks?: boolean;
}

export interface FirecrawlScrapeInput {
  url: string;
}

export interface FirecrawlCrawlInput {
  url: string;
}

export interface FirecrawlScrapeResult {
  content: string;
  markdown?: string;
  html?: string;
  /** The page as it was sent, before Firecrawl cleaned it. */
  rawHtml?: string;
  /** Address of the picture. */
  screenshot?: string;
  links?: string[];
  metadata?: Record<string, unknown>;
}

export interface FirecrawlCrawlResult {
  pages: Array<{
    url: string;
    content: string;
    markdown?: string;
  }>;
}

/** One page, as every version of the package returns it. */
interface FirecrawlDocument {
  markdown?: string;
  html?: string;
  /** The page as it was sent, before Firecrawl cleaned it. */
  rawHtml?: string;
  /** Address of the picture. */
  screenshot?: string;
  links?: string[];
  metadata?: Record<string, unknown>;
}

/** The client: `scrape` and `crawl` since version 2 of the API, `scrapeUrl` and `crawlUrl` before. */
interface FirecrawlClient {
  scrape?(url: string, options?: object): Promise<FirecrawlDocument>;
  crawl?(url: string, options?: object): Promise<{ status?: string; data?: FirecrawlDocument[] }>;
  scrapeUrl(url: string, options?: object): Promise<FirecrawlDocument & { success?: boolean; error?: string }>;
  crawlUrl(url: string, options?: object): Promise<{ success?: boolean; error?: string; status?: string; data?: FirecrawlDocument[] }>;
}

/** A client for Firecrawl, or for the service of `metadata` that speaks its API at `apiUrl`. */
async function firecrawlClient(metadata: ToolMetadata, key?: string, apiUrl?: string): Promise<FirecrawlClient> {
  const [keyName] = metadata.requiredEnv;
  const apiKey = key || process.env[keyName];
  if (!apiKey) throw new MissingEnvVarError(metadata.id, keyName, metadata.docsSlug);
  let pkg: { default: unknown };
  try {
    pkg = await import('@mendable/firecrawl-js') as unknown as typeof pkg;
  } catch (error) {
    if (!isMissingPackage(error, metadata.packageName)) throw error;
    throw new MissingDependencyError(metadata.id, metadata.packageName, metadata.install, metadata.requiredEnv, metadata.docsSlug);
  }
  const Client = pkg.default as new (options: { apiKey: string; apiUrl?: string }) => FirecrawlClient;
  return new Client({ apiKey, ...(apiUrl && { apiUrl }) });
}

export async function scrapePage(metadata: ToolMetadata, url: string, config: FirecrawlScrapeConfig = {}, apiUrl?: string): Promise<FirecrawlScrapeResult> {
  const { apiKey, ...options } = config;
  const client = await firecrawlClient(metadata, apiKey, apiUrl);
  const page = client.scrape ? await client.scrape(url, options) : checked(await client.scrapeUrl(url, options));
  const { markdown, html, rawHtml, screenshot, links, metadata: about } = page;
  return { content: markdown || '', markdown, html, rawHtml, screenshot, links, metadata: about };
}

export async function crawlSite(metadata: ToolMetadata, url: string, config: FirecrawlCrawlConfig = {}, apiUrl?: string): Promise<FirecrawlCrawlResult> {
  const { apiKey, ...options } = config;
  const client = await firecrawlClient(metadata, apiKey, apiUrl);
  const { maxDepth, allowBackwardLinks, ...rest } = options;
  const job = client.crawl
    ? await client.crawl(url, {
      ...rest,
      ...(maxDepth !== undefined && { maxDiscoveryDepth: maxDepth }),
      ...(allowBackwardLinks !== undefined && { crawlEntireDomain: allowBackwardLinks }),
    })
    : checked(await client.crawlUrl(url, options));
  const pages = (job.data || []).map(({ markdown, metadata: about }) => ({
    url: String(about?.sourceURL ?? about?.url ?? ''),
    content: markdown || '',
    markdown,
  }));
  if (pages.length === 0 && job.status && job.status !== 'completed') throw new Error(`${metadata.displayName}: the crawl of ${url} ended as ${job.status}`);
  return { pages };
}

/** Version 1 of the package returns some errors instead of throwing them. */
function checked<T extends { success?: boolean; error?: string }>(answer: T): T {
  if (answer.success === false) throw new Error(answer.error || 'Firecrawl answered without a result');
  return answer;
}

/**
 * Create a Firecrawl Scrape tool
 */
export function firecrawlScrape(config?: FirecrawlScrapeConfig): PraisonTool<FirecrawlScrapeInput, FirecrawlScrapeResult> {
  return {
    name: 'firecrawlScrape',
    description: 'Scrape a single web page and extract its content in LLM-ready format.',
    parameters: {
      type: 'object',
      properties: {
        url: {
          type: 'string',
          description: 'The URL to scrape',
        },
      },
      required: ['url'],
    },
    execute: async (input) => scrapePage(FIRECRAWL_METADATA, input.url, config),
  };
}

/**
 * Create a Firecrawl Crawl tool
 */
export function firecrawlCrawl(config?: FirecrawlCrawlConfig): PraisonTool<FirecrawlCrawlInput, FirecrawlCrawlResult> {
  return {
    name: 'firecrawlCrawl',
    description: 'Crawl a website and extract content from multiple pages.',
    parameters: {
      type: 'object',
      properties: {
        url: {
          type: 'string',
          description: 'The starting URL to crawl',
        },
      },
      required: ['url'],
    },
    execute: async (input) => crawlSite(FIRECRAWL_METADATA, input.url, config),
  };
}

/**
 * Factory functions for registry
 */
export function createFirecrawlScrapeTool(config?: FirecrawlScrapeConfig): PraisonTool<unknown, unknown> {
  return firecrawlScrape(config) as PraisonTool<unknown, unknown>;
}

export function createFirecrawlCrawlTool(config?: FirecrawlCrawlConfig): PraisonTool<unknown, unknown> {
  return firecrawlCrawl(config) as PraisonTool<unknown, unknown>;
}
