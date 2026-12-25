/**
 * fastCRW Tool
 *
 * Web scraping, crawling, and content extraction.
 * Firecrawl-compatible web scraper; single binary; self-host or cloud.
 * Reuses @mendable/firecrawl-js pointed at the fastCRW API.
 */

import type { ToolMetadata, PraisonTool } from '../registry/types';
import { crawlSite, scrapePage } from './firecrawl';

/** Default fastCRW cloud base URL. Override via CRW_API_URL for self-host. */
const DEFAULT_CRW_API_URL = 'https://fastcrw.com/api';

export const CRW_METADATA: ToolMetadata = {
  id: 'crw',
  displayName: 'fastCRW',
  description: 'Firecrawl-compatible web scraping, crawling, and content extraction for LLM-ready data',
  tags: ['scrape', 'crawl', 'extract', 'web'],
  requiredEnv: ['CRW_API_KEY'],
  optionalEnv: ['CRW_API_URL'],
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

export interface CrwScrapeConfig {
  /** Default: the variable CRW_API_KEY. */
  apiKey?: string;
  formats?: ('markdown' | 'html' | 'rawHtml' | 'links' | 'screenshot')[];
  onlyMainContent?: boolean;
  includeTags?: string[];
  excludeTags?: string[];
  waitFor?: number;
}

export interface CrwCrawlConfig {
  /** Default: the variable CRW_API_KEY. */
  apiKey?: string;
  limit?: number;
  maxDepth?: number;
  includePaths?: string[];
  excludePaths?: string[];
  allowBackwardLinks?: boolean;
  allowExternalLinks?: boolean;
}

export interface CrwScrapeInput {
  url: string;
}

export interface CrwCrawlInput {
  url: string;
}

export interface CrwScrapeResult {
  content: string;
  markdown?: string;
  html?: string;
  /** The page as it was sent, before fastCRW cleaned it. */
  rawHtml?: string;
  /** Address of the picture. */
  screenshot?: string;
  links?: string[];
  metadata?: Record<string, unknown>;
}

export interface CrwCrawlResult {
  pages: Array<{
    url: string;
    content: string;
    markdown?: string;
  }>;
}

const apiUrl = () => process.env.CRW_API_URL || DEFAULT_CRW_API_URL;

/**
 * Create a fastCRW Scrape tool.
 *
 * Scrapes a single web page using the Firecrawl-compatible fastCRW API,
 * returning LLM-ready content in markdown and optionally HTML, links, and metadata.
 *
 * @param config - Optional scraping configuration (formats, content filters, wait time).
 * @returns A PraisonTool that scrapes a single web page.
 *
 * @example
 * ```typescript
 * import { crwScrape } from 'praisonai';
 *
 * const scraper = crwScrape({ formats: ['markdown', 'links'], onlyMainContent: true });
 * const result = await scraper.execute({ url: 'https://example.com' });
 * console.log(result.content);
 * ```
 */
export function crwScrape(config?: CrwScrapeConfig): PraisonTool<CrwScrapeInput, CrwScrapeResult> {
  return {
    name: 'crwScrape',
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
    execute: async (input) => scrapePage(CRW_METADATA, input.url, config, apiUrl()),
  };
}

/**
 * Create a fastCRW Crawl tool.
 *
 * Crawls a website starting from a URL, following links and extracting content
 * from multiple pages using the Firecrawl-compatible fastCRW API.
 *
 * @param config - Optional crawl configuration (depth limits, path filters, link policies).
 * @returns A PraisonTool that crawls a website and extracts content from multiple pages.
 *
 * @example
 * ```typescript
 * import { crwCrawl } from 'praisonai';
 *
 * const crawler = crwCrawl({ limit: 10, maxDepth: 2, includePaths: ['/docs'] });
 * const result = await crawler.execute({ url: 'https://example.com' });
 * console.log(result.pages.length, 'pages crawled');
 * ```
 */
export function crwCrawl(config?: CrwCrawlConfig): PraisonTool<CrwCrawlInput, CrwCrawlResult> {
  return {
    name: 'crwCrawl',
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
    execute: async (input) => crawlSite(CRW_METADATA, input.url, config, apiUrl()),
  };
}

/**
 * Factory functions for registry
 */
export function createCrwScrapeTool(config?: CrwScrapeConfig): PraisonTool<unknown, unknown> {
  return crwScrape(config) as PraisonTool<unknown, unknown>;
}

export function createCrwCrawlTool(config?: CrwCrawlConfig): PraisonTool<unknown, unknown> {
  return crwCrawl(config) as PraisonTool<unknown, unknown>;
}
