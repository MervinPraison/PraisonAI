/**
 * Web search over plain HTTP, no package needed: internet_search (DuckDuckGo, no
 * key), searxng_search (your own SearxNG server) and search_web, which uses the
 * best provider that is set up and falls back to the next one. Same names,
 * arguments and order as Python (`tools/web_search.py`). You.com is not included.
 */
import { tool, type ToolContext } from '../decorator';
import { searchParallel } from '../builtins/parallel';
import { fetchJson, fetchText } from '../../utils/fetch-json';
import { wait } from '../../llm/retry';
import { decodeEntities } from './html';
import { fields } from './workspace';

export interface SearchHit {
  title: string;
  url: string;
  snippet: string;
}

const DUCKDUCKGO_URL = 'https://html.duckduckgo.com/html/';
const SEARXNG_URL = 'http://localhost:32768/search';

const plain = (html: string): string => decodeEntities(html.replace(/<[^<>]*>/g, '')).replace(/\s+/g, ' ').trim();

/** The address behind DuckDuckGo's own link, or undefined for an advertisement. */
function target(href: string): string | undefined {
  try {
    const url = new URL(decodeEntities(href), DUCKDUCKGO_URL);
    if (!/(^|\.)duckduckgo\.com$/.test(url.hostname)) return url.href;
    const real = url.pathname === '/l/' ? url.searchParams.get('uddg') : null;
    return real && /^https?:/.test(real) && !real.startsWith('https://duckduckgo.com/y.js') ? real : undefined;
  } catch {
    return undefined;
  }
}

async function duckduckgo(query: string, limit: number, signal?: AbortSignal): Promise<SearchHit[]> {
  const { status, text: html } = await fetchText('DuckDuckGo', DUCKDUCKGO_URL, {
    method: 'POST',
    headers: {
      'user-agent': 'Mozilla/5.0 (compatible; PraisonAI/1.0; +http://praisonai.com/bot)',
      'content-type': 'application/x-www-form-urlencoded',
    },
    body: new URLSearchParams({ q: query, b: '', l: 'us-en' }).toString(),
    signal,
    timeoutMs: 20_000,
  });
  // Too many searches: a page with a puzzle instead of results, with status 202.
  if (status !== 200 || /anomaly-modal|challenge-form/.test(html)) {
    throw new Error(`DuckDuckGo refused the search (status ${status}). Try again later, or use a provider with a key.`);
  }
  const hits: SearchHit[] = [];
  // One block for each result. A split block is short, so these patterns stay fast.
  for (const block of html.split(/<div[^<>]{0,200}class="[^"<>]{0,200}result__body[^<>]{0,200}>/).slice(1)) {
    const link = /<a[^<>]*class="result__a"[^<>]*>/.exec(block);
    const href = link && /href="([^"]*)"/.exec(link[0]);
    const url = href && target(href[1]);
    if (!url) continue;
    const after = block.slice(link.index + link[0].length);
    const end = after.indexOf('</a>');
    const text = /<(\w+)[^<>]*class="result__snippet"[^<>]*>/.exec(after);
    const body = text ? after.slice(text.index + text[0].length) : '';
    const close = text ? body.indexOf(`</${text[1]}>`) : -1;
    hits.push({ title: plain(after.slice(0, end < 0 ? 0 : end)), url, snippet: plain(body.slice(0, close < 0 ? 0 : close)) });
    if (hits.length >= limit) break;
  }
  return hits;
}

async function searxng(query: string, limit: number, signal?: AbortSignal, server?: string): Promise<SearchHit[]> {
  const url = new URL(server || process.env.SEARXNG_URL || SEARXNG_URL);
  if (url.pathname === '/') url.pathname = '/search';
  for (const [name, value] of Object.entries({ q: query, format: 'json', engines: 'google,bing,duckduckgo', safesearch: '1' })) {
    url.searchParams.set(name, value);
  }
  const { results = [] } = await fetchJson('SearxNG', url.href, { signal, timeoutMs: 10_000 });
  return results.slice(0, limit).map((hit: any) => ({ title: hit.title ?? '', url: hit.url ?? '', snippet: hit.content ?? '' }));
}

async function tavily(query: string, limit: number, signal?: AbortSignal): Promise<SearchHit[]> {
  const depth = process.env.TAVILY_SEARCH_DEPTH?.toLowerCase() === 'advanced' ? 'advanced' : 'basic';
  const { results = [] } = await fetchJson('Tavily', 'https://api.tavily.com/search', {
    headers: { authorization: `Bearer ${process.env.TAVILY_API_KEY}` },
    body: { query, max_results: limit, search_depth: depth },
    signal,
  });
  return results.map((hit: any) => ({ title: hit.title ?? '', url: hit.url ?? '', snippet: hit.content ?? '' }));
}

async function brave(query: string, limit: number, signal?: AbortSignal): Promise<SearchHit[]> {
  const parameters = new URLSearchParams({ q: query, count: String(Math.min(20, limit)), result_filter: 'web' });
  const { web } = await fetchJson('Brave Search', `https://api.search.brave.com/res/v1/web/search?${parameters}`, {
    headers: { 'x-subscription-token': process.env.BRAVE_API_KEY! },
    signal,
  });
  return (web?.results ?? []).map((hit: any) => ({
    title: plain(hit.title ?? ''),
    url: hit.url ?? '',
    snippet: [hit.description ?? '', ...(hit.extra_snippets ?? [])].map(plain).join('\n').trim(),
  }));
}

async function exa(query: string, limit: number, signal?: AbortSignal): Promise<SearchHit[]> {
  const { results = [] } = await fetchJson('Exa', 'https://api.exa.ai/search', {
    headers: { 'x-api-key': process.env.EXA_API_KEY! },
    body: { query, numResults: limit, contents: { text: { maxCharacters: 2000 } } },
    signal,
  });
  return results.map((hit: any) => ({ title: hit.title ?? '', url: hit.url ?? '', snippet: hit.text ?? '' }));
}

const parallel = async (query: string, limit: number, signal?: AbortSignal): Promise<SearchHit[]> =>
  (await searchParallel(query, { maxResults: limit }, signal)).results.map(({ title, url, content = '' }) => ({ title, url, snippet: content }));

type Search = (query: string, limit: number, signal?: AbortSignal, searxngUrl?: string) => Promise<SearchHit[]>;

/** In the order they are tried. One with a key is used only when the key is set. */
const PROVIDERS: Record<string, { key?: string; search: Search } | undefined> = {
  tavily: { key: 'TAVILY_API_KEY', search: tavily },
  brave: { key: 'BRAVE_API_KEY', search: brave },
  exa: { key: 'EXA_API_KEY', search: exa },
  duckduckgo: { search: duckduckgo },
  searxng: { search: searxng },
  // Only when asked for, as in Python.
  parallel: { search: parallel },
};
const NAMES = Object.keys(PROVIDERS);
const isSetUp = (name: string): boolean => !PROVIDERS[name]?.key || Boolean(process.env[PROVIDERS[name]!.key!]);

export interface WebSearchConfig {
  /** Which to use, in order: tavily, brave, exa, duckduckgo, searxng, parallel. Default: every one that is set up, except parallel. */
  providers?: string | string[];
  /** Results to return when the model does not say. Default: 5 */
  maxResults?: number;
  /** Address of your SearxNG server. Default: SEARXNG_URL, or http://localhost:32768/search */
  searxngUrl?: string;
}

/** The search_web tool, for `tools: [webSearch({ providers: ['brave', 'duckduckgo'] })]`. */
export function webSearch(config: WebSearchConfig = {}) {
  const parse = (given: string | string[]) => [given].flat().flatMap((names) => names.split(',')).map((name) => name.trim().toLowerCase()).filter(Boolean);
  const chosen = config.providers === undefined ? undefined : parse(config.providers);
  const unknown = chosen?.filter((name) => !NAMES.includes(name)) ?? [];
  if (unknown.length > 0) throw new Error(`Unknown web search provider "${unknown[0]}". Available: ${NAMES.join(', ')}.`);

  return tool({
    name: 'search_web',
    category: 'web',
    restartSafe: true,
    description: 'Search the web. Returns the title, address and a snippet of each result.',
    parameters: fields({ query: ['string', 'What to search for'], 'max_results?': ['integer', `Default: ${config.maxResults ?? 5}`] }),
    execute: async ({ query, max_results = config.maxResults ?? 5 }: { query: string; max_results?: number }, context) => {
      const wanted = chosen ?? parse(process.env.WEB_SEARCH_PROVIDER ?? '').filter((name) => NAMES.includes(name));
      const names = wanted.length > 0 ? wanted : NAMES.filter((name) => name !== 'parallel' && isSetUp(name));
      const limit = limitOf(max_results);
      const failed: string[] = [];
      for (const name of names) {
        const { key, search } = PROVIDERS[name]!;
        if (!isSetUp(name)) {
          failed.push(`${name}: ${key} is not set`);
          continue;
        }
        try {
          const hits = await search(query, limit, context?.signal, config.searxngUrl);
          if (hits.length > 0) return hits.slice(0, limit).map((hit) => ({ ...hit, provider: name }));
          failed.push(`${name}: no results`);
        } catch (error) {
          context?.signal?.throwIfAborted();
          failed.push(`${name}: ${(error as Error).message}`);
        }
      }
      if (failed.every((reason) => reason.endsWith(': no results'))) return [];
      throw new Error(`The web search failed. ${failed.join('; ')}`);
    },
  });
}

const limitOf = (given: number) => Math.min(20, Math.max(1, Math.trunc(given) || 5));

/** Try again after a failure, waiting 1 s, then 2 s and so on. */
async function retrying(retries: number, context: ToolContext | undefined, search: () => Promise<SearchHit[]>): Promise<SearchHit[]> {
  for (let attempt = 0; ; attempt++) {
    try {
      return await search();
    } catch (error) {
      context?.signal?.throwIfAborted();
      if (attempt >= Math.min(5, Math.max(0, retries))) throw error;
      await wait(1000 * 2 ** attempt, context?.signal);
    }
  }
}

export function webSearchTools() {
  const query: [string, string] = ['string', 'What to search for'];
  const limit: [string, string] = ['integer', 'How many results. Default: 5'];
  const internetSearch = (name: string) => tool({
    name,
    category: 'web',
    restartSafe: true,
    description: 'Search the internet with DuckDuckGo. Returns the title, address and a snippet of each result.',
    parameters: fields({ query, 'max_results?': limit, 'retries?': ['integer', 'How often to try again after a failure. Default: 1'] }),
    execute: ({ query, max_results = 5, retries = 1 }: { query: string; max_results?: number; retries?: number }, context) =>
      retrying(retries, context, () => duckduckgo(query, limitOf(max_results), context?.signal)),
  });
  return {
    internet_search: internetSearch('internet_search'),
    duckduckgo: internetSearch('duckduckgo'),
    searxng_search: tool({
      name: 'searxng_search',
      category: 'web',
      restartSafe: true,
      description: 'Search the internet with a SearxNG server. Returns the title, address and a snippet of each result.',
      parameters: fields({ query, 'max_results?': limit }),
      execute: ({ query, max_results = 5 }: { query: string; max_results?: number }, context) =>
        searxng(query, limitOf(max_results), context?.signal),
    }),
    search_web: webSearch(),
  };
}
