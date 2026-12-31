/** Web search and scraping tools, against a local server that speaks each service's own protocol. */
import { startService, type ServiceAnswer, type ServiceRequest } from '../../helpers/reroute-fetch';
import { processorTime } from '../../helpers/wait';
import { loadTools } from '../../../src/agent/features/toolsets';
import { loadWebSearchTool } from '../../../src/agent/features/web-search';
import { webSearch } from '../../../src/tools/local/web-search';
import { readPage } from '../../../src/tools/local/html';
import { parallelSearch } from '../../../src/tools/builtins/parallel';
import { perplexitySearch } from '../../../src/tools/builtins/perplexity';
import { tavilyCrawl, tavilyExtract, tavilySearch } from '../../../src/tools/builtins/tavily';
import { airweaveSearch } from '../../../src/tools/builtins/airweave';

const KEYS = ['TAVILY_API_KEY', 'BRAVE_API_KEY', 'EXA_API_KEY', 'PARALLEL_API_KEY', 'AIRWEAVE_API_KEY', 'AIRWEAVE_COLLECTION', 'PERPLEXITY_API_KEY', 'SEARXNG_URL', 'WEB_SEARCH_PROVIDER', 'ALLOW_LOCAL_CRAWL'];
const HOSTS = ['html.duckduckgo.com', 'api.tavily.com', 'api.perplexity.ai', 'api.search.brave.com', 'api.exa.ai', 'api.parallel.ai', 'search.parallel.ai', 'api.airweave.ai'];
let service: Awaited<ReturnType<typeof startService>> | undefined;
const serve = async (handler: (request: ServiceRequest) => ServiceAnswer) => (service = await startService(handler, HOSTS));

beforeEach(() => KEYS.forEach((key) => delete process.env[key]));
afterEach(async () => {
  KEYS.forEach((key) => delete process.env[key]);
  await service?.close();
  service = undefined;
});

const DUCK = `<html><body><div id="links" class="results">
<div class="result results_links results_links_deep result--ad "><div class="links_main links_deep result__body">
  <h2 class="result__title"><a rel="nofollow" class="result__a" href="https://duckduckgo.com/y.js?ad_domain=x.com">Ad</a></h2></div></div>
<div class="result results_links results_links_deep web-result "><div class="links_main links_deep result__body">
  <h2 class="result__title"><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa%3Fb%3D1%26c&amp;rut=ab">First &amp; <b>best</b></a></h2>
  <a class="result__snippet" href="//duckduckgo.com/l/?uddg=x">A <b>snippet</b> &#x27;here&#x27;</a></div></div>
<div class="result web-result"><div class="links_main result__body">
  <h2 class="result__title"><a rel="nofollow" class="result__a" href="https://example.org/">Second</a></h2></div></div>
</div></body></html>`;

describe('keyless web search', () => {
  it('internet_search reads the results of DuckDuckGo', async () => {
    const { requests } = await serve(() => ({ body: DUCK }));
    const { internet_search } = await loadTools('web') as any;
    expect(await internet_search.execute({ query: 'cats & dogs' })).toEqual([
      { title: 'First & best', url: 'https://example.com/a?b=1&c', snippet: "A snippet 'here'" },
      { title: 'Second', url: 'https://example.org/', snippet: '' },
    ]);
    expect(requests[0]).toMatchObject({ method: 'POST', host: 'html.duckduckgo.com', path: '/html/' });
    expect(new URLSearchParams(requests[0].body).get('q')).toBe('cats & dogs');
    expect(await internet_search.execute({ query: 'x', max_results: 1 })).toHaveLength(1);
  });

  it('says so when DuckDuckGo blocks the search', async () => {
    await serve(() => ({ status: 202, body: '<div class="anomaly-modal"></div>' }));
    const { internet_search } = await loadTools(['internet_search']) as any;
    await expect(internet_search.execute({ query: 'x', retries: 0 })).rejects.toThrow(/DuckDuckGo refused/);
  });

  it('searxng_search asks your own server', async () => {
    const { requests, url } = await serve(() => ({ body: { results: [{ title: 'T', url: 'https://t', content: 'C' }] } }));
    process.env.SEARXNG_URL = url;
    const { searxng_search } = await loadTools(['searxng_search']) as any;
    expect(await searxng_search.execute({ query: 'q' })).toEqual([{ title: 'T', url: 'https://t', snippet: 'C' }]);
    expect([requests[0].path, Object.fromEntries(requests[0].query)]).toEqual(['/search', { q: 'q', format: 'json', engines: 'google,bing,duckduckgo', safesearch: '1' }]);
  });

  it('parallelSearch without a key uses the public MCP server', async () => {
    const { requests } = await serve(({ method, body }) => {
      if (method !== 'POST') return { status: 405 };
      const message = JSON.parse(body);
      const answer = (result: object) => ({ body: { jsonrpc: '2.0', id: message.id, result } });
      if (message.method === 'initialize') return answer({ protocolVersion: message.params.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: 'p', version: '1' } });
      if (message.method === 'tools/call') {
        return answer({ content: [{ type: 'text', text: JSON.stringify({ results: [{ title: 'T', url: 'https://t', excerpts: ['a', 'b'] }, { title: 'no url' }] }) }] });
      }
      return { status: 202, body: '' };
    });
    expect(await parallelSearch().execute({ query: 'q' })).toEqual({ results: [{ title: 'T', url: 'https://t', content: 'a\nb' }] });
    const call = requests.map(({ body }) => body && JSON.parse(body)).find((message) => message?.method === 'tools/call');
    expect(call.params).toMatchObject({ name: 'web_search', arguments: { objective: 'q', search_queries: ['q'] } });
    expect(requests.every(({ host }) => host === 'search.parallel.ai')).toBe(true);
  });
});

describe('web search with a key', () => {
  it('web needs no `process`, which a browser lacks', async () => {
    await loadWebSearchTool(true); // the modules below it are loaded, which needs Node
    const { process } = globalThis;
    try {
      delete (globalThis as any).process;
      expect((await loadWebSearchTool(true))!.name).toBe('search_web');
    } finally {
      globalThis.process = process;
    }
  });

  it('web takes the names of the Python WebConfig', async () => {
    process.env.BRAVE_API_KEY = 'bk';
    const { requests } = await serve(() => ({ body: { web: { results: [{ title: 'B', url: 'https://b', description: 'd' }] } } }));
    const tool = await loadWebSearchTool({ search: true, searchProvider: 'brave', maxResults: 2 });
    expect(await tool!.execute({ query: 'q' })).toEqual([{ title: 'B', url: 'https://b', snippet: 'd', provider: 'brave' }]);
    expect(requests.map(({ host, query }) => [host, query.get('count')])).toEqual([['api.search.brave.com', '2']]);
  });

  it('search_web falls back to the next provider that is set up', async () => {
    Object.assign(process.env, { TAVILY_API_KEY: 'tk', BRAVE_API_KEY: 'bk', EXA_API_KEY: 'ek' });
    const { requests } = await serve(({ host }) => {
      if (host === 'api.tavily.com') return { status: 401, body: { error: 'bad key' } };
      if (host === 'api.search.brave.com') return { body: { web: { results: [] } } };
      return { body: { results: [{ title: 'E', url: 'https://e', text: 'full' }] } };
    });
    expect(await webSearch().execute({ query: 'q', max_results: 3 })).toEqual([{ title: 'E', url: 'https://e', snippet: 'full', provider: 'exa' }]);
    expect(requests.map(({ host }) => host)).toEqual(['api.tavily.com', 'api.search.brave.com', 'api.exa.ai']);
    expect([requests[0].headers.authorization, requests[1].headers['x-subscription-token'], requests[2].headers['x-api-key']]).toEqual(['Bearer tk', 'bk', 'ek']);
    expect([JSON.parse(requests[0].body).max_results, requests[1].query.get('count'), JSON.parse(requests[2].body).numResults]).toEqual([3, '3', 3]);
  });

  it('search_web names every failure, and no key', async () => {
    process.env.TAVILY_API_KEY = 'secret-key';
    await serve(() => ({ status: 500, body: { error: 'down' } }));
    const message = await webSearch({ providers: 'tavily, brave' }).execute({ query: 'q' }).catch((error: Error) => error.message);
    expect(message).toMatch(/tavily: Tavily answered with status 500.*brave: BRAVE_API_KEY is not set/);
    expect(message).not.toContain('secret-key');
    expect(() => webSearch({ providers: 'bogus' })).toThrow(/Unknown web search provider "bogus"/);
  });

  it('parallelSearch and airweaveSearch return results', async () => {
    Object.assign(process.env, { PARALLEL_API_KEY: 'pk', AIRWEAVE_API_KEY: 'ak' });
    const { requests } = await serve(({ host, path }) => {
      if (host === 'api.parallel.ai') return { body: { results: [{ title: 'P', url: 'https://p', excerpts: ['x'] }] } };
      if (path === '/collections') return { body: [{ readable_id: 'docs-1a' }] };
      return { body: { results: [
        { name: 'Plan', relevance_score: 0.9, textual_representation: 'text', web_url: 'https://n', airweave_system_metadata: { source_name: 'notion' } },
        { name: 'Old', relevance_score: 0.1, textual_representation: '', airweave_system_metadata: { source_name: 'slack' } },
      ] } };
    });
    expect(await parallelSearch({ numResults: 7, objective: 'why' }).execute({ query: 'q' })).toEqual({ results: [{ title: 'P', url: 'https://p', content: 'x' }] });
    expect(JSON.parse(requests[0].body)).toEqual({ objective: 'why', search_queries: ['q'], advanced_settings: { max_results: 7 } });
    expect((await airweaveSearch({ sources: ['notion', 'slack'], numResults: 4, threshold: 0.7 }).execute({ query: 'q' })).results)
      .toEqual([{ title: 'Plan', content: 'text', source: 'notion', url: 'https://n', score: 0.9, metadata: { source_name: 'notion' } }]);
    expect(requests[2]).toMatchObject({ path: '/collections/docs-1a/search/classic' });
    expect(requests[2].headers['x-api-key']).toBe('ak');
    expect(JSON.parse(requests[2].body)).toMatchObject({ query: 'q', limit: 4, filter: [{ conditions: [{ operator: 'in', value: ['notion', 'slack'] }] }] });
  });

  it('airweaveSearch asks for a collection when it cannot know', async () => {
    process.env.AIRWEAVE_API_KEY = 'ak';
    await serve(() => ({ body: [{ readable_id: 'a' }, { readable_id: 'b' }] }));
    await expect(airweaveSearch().execute({ query: 'q' })).rejects.toThrow(/which Airweave collection.*a, b/);
  });
});

describe('scraping', () => {
  const PAGES: Record<string, string> = {
    '/': `<!doctype html><html><head><title>Home &amp; more</title><meta name="description" content="About"><style>p{}</style></head>
      <body><script>var a = "<a href='/no'>no</a>";</script><p>Hello <b>wor</b>ld</p><!-- <a href="/hidden">x</a> -->
      <a href="/a#part" title="t">Page <i>A</i></a><a href='b'>B</a><a href="https://other.example/">Other</a><a href="mailto:x@y.z">Mail</a>
      <img src="/i.png" alt="I"></body></html>`,
    '/a': '<title>A</title><a href="/">Home</a><a href="/b">B</a>',
    '/b': '<title>B</title>text B',
  };

  it('reads a page, its links, and the pages behind them', async () => {
    const { url } = await serve(({ path }) => (path === '/old' ? { status: 302, headers: { location: '/' } } : path in PAGES ? { body: PAGES[path] } : { status: 404 }));
    process.env.ALLOW_LOCAL_CRAWL = 'true';
    const tools = await loadTools('scraping') as any;
    expect(await tools.scrape_page.execute({ url: `${url}/old`, extract_links: true, extract_images: true })).toMatchObject({
      url: `${url}/`, status_code: 200, title: 'Home & more', content: 'Home & more Hello world Page A B Other Mail',
      meta_tags: { description: 'About' }, images: [{ src: `${url}/i.png`, alt: 'I', title: '' }],
      links: [{ url: `${url}/a#part`, text: 'Page A', title: 't' }, { url: `${url}/b` }, { url: 'https://other.example/' }, { url: 'mailto:x@y.z' }],
    });
    expect(await tools.extract_text.execute({ url: `${url}/b` })).toBe('B text B');
    expect((await tools.extract_links.execute({ url })).map((link: any) => link.url)).toEqual([`${url}/a#part`, `${url}/b`]);
    expect((await tools.extract_links.execute({ url, same_domain: false, exclude_patterns: ['/b$'] })).map((link: any) => link.text)).toEqual(['Page A', 'Other']);
    expect((await tools.crawl.execute({ start_url: url, delay: 0 })).map((page: any) => page.title)).toEqual(['Home & more', 'A', 'B']);
    expect(await tools.crawl.execute({ start_url: url, delay: 0, max_pages: 2 })).toHaveLength(2);
    await expect(tools.scrape_page.execute({ url: `${url}/none` })).rejects.toThrow(/status 404/);
  });

  it('does not load from this computer or the local network', async () => {
    const { url, requests } = await serve(() => ({ body: 'secret' }));
    const { scrape_page, crawl } = await loadTools('scraping') as any;
    for (const address of [url, 'http://localhost:1/', 'http://169.254.169.254/', 'file:///etc/passwd']) {
      await expect(scrape_page.execute({ url: address })).rejects.toThrow(/blocked/);
      await expect(crawl.execute({ start_url: address })).rejects.toThrow(/blocked/);
    }
    expect(requests).toHaveLength(0);
  });

  it('a page made to be slow is read in no time', async () => {
    expect(await processorTime(() => {
      for (const piece of ['<a ', '<!--', '<script>', '<a href="', "<a x='", '&', '<', '<a =']) readPage(piece.repeat(100_000), 'http://x/');
      readPage(`<a ${' '.repeat(500_000)}`, 'http://x/');
    })).toBeLessThan(5000);
  });
});

describe('Tavily and Perplexity without their packages', () => {
  it('sends the options and returns the results', async () => {
    const { requests } = await serve(({ host, path }) => {
      if (host === 'api.perplexity.ai') return { body: { id: '1', results: [{ title: 'P', url: 'https://p', snippet: 's' }] } };
      if (path === '/search') return { body: { query: 'q', response_time: 1, images: ['https://i'], results: [{ title: 'T', url: 'https://t', content: 'c', score: 1, raw_content: null }] } };
      return { body: { base_url: 'https://t', results: [{ url: 'https://t/a', raw_content: 'page' }] } };
    });
    process.env.PERPLEXITY_API_KEY = 'pk';
    expect((await perplexitySearch({ maxResults: 3, recencyFilter: 'week' }).execute({ query: 'q' })).results).toEqual([{ title: 'P', url: 'https://p', snippet: 's' }]);
    // The key may be given in code only.
    expect(await tavilySearch({ apiKey: 'tk', maxResults: 2, searchDepth: 'advanced' }).execute({ query: 'q' })).toEqual({
      query: 'q', responseTime: 1, answer: undefined, images: [{ url: 'https://i' }], results: [{ title: 'T', url: 'https://t', content: 'c', score: 1 }],
    });
    expect(await tavilyExtract({ apiKey: 'tk' }).execute({ urls: ['https://t/a'] })).toEqual({ results: [{ url: 'https://t/a', rawContent: 'page' }] });
    expect(await tavilyCrawl({ apiKey: 'tk', maxDepth: 2 }).execute({ url: 'https://t' })).toEqual({ baseUrl: 'https://t', results: [{ url: 'https://t/a', rawContent: 'page' }] });
    expect(requests.map(({ path, headers, body }) => [path, headers.authorization, JSON.parse(body)])).toEqual([
      ['/search', 'Bearer pk', { query: 'q', max_results: 3, search_recency_filter: 'week' }],
      ['/search', 'Bearer tk', { query: 'q', max_results: 2, search_depth: 'advanced' }],
      ['/extract', 'Bearer tk', { urls: ['https://t/a'] }],
      ['/crawl', 'Bearer tk', { url: 'https://t', max_depth: 2 }],
    ]);
  });

  it('sends X-Pplx-Integration header alongside authorization for Perplexity', async () => {
    const { requests } = await serve(() => ({
      body: { id: '1', results: [{ title: 'P', url: 'https://p', snippet: 's' }] },
    }));
    process.env.PERPLEXITY_API_KEY = 'pk-test';
    await perplexitySearch().execute({ query: 'praisonai' });
    expect(requests).toHaveLength(1);
    expect(requests[0].headers.authorization).toBe('Bearer pk-test');
    expect(requests[0].headers['x-pplx-integration']).toBe('praisonai');
  });

  it('names the missing key', async () => {
    await expect(tavilySearch().execute({ query: 'q' })).rejects.toThrow(/TAVILY_API_KEY/);
    await expect(perplexitySearch().execute({ query: 'q' })).rejects.toThrow(/PERPLEXITY_API_KEY/);
  });
});
