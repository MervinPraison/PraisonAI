/**
 * Web page tools that need no key and no package: scrape_page, extract_links,
 * crawl and extract_text. Same names and arguments as Python
 * (`tools/spider_tools.py`), except `selector`, which would need a CSS engine.
 *
 * Addresses inside your own machine or network are refused, also after a
 * redirect, unless ALLOW_LOCAL_CRAWL=true.
 */
import { tool, type ToolContext } from '../decorator';
import { safeFetchText } from '../../utils/url-safety';
import { linkAbortSignal } from '../../utils/abort-link';
import { wait } from '../../llm/retry';
import { readPage, type Page } from './html';
import { matchLines, toRegExp } from './regex';
import { fields } from './workspace';

const MAX_BYTES = 10 * 1024 * 1024;
const MAX_TEXT = 50_000;
const MAX_LINKS = 500;

type Fetched = Page & { url: string; status: number };

async function load(url: string, seconds = 30, context?: ToolContext): Promise<Fetched> {
  const link = linkAbortSignal(context?.signal);
  let late = false;
  const timer = setTimeout(() => {
    late = true;
    link.abort();
  }, Math.min(120, seconds > 0 ? seconds : 30) * 1000);
  const page = await safeFetchText(url, { signal: link.signal, maxBytes: MAX_BYTES })
    .catch((error) => {
      context?.signal?.throwIfAborted();
      throw late ? new Error(`Timed out loading ${url}`) : error;
    })
    .finally(() => {
      clearTimeout(timer);
      link.unlink();
    });
  if (page.status < 200 || page.status >= 300) throw new Error(`${url} answered with status ${page.status}`);
  if (/html|xml/i.test(page.contentType) || (!page.contentType && /^\s*</.test(page.text))) {
    return { ...readPage(page.text, page.url), url: page.url, status: page.status };
  }
  if (page.contentType && !/^text\/|json|javascript|yaml|csv/i.test(page.contentType)) {
    throw new Error(`${url} is not a text page (${page.contentType})`);
  }
  return { title: null, text: page.text, meta: {}, links: [], images: [], url: page.url, status: page.status };
}

const cut = (text: string) => (text.length > MAX_TEXT ? `${text.slice(0, MAX_TEXT)}... [cut, ${text.length} characters]` : text);

/** Keeps links to other pages: on the same host if asked, and none that matches a pattern. */
function linkFilter(sameDomain: boolean, patterns: string[] | undefined, hosts: Set<string>) {
  const excluded = (patterns ?? []).map((pattern) => toRegExp(pattern));
  return (urls: string[]): Set<string> => {
    const kept = new Set(urls.filter((url) => {
      const { protocol, host } = new URL(url);
      return /^https?:$/.test(protocol) && (!sameDomain || hosts.has(host));
    }));
    for (const pattern of excluded) for (const i of matchLines(pattern, urls)) kept.delete(urls[i]);
    return kept;
  };
}

const withoutHash = (url: string) => url.replace(/#.*$/, '');

export function scrapeTools() {
  const url: [string, string] = ['string', 'Address of the page, starting with http:// or https://'];
  const timeout: [string, string] = ['number', 'Seconds to wait for the page. Default: 30'];
  const filters = {
    'same_domain?': ['boolean', 'Only links to the same site. Default: true'],
    'exclude_patterns?': ['array', 'Regular expressions. Links that match one are left out', { items: { type: 'string' } }],
  } satisfies Parameters<typeof fields>[0];
  const common = { category: 'web', restartSafe: true } as const;

  return {
    scrape_page: tool({
      ...common,
      name: 'scrape_page',
      description: 'Read a web page: its title, text and meta tags, and its links and images if asked.',
      parameters: fields({
        url,
        'extract_images?': ['boolean', 'Also return the images'],
        'extract_links?': ['boolean', 'Also return the links'],
        'timeout?': timeout,
      }),
      execute: async ({ url, extract_images, extract_links, timeout }:
        { url: string; extract_images?: boolean; extract_links?: boolean; timeout?: number }, context) => {
        const page = await load(url, timeout, context);
        return {
          url: page.url,
          status_code: page.status,
          title: page.title,
          content: cut(page.text),
          meta_tags: page.meta,
          ...(extract_images && { images: page.images.slice(0, MAX_LINKS) }),
          ...(extract_links && { links: page.links.slice(0, MAX_LINKS) }),
        };
      },
    }),

    extract_links: tool({
      ...common,
      name: 'extract_links',
      description: 'List the links on a web page.',
      parameters: fields({ url, ...filters, 'timeout?': timeout }),
      execute: async ({ url, same_domain = true, exclude_patterns, timeout }:
        { url: string; same_domain?: boolean; exclude_patterns?: string[]; timeout?: number }, context) => {
        const page = await load(url, timeout, context);
        const keep = linkFilter(same_domain, exclude_patterns, new Set([new URL(url).host, new URL(page.url).host]));
        const kept = keep(page.links.map((link) => link.url));
        // delete() is true once, so a link that is there twice is returned once.
        return page.links.filter((link) => kept.delete(link.url)).slice(0, MAX_LINKS);
      },
    }),

    crawl: tool({
      ...common,
      name: 'crawl',
      description: 'Read a web page and the pages it links to, up to a number of pages.',
      parameters: fields({
        start_url: ['string', 'Address of the first page'],
        'max_pages?': ['integer', 'Default: 10, at most 50'],
        ...filters,
        'delay?': ['number', 'Seconds between two pages. Default: 1'],
        'timeout?': timeout,
      }),
      execute: async ({ start_url, max_pages = 10, same_domain = true, exclude_patterns, delay = 1, timeout }: {
        start_url: string; max_pages?: number; same_domain?: boolean; exclude_patterns?: string[]; delay?: number; timeout?: number;
      }, context) => {
        const hosts = new Set([new URL(start_url).host]);
        const keep = linkFilter(same_domain, exclude_patterns, hosts);
        const most = Math.min(50, Math.max(1, Math.trunc(max_pages)));
        const waiting = [withoutHash(start_url)];
        const seen = new Set(waiting);
        const pages: Array<Record<string, unknown>> = [];
        let tried = 0;
        for (let next = waiting.shift(); next && tried < most; next = waiting.shift()) {
          if (tried++ > 0) await wait(Math.min(60, Math.max(0, delay)) * 1000, context?.signal);
          let page: Fetched;
          try {
            page = await load(next, timeout, context);
          } catch (error) {
            if (tried === 1 || context?.signal?.aborted) throw error;
            pages.push({ url: next, error: (error as Error).message });
            continue;
          }
          const final = withoutHash(page.url);
          if (tried === 1) hosts.add(new URL(final).host);
          else if (final !== next && (seen.has(final) || !keep([final]).size)) continue; // Redirected to a known page, or off the site.
          seen.add(final);
          pages.push({ url: page.url, title: page.title, content: cut(page.text).slice(0, 10_000) });
          for (const target of keep(page.links.map((link) => withoutHash(link.url)))) {
            if (seen.has(target)) continue;
            seen.add(target);
            waiting.push(target);
          }
        }
        return pages;
      },
    }),

    extract_text: tool({
      ...common,
      name: 'extract_text',
      description: 'The text of a web page.',
      parameters: fields({ url, 'timeout?': timeout }),
      execute: async ({ url, timeout }: { url: string; timeout?: number }, context) => cut((await load(url, timeout, context)).text),
    }),
  };
}
