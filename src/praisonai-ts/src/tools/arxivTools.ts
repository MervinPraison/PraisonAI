import type { XMLParser } from 'fast-xml-parser';
import { BaseTool } from './base';

export interface ArxivPaper {
  id: string;
  title: string;
  authors: string[];
  summary: string;
  published: string;
  updated: string;
  link: string;
}

/** GET a URL. An error status throws, and a failed connection says why. */
async function get(url: string): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(url);
  } catch (error) {
    // fetch reports only "fetch failed"; the reason is in `cause`.
    const cause = (error as { cause?: unknown }).cause;
    throw cause instanceof Error && cause.message ? cause : error;
  }
  if (!response.ok) {
    await response.body?.cancel();
    throw new Error(`Request failed with status code ${response.status}`);
  }
  return response;
}

export class ArxivSearchTool extends BaseTool<{ query: string; maxResults?: number }, ArxivPaper[]> {
  name = 'arxiv-search';
  description = 'Search for academic papers on arXiv';
  parameters = {
    type: 'object' as const,
    properties: {
      query: { type: 'string', description: 'Words to search for, or an arXiv query such as ti:"graph agents" AND cat:cs.AI' },
      maxResults: { type: 'integer', description: 'Most papers to return (default 10)' }
    },
    required: ['query']
  };
  private _parser: Promise<XMLParser> | null = null;

  /** The XML parser is loaded on the first search, not when the package is imported. */
  private getParser(): Promise<XMLParser> {
    if (!this._parser) {
      this._parser = import('fast-xml-parser').then(({ XMLParser: Parser }) => new Parser({
        ignoreAttributes: false,
        attributeNamePrefix: '@_',
        // Keep text as text: a title such as "1984" must not become a number.
        parseTagValue: false
      }));
      // A failed load is retried on the next search instead of being cached.
      this._parser.catch(() => { this._parser = null; });
    }
    return this._parser;
  }

  async run(params: { query: string; maxResults?: number }): Promise<ArxivPaper[]> {
    const { query, maxResults = 10 } = params;
    try {
      const response = await get(`https://export.arxiv.org/api/query?${new URLSearchParams({
        search_query: query,
        max_results: String(maxResults),
        sortBy: 'lastUpdatedDate',
        sortOrder: 'descending'
      })}`);

      const parsed = (await this.getParser()).parse(await response.text());
      const entries = parsed.feed.entry;

      if (!entries) {
        return [];
      }

      // Handle both single and multiple entries
      const entriesArray = Array.isArray(entries) ? entries : [entries];

      return entriesArray.map((entry: any) => ({
        id: entry.id.split('/abs/')[1],
        title: entry.title.replace(/\s+/g, ' ').trim(),
        authors: Array.isArray(entry.author) 
          ? entry.author.map((a: any) => a.name)
          : [entry.author.name],
        summary: entry.summary.replace(/\s+/g, ' ').trim(),
        published: entry.published,
        updated: entry.updated,
        link: entry.id
      }));
    } catch (error) {
      if (error instanceof Error) {
        throw new Error(`Failed to search arXiv: ${error.message}`);
      }
      throw new Error('Failed to search arXiv: Unknown error');
    }
  }
}

export class ArxivDownloadTool extends BaseTool<{ paperId: string }, Buffer> {
  name = 'arxiv-download';
  description = 'Download PDF of an arXiv paper';

  async run(params: { paperId: string }): Promise<Buffer> {
    const { paperId } = params;
    try {
      const response = await get(`https://arxiv.org/pdf/${paperId}.pdf`);
      return Buffer.from(await response.arrayBuffer());
    } catch (error) {
      if (error instanceof Error) {
        throw new Error(`Failed to download paper: ${error.message}`);
      }
      throw new Error('Failed to download paper: Unknown error');
    }
  }
}