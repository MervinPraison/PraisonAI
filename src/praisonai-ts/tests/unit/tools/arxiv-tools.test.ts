/**
 * arXiv search and download against a real local HTTP server.
 *
 * The tools' hosts are fixed, so global fetch is pointed at the local server;
 * the request, the response and the XML are otherwise real.
 */

import * as http from 'http';
import type { AddressInfo } from 'net';

import { ArxivDownloadTool, ArxivSearchTool } from '../../../src/tools/arxivTools';

const entry = (id: string, title: string, authors: string[]) => `
  <entry>
    <id>http://arxiv.org/abs/${id}</id>
    <title>${title}</title>
    <updated>2023-08-02T00:41:18Z</updated>
    <published>2017-06-12T17:57:34Z</published>
    <summary>  Models &amp; methods
      with a &lt; b. </summary>
    ${authors.map((name) => `<author><name>${name}</name></author>`).join('')}
    <link href="https://arxiv.org/abs/${id}" rel="alternate" type="text/html"/>
  </entry>`;

const feed = (...entries: string[]) =>
  `<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>arXiv Query</title>${entries.join('')}</feed>`;

describe('arXiv tools', () => {
  const realFetch = globalThis.fetch;
  let server: http.Server;
  let base: string;
  let urls: URL[];
  let reply: { status?: number; body: string | Buffer };

  beforeAll(async () => {
    server = http.createServer((_req, res) => {
      res.statusCode = reply.status ?? 200;
      res.end(reply.body);
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  });

  afterAll(async () => {
    server.closeAllConnections();
    await new Promise((resolve) => server.close(resolve));
  });

  beforeEach(() => {
    urls = [];
    globalThis.fetch = (input, init) => {
      const url = new URL(String(input));
      urls.push(url);
      return realFetch(base + url.pathname + url.search, init);
    };
  });

  afterEach(() => {
    globalThis.fetch = realFetch;
  });

  it('sends the query once-encoded, over https', async () => {
    reply = { body: feed() };
    await expect(new ArxivSearchTool().run({ query: 'ti:"graph & agents" AND cat:cs.AI' })).resolves.toEqual([]);
    expect(urls).toHaveLength(1);
    expect(urls[0].origin + urls[0].pathname).toBe('https://export.arxiv.org/api/query');
    // An encoded-twice query reaches arXiv as "ti%3A..." and matches nothing.
    expect(Object.fromEntries(urls[0].searchParams)).toEqual({
      search_query: 'ti:"graph & agents" AND cat:cs.AI',
      max_results: '10',
      sortBy: 'lastUpdatedDate',
      sortOrder: 'descending',
    });
  });

  it('tells a model which arguments the search takes', () => {
    const { parameters } = new ArxivSearchTool().toOpenAITool().function;
    expect(Object.keys(parameters.properties)).toEqual(['query', 'maxResults']);
    expect(parameters.required).toEqual(['query']);
  });

  it('returns papers from the XML, for one entry or several', async () => {
    const tool = new ArxivSearchTool();
    reply = { body: feed(entry('1706.03762v7', 'Attention Is\n      All You Need', ['A. Vaswani', 'N. Shazeer'])) };
    const [paper] = await tool.run({ query: 'attention', maxResults: 1 });
    expect(paper).toEqual({
      id: '1706.03762v7',
      title: 'Attention Is All You Need',
      authors: ['A. Vaswani', 'N. Shazeer'],
      summary: 'Models & methods with a < b.',
      published: '2017-06-12T17:57:34Z',
      updated: '2023-08-02T00:41:18Z',
      link: 'http://arxiv.org/abs/1706.03762v7',
    });

    // A title made only of digits is still text.
    reply = { body: feed(entry('1', '1984', ['One']), entry('2', 'Two', ['One', 'Two'])) };
    const papers = await tool.run({ query: 'x' });
    expect(papers.map((p) => [p.title, p.authors])).toEqual([
      ['1984', ['One']],
      ['Two', ['One', 'Two']],
    ]);
  });

  it('downloads the PDF bytes unchanged', async () => {
    const pdf = Buffer.from([0x25, 0x50, 0x44, 0x46, 0x00, 0xff, 0xfe, 0x80]);
    reply = { body: pdf };
    const got = await new ArxivDownloadTool().run({ paperId: '1706.03762' });
    expect(Buffer.isBuffer(got)).toBe(true);
    expect(got.equals(pdf)).toBe(true);
    expect(urls[0].href).toBe('https://arxiv.org/pdf/1706.03762.pdf');
  });

  it('reports an HTTP error status', async () => {
    reply = { status: 503, body: 'busy' };
    await expect(new ArxivSearchTool().run({ query: 'x' })).rejects.toThrow(
      'Failed to search arXiv: Request failed with status code 503'
    );
    reply = { status: 404, body: '' };
    await expect(new ArxivDownloadTool().run({ paperId: 'none' })).rejects.toThrow(
      'Failed to download paper: Request failed with status code 404'
    );
  });

  it('says why a connection failed, not just "fetch failed"', async () => {
    globalThis.fetch = () => realFetch('http://127.0.0.1:1/');
    await expect(new ArxivSearchTool().run({ query: 'x' })).rejects.toThrow(
      /^Failed to search arXiv: (?!fetch failed).+/
    );
  });
});
