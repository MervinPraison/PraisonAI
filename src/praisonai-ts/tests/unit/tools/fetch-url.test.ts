import * as dns from 'node:dns';
import * as http from 'http';
import { BlockList, type AddressInfo } from 'net';
import { fetchUrl, scrapeUrl } from '../../../src/tools/utility-tools';

jest.mock('node:dns', () => ({ ...jest.requireActual('node:dns'), lookup: jest.fn() }));
// The test server speaks http only, so it answers for https too.
jest.mock('node:https', () => ({
  ...jest.requireActual('node:https'),
  get: ({ hostname, port, pathname: path }: URL, options: http.RequestOptions, done: any) => http.get({ ...options, hostname, port, path }, done),
}));

const lookup = dns.lookup as unknown as jest.Mock;

/** The next lookup of a name answers with this address. */
const resolvesTo = (address: string) => lookup.mockImplementationOnce((_host: string, _options: unknown, done: any) =>
  done(null, [{ address, family: address.includes(':') ? 6 : 4 }]));

/** The next name is a page on the web: the test server stands in for it, and passes one address check. */
const isPublic = () => {
  resolvesTo('127.0.0.1');
  jest.spyOn(BlockList.prototype, 'check').mockReturnValueOnce(false);
};

describe('fetchUrl and scrapeUrl', () => {
  let server: http.Server;
  let port: number;
  let requests: http.IncomingMessage[] = [];
  let redirect = '';
  const saved = process.env.ALLOW_LOCAL_CRAWL;

  beforeAll(async () => {
    server = http.createServer((req, res) => {
      requests.push(req);
      if (req.url === '/moved') { res.writeHead(302, { location: redirect }); res.end(); return; }
      if (req.url === '/back') { res.writeHead(307, { location: `http://docs.example.com:${port}/` }); res.end(); return; }
      if (req.url === '/unchanged') { res.writeHead(304); res.end(); return; }
      if (req.url === '/upgrade') { req.socket.end('HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: x\r\n\r\n'); return; }
      if (req.url === '/missing') { res.writeHead(404); res.end('no'); return; }
      res.writeHead(200, { 'content-type': 'text/html' });
      res.end('<html><title>Office hours</title><body><p>Nine to five.</p><a href="https://example.com/more">More</a></body></html>');
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    port = (server.address() as AddressInfo).port;
  });
  afterAll(() => new Promise((resolve) => server.close(resolve)));
  beforeEach(() => {
    requests = [];
    delete process.env.ALLOW_LOCAL_CRAWL;
    lookup.mockReset().mockImplementation((host: string, _options: unknown, done: any) => done(new Error(`No address for ${host}`)));
  });
  afterEach(() => {
    jest.restoreAllMocks();
    if (saved === undefined) delete process.env.ALLOW_LOCAL_CRAWL;
    else process.env.ALLOW_LOCAL_CRAWL = saved;
  });

  it('reads a public page', async () => {
    isPublic();
    expect(await fetchUrl(`http://docs.example.com:${port}/`)).toMatchObject({ success: true, data: expect.stringContaining('Nine to five.') });
    isPublic();
    expect(await scrapeUrl(`http://docs.example.com:${port}/`)).toEqual({
      success: true,
      data: { title: 'Office hours', text: 'Office hours Nine to five. More', links: ['https://example.com/more'] },
    });
    isPublic();
    expect(await fetchUrl(`http://docs.example.com:${port}/missing`)).toEqual({ success: false, error: 'HTTP 404' });
    isPublic();
    expect(await fetchUrl(`http://docs.example.com:${port}/unchanged`)).toEqual({ success: false, error: 'HTTP 304' });
  });

  it('reads an address with a line end, and follows a redirect written in UTF-8', async () => {
    redirect = Buffer.from('/café').toString('latin1');
    isPublic();
    isPublic();
    expect((await fetchUrl(`http://docs.example.com:${port}/moved\r\n`)).success).toBe(true);
    expect(requests.map(({ url }) => url)).toEqual(['/moved', '/caf%C3%A9']);
    redirect = '/café'; // as an older server sends it
    isPublic();
    isPublic();
    await fetchUrl(`http://docs.example.com:${port}/moved`);
    expect(requests.slice(2).map(({ url }) => url)).toEqual(['/moved', '/caf%C3%A9']);
  });

  it('ends with an error when no page comes back', async () => {
    isPublic();
    expect(await fetchUrl(`http://docs.example.com:${port}/upgrade`)).toEqual({ success: false, error: expect.stringMatching(/No page at/) });
    isPublic();
    expect((await fetchUrl(`http://ann:word@docs.example.com:${port}/upgrade`)).error).toMatch(/No page at http:\/\/docs\.example\.com:\d+\/upgrade$/);
    // Nothing listens on port 1 of either address.
    process.env.ALLOW_LOCAL_CRAWL = 'true';
    lookup.mockImplementationOnce((_host: string, _options: unknown, done: any) =>
      done(null, [{ address: '127.0.0.1', family: 4 }, { address: '::1', family: 6 }]));
    expect(await fetchUrl('http://docs.example.com:1/')).toEqual({ success: false, error: expect.stringMatching(/127\.0\.0\.1:1/) });
  }, 5000);

  it('counts the time limit from before the connection is made', async () => {
    const get = jest.spyOn(jest.requireActual<typeof http>('node:http'), 'get');
    isPublic();
    await fetchUrl(`http://docs.example.com:${port}/`);
    expect(get.mock.calls[0][1]).toMatchObject({ timeout: 60_000 });
  });

  it.each(['127.0.0.1', '2130706433', '0177.0.0.1', '0x7f.1', '169.254.169.254', '[::1]', '[::ffff:127.0.0.1]', '[::ffff:0:127.0.0.1]'])(
    'refuses the local address %s and names the setting', async (host) => {
      for (const load of [fetchUrl, scrapeUrl]) {
        expect(await load(`http://${host}:${port}/`)).toEqual({ success: false, error: expect.stringMatching(/URL blocked.*ALLOW_LOCAL_CRAWL=true/) });
      }
      expect(requests).toEqual([]);
    });

  it('refuses a name with a local address', async () => {
    for (const address of ['127.0.0.1', '10.0.0.5', '::1', '::ffff:7f00:1']) {
      resolvesTo(address);
      expect(await fetchUrl(`http://docs.example.com:${port}/`)).toEqual({ success: false, error: expect.stringMatching(/URL blocked: docs.example.com/) });
    }
    expect(requests).toEqual([]);
  });

  it('refuses a redirect to a local address', async () => {
    for (const target of [`http://127.0.0.1:${port}/`, 'http://169.254.169.254/', `http://[::1]:${port}/`]) {
      for (const load of [fetchUrl, scrapeUrl]) {
        requests = [];
        redirect = target;
        isPublic();
        expect(await load(`http://docs.example.com:${port}/moved`)).toEqual({ success: false, error: expect.stringMatching(/URL blocked/) });
        expect(requests.map(({ url }) => url)).toEqual(['/moved']);
      }
    }
  });

  it('looks a name up once for each request, and connects to the address it checked', async () => {
    isPublic();
    resolvesTo('10.0.0.5');
    expect((await fetchUrl(`http://docs.example.com:${port}/`)).success).toBe(true);
    expect(lookup).toHaveBeenCalledTimes(1);

    // The same name again, after a redirect: its new address is checked too.
    redirect = '/';
    lookup.mockReset();
    isPublic();
    resolvesTo('127.0.0.1');
    expect(await fetchUrl(`http://docs.example.com:${port}/moved`)).toEqual({ success: false, error: expect.stringMatching(/URL blocked/) });
    expect(requests.map(({ url }) => url)).toEqual(['/', '/moved']);
  });

  it('reads a local page only with ALLOW_LOCAL_CRAWL=true', async () => {
    process.env.ALLOW_LOCAL_CRAWL = 'false';
    expect((await fetchUrl(`http://127.0.0.1:${port}/`)).success).toBe(false);
    process.env.ALLOW_LOCAL_CRAWL = 'true';
    expect((await fetchUrl(`http://127.0.0.1:${port}/`)).success).toBe(true);
  });

  it('sends the headers, and leaves credentials out after a redirect to another server', async () => {
    const own = { authorization: 'Bearer mine', 'proxy-authorization': 'Basic mine', cookie: 'a=1', host: 'docs.example.com' };
    const rest = { 'user-agent': 'my-app', 'x-team': 'blue' };
    const load = async (scheme: string, location: string, hops: number) => {
      requests = [];
      redirect = location;
      for (let hop = 0; hop < hops; hop++) isPublic();
      expect((await fetchUrl(`${scheme}://docs.example.com:${port}/moved`, { headers: { ...own, ...rest } })).success).toBe(true);
      expect(requests).toHaveLength(hops);
      expect(requests[0].headers).toMatchObject({ ...own, ...rest, 'accept-encoding': 'gzip, deflate, br' });
      return requests.slice(1).map(({ headers }) => headers);
    };
    expect(await load('http', '/', 2)).toEqual([expect.objectContaining({ ...own, ...rest })]);
    // Another name, the same name with another scheme, and another name that leads back.
    for (const [scheme, location, hops] of [
      ['http', `http://other.example.com:${port}/`, 2], ['https', `http://docs.example.com:${port}/`, 2], ['http', `http://other.example.com:${port}/back`, 3],
    ] as const) {
      for (const headers of await load(scheme, location, hops)) {
        expect(headers).toMatchObject({ ...rest, host: expect.stringMatching(`example.com:${port}`) });
        for (const name of ['authorization', 'proxy-authorization', 'cookie']) expect(headers).not.toHaveProperty(name);
      }
    }
  });
});
