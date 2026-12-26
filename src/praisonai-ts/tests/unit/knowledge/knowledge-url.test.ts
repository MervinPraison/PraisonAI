import * as dns from 'node:dns';
import * as fs from 'fs';
import * as http from 'http';
import type { AddressInfo } from 'net';
import * as path from 'path';
import * as zlib from 'node:zlib';
import { Knowledge } from '../../../src/knowledge/knowledge';
import { readUrlText } from '../../../src/knowledge/source-text';
import { until } from '../../helpers/wait';
import { isBlockedAddress, loadUrlSafety, safeFetchText } from '../../../src/utils/url-safety';

jest.mock('node:dns', () => {
  const actual = jest.requireActual('node:dns');
  return { ...actual, lookup: jest.fn(actual.lookup) };
});
jest.mock('node:zlib', () => {
  const actual = jest.requireActual('node:zlib');
  const spied = ['unzipSync', 'inflateRawSync', 'brotliDecompressSync'].map((name) => [name, jest.fn(actual[name])]);
  return { ...actual, ...Object.fromEntries(spied) };
});

describe('knowledge from a URL', () => {
  let server: http.Server;
  let origin: string;
  let hits: string[] = [];
  const saved = process.env.ALLOW_LOCAL_CRAWL;

  beforeAll(async () => {
    await loadUrlSafety();
    server = http.createServer((req, res) => {
      hits.push(req.url!);
      if (req.url === '/moved') { res.writeHead(302, { location: '/page' }); res.end(); return; }
      if (req.url === '/loop') { res.writeHead(302, { location: '/loop' }); res.end(); return; }
      if (req.url === '/file') { res.writeHead(302, { location: 'file:///etc/hostname' }); res.end(); return; }
      if (req.url === '/gzip') { res.writeHead(200, { 'content-encoding': 'gzip' }); res.end(zlib.gzipSync('packed café')); return; }
      if (req.url === '/large') { res.writeHead(200, { 'content-encoding': 'gzip' }); res.end(zlib.gzipSync(Buffer.alloc(110 * 1024 * 1024, 97))); return; }
      if (req.url === '/deflate') { res.writeHead(200, { 'content-encoding': 'deflate' }); res.end(zlib.deflateSync('packed café')); return; }
      if (req.url === '/raw') { res.writeHead(200, { 'content-encoding': 'deflate' }); res.end(zlib.deflateRawSync('packed café')); return; }
      if (req.url === '/br') { res.writeHead(200, { 'content-encoding': 'br' }); res.end(zlib.brotliCompressSync('packed café')); return; }
      if (req.url === '/two') { res.writeHead(200, { 'content-encoding': 'gzip, br' }); res.end(zlib.brotliCompressSync(zlib.gzipSync('packed café'))); return; }
      if (req.url === '/cut') { res.writeHead(200, { 'content-encoding': 'gzip' }); res.end(zlib.gzipSync('packed café').subarray(0, 20)); return; }
      if (req.url === '/handbook') {
        res.writeHead(200, { 'content-type': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document' });
        res.end(fs.readFileSync(path.join(__dirname, '../../fixtures/knowledge/handbook.docx'))); return;
      }
      if (req.url === '/latin') { res.writeHead(200, { 'content-type': 'text/html; charset=ISO-8859-1' }); res.end(Buffer.from('<p>caf\u00e9</p>', 'latin1')); return; }
      if (req.url === '/cyrillic') { res.writeHead(200, { 'content-type': 'text/html' }); res.end(Buffer.concat([Buffer.from('<meta charset="windows-1251"><p>'), Buffer.from([0xcf, 0xf0, 0xe8, 0xe2, 0xe5, 0xf2])])); return; }
      if (req.url === '/photo') { res.writeHead(200, { 'content-type': 'image/png' }); res.end('x'); return; }
      if (req.url === '/missing') { res.writeHead(404); res.end('no'); return; }
      if (req.url === '/endless') { res.writeHead(500); res.write('oops'); res.on('close', () => hits.push('closed')); return; }
      res.writeHead(200, { 'content-type': 'text/html' });
      res.end('<html><body><p>Office hours are nine to five.</p></body></html>');
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    origin = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  });
  afterAll(() => new Promise((resolve) => server.close(resolve)));
  beforeEach(() => { hits = []; delete process.env.ALLOW_LOCAL_CRAWL; });
  afterEach(() => {
    if (saved === undefined) delete process.env.ALLOW_LOCAL_CRAWL;
    else process.env.ALLOW_LOCAL_CRAWL = saved;
  });

  it('refuses a private address by default and names the opt-in', async () => {
    const knowledge = new Knowledge();
    await expect(knowledge.add(`${origin}/page`)).rejects.toThrow(/ALLOW_LOCAL_CRAWL=true/);
    await expect(knowledge.add(origin.replace('127.0.0.1', 'localhost'))).rejects.toThrow(/URL blocked: localhost/);
    await expect(knowledge.add(origin.replace('127.0.0.1', '0x7f.1'))).rejects.toThrow(/URL blocked/);
    expect(hits).toEqual([]);
    expect(knowledge.getAll().results).toHaveLength(0);
  });

  it('refuses a public name that resolves to a private address', async () => {
    (dns.lookup as unknown as jest.Mock).mockImplementationOnce(((_h: string, _o: any, cb: any) =>
      cb(null, [{ address: '8.8.8.8', family: 4 }, { address: '10.0.0.5', family: 4 }])) as any);
    await expect(safeFetchText('http://docs.example.com/')).rejects.toThrow(/URL blocked: docs.example.com/);
  });

  it('loads it with ALLOW_LOCAL_CRAWL=true, following redirects', async () => {
    process.env.ALLOW_LOCAL_CRAWL = 'true';
    const knowledge = new Knowledge();
    await knowledge.add(`${origin}/moved`);
    expect(hits).toEqual(['/moved', '/page']);
    const [item] = knowledge.getAll().results;
    expect(item.text).toContain('Office hours are nine to five.');
    expect(item.metadata).toMatchObject({ source_type: 'url', source: `${origin}/moved` });
    // The test server is on IPv4 only, and some machines give ::1 first for this name.
    (dns.lookup as unknown as jest.Mock).mockImplementationOnce(((_h: string, _o: any, cb: any) =>
      cb(null, [{ address: '127.0.0.1', family: 4 }])) as any);
    expect((await safeFetchText(origin.replace('127.0.0.1', 'localhost'))).status).toBe(200);
    for (const packed of ['gzip', 'deflate', 'raw', 'br', 'two']) {
      expect((await safeFetchText(`${origin}/${packed}`)).text).toBe('packed café');
    }
  });

  it('reads documents and pages in other encodings from the web, and refuses a picture', async () => {
    process.env.ALLOW_LOCAL_CRAWL = 'true';
    const textOf = async (page: string) => {
      const knowledge = new Knowledge();
      await knowledge.add(`${origin}${page}`);
      return knowledge.getAll().results.map((item) => item.text).join('\n');
    };
    expect(await textOf('/handbook')).toContain('Refunds for cancelled flights take 14 working days');
    expect(await textOf('/latin')).toBe('café');
    expect(await textOf('/cyrillic')).toBe('Привет');
    await expect(textOf('/photo')).rejects.toThrow(/no text to read/);
  });

  it('unpacks a compressed page without holding up other work', async () => {
    process.env.ALLOW_LOCAL_CRAWL = 'true';
    for (const packed of ['gzip', 'deflate', 'raw', 'br']) await safeFetchText(`${origin}/${packed}`);
    for (const blocking of [zlib.unzipSync, zlib.inflateRawSync, zlib.brotliDecompressSync]) {
      expect(blocking).not.toHaveBeenCalled();
    }
  });

  it('takes no more than 100 MB, counted after unpacking', async () => {
    process.env.ALLOW_LOCAL_CRAWL = 'true';
    await expect(readUrlText(`${origin}/large`)).rejects.toThrow(/larger than|too large/i);
  });

  it('reports a compressed page that is cut short', async () => {
    process.env.ALLOW_LOCAL_CRAWL = 'true';
    await expect(new Knowledge().add(`${origin}/cut`)).rejects.toThrow(/unexpected end of file/);
  });

  it('reports HTTP errors, endless redirects and redirects to other schemes', async () => {
    process.env.ALLOW_LOCAL_CRAWL = 'true';
    await expect(new Knowledge().add(`${origin}/missing`)).rejects.toThrow(/HTTP 404/);
    await expect(safeFetchText(`${origin}/loop`)).rejects.toThrow(/Too many redirects/);
    await expect(safeFetchText(`${origin}/file`)).rejects.toThrow(/only http\(s\)/);
  });

  it('does not read the body of an HTTP error', async () => {
    process.env.ALLOW_LOCAL_CRAWL = 'true';
    await expect(new Knowledge().add(`${origin}/endless`)).rejects.toThrow(/HTTP 500/);
    await until(() => hits.length > 1);
    expect(hits).toEqual(['/endless', 'closed']);
  });

  it.each(['127.0.0.1', '10.1.2.3', '172.31.0.1', '192.168.1.1', '169.254.169.254', '100.64.0.1', '0.0.0.0', '224.0.0.1',
    '::1', '::', 'fe80::1', 'fe80::1%eth0', 'fd00::1', 'ff02::1', '::ffff:127.0.0.1', '::ffff:a00:1', '::ffff:0:a00:1',
    '::7f00:1', '64:ff9b::a00:1', '64:ff9b:1::a00:1', '2002:a00:1::1', 'nonsense'])('blocks %s', (address) => {
    expect(isBlockedAddress(address)).toBe(true);
  });

  it.each(['8.8.8.8', '1.1.1.1', '172.32.0.1', '2606:4700:4700::1111', '::ffff:8.8.8.8', '::ffff:0:808:808', '64:ff9b::808:808'])('allows %s', (address) => {
    expect(isBlockedAddress(address)).toBe(false);
  });
});
