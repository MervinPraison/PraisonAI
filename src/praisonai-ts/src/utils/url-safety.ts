/**
 * Fetch a caller-supplied URL without reaching private or internal addresses.
 *
 * TypeScript counterpart of Python's `praisonaiagents/tools/url_safety.py`:
 * only http(s), every address the host resolves to must be public, the
 * connection goes to an address that was checked, and every redirect is
 * checked again. `ALLOW_LOCAL_CRAWL=true` lifts the address check, for example
 * to index a server on your own machine or network.
 *
 * Works on Node only, and loads Node's modules on first use, so that a web app
 * that holds the Agent can still be built.
 */
import type * as Dns from 'dns';
import type * as Http from 'http';
import type * as Https from 'https';
import type * as Net from 'net';
import type * as Zlib from 'zlib';
import { nodeBuiltin } from './node-builtin';

let dns: typeof Dns;
let http: typeof Http;
let https: typeof Https;
let net: typeof Net;
let zlib: typeof Zlib;
let ready: Promise<void> | undefined;

/** Load what the checks need. {@link isBlockedAddress} can be called after it; the fetch functions wait for it themselves. */
export function loadUrlSafety(): Promise<void> {
  return ready ??= (async () => {
    [dns, http, https, net, zlib] = await Promise.all([
      nodeBuiltin('dns'), nodeBuiltin('http'), nodeBuiltin('https'), nodeBuiltin('net'), nodeBuiltin('zlib'),
    ]);
  })();
}

const MAX_REDIRECTS = 5;
const IDLE_TIMEOUT_MS = 60_000;

/** An outbound URL was refused. */
export class UnsafeURLError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'UnsafeURLError';
  }
}

/** Address ranges that are not reachable on the public internet (IANA special-purpose registries). */
const NON_PUBLIC: ReadonlyArray<[string, number]> = [
  ['0.0.0.0', 8], ['10.0.0.0', 8], ['100.64.0.0', 10], ['127.0.0.0', 8], ['169.254.0.0', 16],
  ['172.16.0.0', 12], ['192.0.0.0', 24], ['192.0.2.0', 24], ['192.168.0.0', 16], ['198.18.0.0', 15],
  ['198.51.100.0', 24], ['203.0.113.0', 24], ['224.0.0.0', 4], ['240.0.0.0', 4],
  ['::', 128], ['::1', 128], ['64:ff9b:1::', 48], ['100::', 64], ['2001::', 23], ['2001:db8::', 32],
  ['3fff::', 20], ['5f00::', 16], ['fc00::', 7], ['fe80::', 9], ['ff00::', 8],
];

let blockList: Net.BlockList | undefined;

function nonPublic(): Net.BlockList {
  if (!blockList) {
    blockList = new net.BlockList();
    for (const [address, prefix] of NON_PUBLIC) {
      blockList.addSubnet(address, prefix, address.includes(':') ? 'ipv6' : 'ipv4');
    }
  }
  return blockList;
}

/** The IPv4 address inside a mapped, translated, compatible, NAT64 or 6to4 IPv6 address. */
function embeddedIPv4(address: string): string | undefined {
  // The URL parser writes every IPv6 address in one canonical, all-hex form.
  const [head, tail] = new URL(`http://[${address}]/`).hostname.slice(1, -1).split('::');
  const left = head ? head.split(':') : [];
  const right = tail ? tail.split(':') : [];
  const groups = [...left, ...Array(8 - left.length - right.length).fill('0'), ...right].map((g) => parseInt(g, 16));
  const prefix = groups.slice(0, 6).map((g) => g.toString(16)).join(':');
  let pair: number[] | undefined;
  if (['0:0:0:0:0:ffff', '0:0:0:0:ffff:0', '0:0:0:0:0:0', '64:ff9b:0:0:0:0'].includes(prefix)) pair = groups.slice(6);
  else if (groups[0] === 0x2002) pair = groups.slice(1, 3);
  return pair && pair.map((g) => `${g >> 8}.${g & 255}`).join('.');
}

/** True for a loopback, private, link-local, multicast or otherwise non-public IP address. */
export function isBlockedAddress(address: string): boolean {
  const ip = address.split('%')[0];
  const family = net.isIP(ip);
  if (family === 0) return true;
  if (family === 4) return nonPublic().check(ip, 'ipv4');
  const inner = embeddedIPv4(ip);
  return nonPublic().check(ip, 'ipv6') || (inner !== undefined && nonPublic().check(inner, 'ipv4'));
}

function localAllowed(): boolean {
  return process.env.ALLOW_LOCAL_CRAWL === 'true';
}

function refuse(host: string): UnsafeURLError {
  return new UnsafeURLError(
    `URL blocked: ${host} is a private or internal address. ` +
    'Set ALLOW_LOCAL_CRAWL=true to load from your own machine or network.',
  );
}

/** `dns.lookup` that fails when any resolved address is non-public, so only a checked one is dialled. */
const checkedLookup = ((hostname: string, options: Dns.LookupOptions, callback: (...args: any[]) => void) => {
  dns.lookup(hostname, { ...options, all: true }, (error, addresses) => {
    if (error) return callback(error);
    if (addresses.length === 0 || (!localAllowed() && addresses.some((a) => isBlockedAddress(a.address)))) {
      return callback(refuse(hostname));
    }
    return options.all ? callback(null, addresses) : callback(null, addresses[0].address, addresses[0].family);
  });
}) as Net.LookupFunction;

function parseUrl(url: string, base?: URL): URL {
  let parsed: URL;
  try {
    if (/[\\\r\n\t]/.test(url)) throw new Error('backslash or control character');
    parsed = new URL(url, base);
  } catch (error) {
    throw new UnsafeURLError(`URL blocked: ${JSON.stringify(url)} (${(error as Error).message})`);
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new UnsafeURLError(`URL blocked: only http(s) URLs can be loaded, not ${parsed.protocol}`);
  }
  // A literal address is never looked up, so it is checked here.
  const host = parsed.hostname.replace(/^\[|\]$/g, '');
  if (net.isIP(host) && !localAllowed() && isBlockedAddress(host)) throw refuse(host);
  return parsed;
}

/** Left out after a redirect to another origin, as `fetch` does. */
const SAME_ORIGIN_HEADERS = ['authorization', 'proxy-authorization', 'cookie', 'host'];

export interface SafeFetchOptions {
  signal?: AbortSignal;
  /** Sent with the request. After a redirect to another scheme, host or port, credentials and `host` are left out. */
  headers?: Record<string, string>;
  /** Fail when the body, packed or unpacked, is larger than this. */
  maxBytes?: number;
}

/** An address as an error names it: without a user name and password. */
const shown = (url: URL): string => url.href.replace(/^([a-z]+:\/\/)[^/@]*@/, '$1');

function request(url: URL, headers: Headers, signal?: AbortSignal): Promise<Http.IncomingMessage> {
  return new Promise((resolve, reject) => {
    const client = url.protocol === 'https:' ? https : http;
    const req = client.get(url, {
      lookup: checkedLookup,
      agent: false,
      signal,
      timeout: IDLE_TIMEOUT_MS,
      headers: { accept: '*/*', 'accept-encoding': 'gzip, deflate, br', 'user-agent': 'praisonai', ...Object.fromEntries(headers) },
    }, resolve);
    req.on('timeout', () => req.destroy(new Error(`Timed out loading ${shown(url)}`)));
    // A host with several addresses fails with an error that has no text of its own.
    req.on('error', (error: Error & { errors?: Error[] }) => reject(error.message ? error : error.errors?.[0] ?? error));
    // An answer without a page, such as 101, gives neither a response nor an error.
    req.on('close', () => reject(new Error(`No page at ${shown(url)}`)));
  });
}

async function readBody(response: Http.IncomingMessage, maxBytes?: number): Promise<Buffer> {
  const chunks: Buffer[] = [];
  let size = 0;
  for await (const chunk of response) {
    chunks.push(chunk as Buffer);
    size += (chunk as Buffer).length;
    if (maxBytes && size > maxBytes) throw new Error(`The page is larger than ${maxBytes} bytes`);
  }
  const body = Buffer.concat(chunks);
  if (body.length === 0) return body;
  // Listed in the order they were applied, so the last one comes off first.
  const encodings = String(response.headers['content-encoding'] ?? '').toLowerCase().split(',').map((name) => name.trim());
  let data: Buffer = body;
  for (const encoding of encodings.reverse()) data = await unpack(data, encoding, maxBytes);
  return data;
}

type Unpack = (data: Buffer, options: Zlib.ZlibOptions, done: (error: Error | null, result: Buffer) => void) => void;

async function unpack(data: Buffer, encoding: string, maxOutputLength?: number): Promise<Buffer> {
  const options = maxOutputLength ? { maxOutputLength } : {};
  // Some servers send `deflate` without its zlib header.
  const unpacker = (encoding === 'deflate' && (data[0] & 15) !== 8 ? zlib.inflateRaw
    : encoding === 'gzip' || encoding === 'x-gzip' || encoding === 'deflate' ? zlib.unzip
    : encoding === 'br' ? zlib.brotliDecompress : undefined) as Unpack | undefined;
  if (!unpacker) return data;
  return new Promise((resolve, reject) => unpacker(data, options, (error, result) => (error ? reject(error) : resolve(result))));
}

export interface SafeFetchResult {
  status: number;
  contentType: string;
  /** Empty when `status` is not 2xx: the body of an error is not read. */
  text: string;
  /** Where the text came from, after redirects. */
  url: string;
}

/** GET an untrusted URL and read it as text. Throws {@link UnsafeURLError} when it may not be loaded. */
export async function safeFetchText(url: string, options: SafeFetchOptions = {}): Promise<SafeFetchResult> {
  const { body, ...result } = await safeFetch(url, options);
  return { ...result, text: new TextDecoder().decode(body) };
}

/** Like {@link safeFetchText}, for content that may not be text: the bytes as they were sent, unpacked. */
export async function safeFetch(
  url: string, options: SafeFetchOptions = {},
): Promise<Omit<SafeFetchResult, 'text'> & { body: Buffer }> {
  await loadUrlSafety();
  let current = parseUrl(url);
  const headers = new Headers(options.headers);
  for (let hop = 0; hop <= MAX_REDIRECTS; hop++) {
    const response = await request(current, headers, options.signal);
    const status = response.statusCode ?? 0;
    const contentType = response.headers['content-type'] ?? '';
    const location = response.headers.location;
    if (status >= 200 && status < 300) return { status, contentType, body: await readBody(response, options.maxBytes), url: current.href };
    response.destroy();
    if (![301, 302, 303, 307, 308].includes(status) || !location) return { status, contentType, body: Buffer.alloc(0), url: current.href };
    // Node reads a header as latin1. Most servers send UTF-8.
    const utf8 = Buffer.from(location, 'latin1').toString();
    const next = parseUrl(utf8.includes('\ufffd') ? location : utf8, current);
    if (next.origin !== current.origin) for (const name of SAME_ORIGIN_HEADERS) headers.delete(name);
    current = next;
  }
  throw new UnsafeURLError(`Too many redirects: ${url}`);
}
