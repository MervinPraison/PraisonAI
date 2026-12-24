/**
 * An apiKey and baseUrl given to embed() are used, and only for their own
 * provider. Two local servers: the one the call names, and the one the
 * environment names, which must stay silent.
 */
jest.unmock('openai');

import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { embed, embedMany } from '../../../src/llm/embeddings';
import * as root from '../../../src';

interface Server { url: string; requests: http.IncomingMessage[]; status: number; close: () => Promise<unknown> }

async function start(): Promise<Server> {
  const server = http.createServer((req, res) => {
    let raw = '';
    req.on('data', (chunk) => (raw += chunk));
    req.on('end', () => {
      self.requests.push(req);
      const body = JSON.parse(raw);
      res.writeHead(self.status, { 'content-type': 'application/json' });
      if (self.status !== 200) return res.end('{"error":{"message":"refused"}}');
      if (req.url!.includes(':embedContent')) return res.end('{"embedding":{"values":[1,2]}}');
      const embedding = body.encoding_format === 'base64'
        ? Buffer.from(new Float32Array([1, 2]).buffer).toString('base64')
        : [1, 2];
      const data = [body.input].flat().map((_: string, index: number) => ({ object: 'embedding', index, embedding }));
      return res.end(JSON.stringify({ object: 'list', model: body.model, data, usage: { prompt_tokens: 1, total_tokens: 1 } }));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const self: Server = {
    url: `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`,
    requests: [],
    status: 200,
    close: () => { server.closeAllConnections(); return new Promise((resolve) => server.close(resolve)); },
  };
  return self;
}

describe('embedding apiKey and baseUrl', () => {
  const saved = { ...process.env };
  let named: Server;
  let fromEnv: Server;

  beforeEach(async () => {
    [named, fromEnv] = await Promise.all([start(), start()]);
    Object.assign(process.env, {
      OPENAI_API_KEY: 'env-key', OPENAI_BASE_URL: fromEnv.url, GOOGLE_GENERATIVE_AI_API_KEY: 'env-google-key',
    });
  });
  afterEach(async () => {
    process.env = { ...saved };
    await Promise.all([named.close(), fromEnv.close()]);
  });

  const given = () => ({ apiKey: 'my-key', baseUrl: named.url });

  describe.each(['native', 'ai-sdk'] as const)('%s', (backend) => {
    it.each<[string, () => Promise<any>]>([
      ['embed', () => embed('a', { ...given(), backend })],
      ['embedMany', () => embedMany(['a', 'b'], { ...given(), backend })],
      ['root embed', () => root.embed('a', { ...given(), backend })],
      ['root embeddings', () => root.embeddings(['a', 'b'], { ...given(), backend })],
    ])('%s uses both', async (_name, call) => {
      const result = await call();
      expect(result.embedding ?? result.embeddings[1]).toEqual([1, 2]);
      expect(named.requests.map((r) => [r.url, r.headers.authorization])).toEqual([['/v1/embeddings', 'Bearer my-key']]);
      expect(fromEnv.requests).toHaveLength(0);
    });

    it('a key alone keeps the address of the environment', async () => {
      await embed('a', { apiKey: 'my-key', backend });
      expect(fromEnv.requests.map((r) => r.headers.authorization)).toEqual(['Bearer my-key']);
    });
  });

  it('a local server needs no key', async () => {
    delete process.env.OPENAI_API_KEY;
    expect((await embed('a', { baseUrl: named.url, backend: 'native' })).embedding).toEqual([1, 2]);
  });

  it.each([{ provider: 'google' }, { provider: 'gemini' }, { model: 'google/text-embedding-004' }])('%j sends them to Google\'s format', async (which) => {
    expect((await embed('a', { ...which, ...given() })).embedding).toEqual([1, 2]);
    expect(named.requests).toHaveLength(1);
    expect(named.requests[0].url).toContain('text-embedding-004:embedContent');
    expect(named.requests[0].headers['x-goog-api-key']).toBe('my-key');
  });

  it('reports the model that was asked, also for a provider alias', async () => {
    const which = { provider: 'gemini', ...given() };
    expect((await root.embed('a', which)).model).toBe('text-embedding-004');
    expect((await root.embeddings(['a'], which)).model).toBe('text-embedding-004');
    expect(named.requests.every((r) => r.url!.includes('text-embedding-004'))).toBe(true);
  });

  it('never hands another vendor\'s key, or ours, to the wrong server when that vendor fails', async () => {
    named.status = 400;
    await expect(embed('a', { provider: 'google', ...given(), maxRetries: 0 })).rejects.toThrow('Bad Request');
    await expect(embedMany(['a'], { provider: 'google', baseUrl: named.url, maxRetries: 0 })).rejects.toThrow('Bad Request');
    expect(named.requests.map((r) => r.headers.authorization)).toEqual([undefined, undefined]);
    await expect(embed('a', { provider: 'google', apiKey: 'my-key', backend: 'native' })).rejects.toThrow(/google/);
    await expect(embed('a', { model: 'voyage-3', apiKey: 'my-key' })).rejects.toThrow();
    expect(fromEnv.requests).toHaveLength(0);
  });

  it('an unknown prefix with a baseUrl is an OpenAI-compatible server', async () => {
    expect((await embed('a', { model: 'my-server/bge-m3', ...given() })).embedding).toEqual([1, 2]);
    expect(named.requests[0].headers.authorization).toBe('Bearer my-key');
  });
});
