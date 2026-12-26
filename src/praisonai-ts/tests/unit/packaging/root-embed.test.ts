/**
 * embed(), embedding() and embeddings() from the package root return vectors.
 *
 * They were exported from a module whose versions always threw, although the
 * docs import them from "praisonai". Runs against a real local HTTP server.
 */

import * as http from 'http';
import type { AddressInfo } from 'net';

import * as root from '../../../src';
import * as folder from '../../../src/embeddings';

// tests/__mocks__/openai.ts replaces the client in every suite; this one needs the real one.
jest.unmock('openai');

describe('embedding functions from the package root', () => {
  const saved = { key: process.env.OPENAI_API_KEY, url: process.env.OPENAI_BASE_URL };
  const requests: any[] = [];
  let server: http.Server;

  beforeAll(async () => {
    server = http.createServer((req, res) => {
      let raw = '';
      req.on('data', (chunk) => (raw += chunk));
      req.on('end', () => {
        const body = JSON.parse(raw);
        requests.push({ url: req.url, ...body });
        const inputs: string[] = Array.isArray(body.input) ? body.input : [body.input];
        const size = body.dimensions ?? 4;
        res.setHeader('content-type', 'application/json');
        res.end(
          JSON.stringify({
            object: 'list',
            model: body.model,
            data: inputs.map((text, index) => {
              const vector = new Array(size).fill(text.length);
              return {
                object: 'embedding',
                index,
                // The OpenAI client asks for base64 unless told otherwise.
                embedding:
                  body.encoding_format === 'base64'
                    ? Buffer.from(new Float32Array(vector).buffer).toString('base64')
                    : vector,
              };
            }),
            usage: { prompt_tokens: 3, total_tokens: 3 },
          })
        );
      });
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    process.env.OPENAI_API_KEY = 'dummy';
    process.env.OPENAI_BASE_URL = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`;
  });

  afterAll(async () => {
    if (saved.key === undefined) delete process.env.OPENAI_API_KEY;
    else process.env.OPENAI_API_KEY = saved.key;
    if (saved.url === undefined) delete process.env.OPENAI_BASE_URL;
    else process.env.OPENAI_BASE_URL = saved.url;
    server.closeAllConnections();
    await new Promise((resolve) => server.close(resolve));
  });

  beforeEach(() => {
    requests.length = 0;
  });

  it.each(['native', 'ai-sdk'] as const)('embed() returns a vector (%s)', async (backend) => {
    const result = await root.embed('hello', { backend });
    expect(result.embedding).toEqual([5, 5, 5, 5]);
    expect(result.dimensions).toBe(4);
    expect(result.model).toBe('text-embedding-3-small');
    expect(result.usage).toEqual({ tokens: 3, promptTokens: 3, totalTokens: 3 });
    expect(requests).toHaveLength(1);
    expect(requests[0]).toMatchObject({ url: '/v1/embeddings', model: 'text-embedding-3-small' });
    // Only a size the caller asked for is sent; older models reject the field.
    expect(requests[0].dimensions).toBeUndefined();
  });

  it('embedding() returns a vector', async () => {
    const { embedding } = await root.embedding('hey');
    expect(embedding).toEqual([3, 3, 3, 3]);
  });

  it('embeddings() returns one vector per text in one request', async () => {
    const result = await root.embeddings(['a', 'bb']);
    expect(result.embeddings).toEqual([
      [1, 1, 1, 1],
      [2, 2, 2, 2],
    ]);
    expect(result.usage?.tokens).toBe(3);
    expect(requests).toHaveLength(1);
  });

  it('sends the requested model and size, per call or from setEmbeddingConfig()', async () => {
    const one = await root.embed('x', { model: 'text-embedding-3-large', dimensions: 2 });
    expect(one.embedding).toHaveLength(2);
    expect(requests[0]).toMatchObject({ model: 'text-embedding-3-large', dimensions: 2 });

    root.setEmbeddingConfig({ dimensions: 3 });
    try {
      expect((await root.aembed('x')).embedding).toHaveLength(3);
    } finally {
      root.setEmbeddingConfig({ dimensions: undefined });
    }
    expect((await root.aembed('x')).embedding).toHaveLength(4);
  });

  it('gives the same functions from praisonai/embeddings', () => {
    expect(folder.embed).toBe(root.embed);
    expect(folder.embeddings).toBe(root.embeddings);
  });

  it.each([
    ['text-embedding-3-large', 3072], ['openai/text-embedding-3-small', 1536], ['google/gemini-embedding-2', 3072],
    ['gemini-embedding-001', 3072], ['mistral/mistral-embed', 1024], ['voyage-4', 1024], ['voyage-3-lite', 512],
    ['ollama/nomic-embed-text:v1.5', 768], ['all-MiniLM-L6-v2', 384], ['nobody-knows', 1536],
  ])('getDimensions(%s) is %d', (name, size) => {
    expect(root.getDimensions(name)).toBe(size);
  });
});
