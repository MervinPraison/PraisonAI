/** OCRAgent against a local server that speaks Mistral's documented `POST /v1/ocr`. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { alarm } from '../../helpers/wait';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { OCRAgent } from '../../../src/agent/ocr';

const ANSWER = {
  model: 'mistral-ocr-2505',
  pages: [
    { index: 0, markdown: '# Invoice', images: [{ id: 'img-0.jpeg', image_base64: 'data:image/jpeg;base64,AAAA' }], dimensions: null },
    { index: 1, markdown: 'Total: 42', images: [], dimensions: null },
  ],
  usage_info: { pages_processed: 2, doc_size_bytes: 10 },
};

let server: ModelServer;
let folder: string;
const savedKey = process.env.MISTRAL_API_KEY;
beforeEach(async () => {
  delete process.env.MISTRAL_API_KEY;
  server = await startModelServer(() => ({ body: ANSWER }));
  folder = mkdtempSync(join(tmpdir(), 'ocr-'));
});
afterEach(async () => {
  if (savedKey === undefined) delete process.env.MISTRAL_API_KEY; else process.env.MISTRAL_API_KEY = savedKey;
  rmSync(folder, { recursive: true });
  await server.close();
});

const agent = (extra = {}) => new OCRAgent({ apiKey: 'key-1', baseUrl: server.url, verbose: false, ...extra });

it('reads a PDF by address, with the key from the environment', async () => {
  process.env.MISTRAL_API_KEY = 'key-env';
  const result = await agent({ apiKey: undefined }).extract('https://example.com/invoice.pdf');

  expect(server.requests).toHaveLength(1);
  const [request] = server.requests;
  expect([request.method, request.path]).toEqual(['POST', '/v1/ocr']);
  expect(request.headers.authorization).toBe('Bearer key-env');
  expect(request.body).toEqual({
    model: 'mistral-ocr-latest',
    document: { type: 'document_url', document_url: 'https://example.com/invoice.pdf' },
  });
  expect(result.text).toBe('# Invoice\n\nTotal: 42');
  expect(result.pages).toEqual([
    { index: 0, markdown: '# Invoice', images: ['data:image/jpeg;base64,AAAA'] },
    { index: 1, markdown: 'Total: 42' },
  ]);
  expect(result.metadata).toEqual({ model: 'mistral-ocr-2505', usage: { pages_processed: 2, doc_size_bytes: 10 } });
});

it('sends a local file along, as an image or a document', async () => {
  writeFileSync(join(folder, 'receipt.PNG'), 'png bytes');
  writeFileSync(join(folder, 'paper.pdf'), 'pdf bytes');

  expect(await agent().read(join(folder, 'receipt.PNG'))).toBe('# Invoice\n\nTotal: 42');
  await agent().extract(join(folder, 'paper.pdf'));

  const data = (type: string, text: string) => `data:${type};base64,${Buffer.from(text).toString('base64')}`;
  expect(server.requests.map((r) => r.body.document)).toEqual([
    { type: 'image_url', image_url: data('image/png', 'png bytes') },
    { type: 'document_url', document_url: data('application/pdf', 'pdf bytes') },
  ]);
});

it('forwards the options, a call before the agent', async () => {
  const reader = agent({ model: 'mistral-ocr-2505', ocr: { pages: [0], imageLimit: 3, includeImageBase64: true } });
  await reader.extract('https://example.com/scan.jpg', { pages: [1, 2] });
  expect(server.requests[0].body).toEqual({
    model: 'mistral-ocr-2505',
    document: { type: 'image_url', image_url: 'https://example.com/scan.jpg' },
    pages: [1, 2],
    image_limit: 3,
    include_image_base64: true,
  });
});

it('says what is missing instead of inventing text', async () => {
  await expect(agent({ apiKey: undefined }).extract('https://example.com/a.pdf')).rejects.toThrow(/MISTRAL_API_KEY/);
  await expect(agent({ llm: 'azure_ai/ocr' }).extract('https://example.com/a.pdf')).rejects.toThrow(/extractor/);
  await expect(agent().extract(join(folder, 'missing.pdf'))).rejects.toThrow(/ENOENT/);
  await expect(agent().extract(join(folder, 'notes.xyz'))).rejects.toThrow(/what kind of file/);
  expect(server.requests).toHaveLength(0);
});

it("passes on Mistral's refusal, and tries again after a busy answer", async () => {
  server.setScript([{ status: 401, body: { detail: 'Unauthorized' } }]);
  await expect(agent().extract('https://example.com/a.pdf')).rejects.toMatchObject({
    message: 'Mistral OCR answered 401: Unauthorized', status: 401,
  });
  server.setScript([{ status: 429, body: { message: 'slow down' }, headers: { 'retry-after-ms': '1' } }, { body: ANSWER }]);
  expect((await agent().extract('https://example.com/a.pdf')).pages).toHaveLength(2);
});

it('stops waiting after `timeout` seconds', async () => {
  server.setScript([{ hang: true }]);
  const time = alarm(50);
  const run = expect(agent({ ocr: { timeout: 0.05 } }).extract('https://example.com/a.pdf')).rejects.toThrow('did not answer within 0.05 s');
  await server.waitForRequests(1);
  await time.ring();
  time.restore();
  await run;
  expect(server.requests).toHaveLength(1);
});
