import { embed, embedMany } from '../../../src/llm/embeddings';
import { fakeFetch } from '../../helpers/fake-fetch';

const mockCreate = jest.fn();
const mockAISDKEmbed = jest.fn();
const mockAISDKEmbedMany = jest.fn();
const { sent, restore } = fakeFetch((...args) => mockCreate(...args));

jest.mock('ai', () => ({
  embed: (...args: unknown[]) => mockAISDKEmbed(...args),
  embedMany: (...args: unknown[]) => mockAISDKEmbedMany(...args),
}));
jest.mock('../../../src/llm/backend-resolver', () => ({
  isAISDKAvailable: jest.fn().mockResolvedValue(true),
  getPreferredBackend: jest.fn().mockReturnValue('auto'),
}));
jest.mock('../../../src/llm/providers/ai-sdk/provider-map', () => ({
  createAISDKProvider: jest.fn().mockResolvedValue({ textEmbeddingModel: () => ({}) }),
  getCustomProvider: () => undefined,
}));

// A gateway that may serve other vendors' models is what the fallback goes to.
const savedBase = process.env.OPENAI_BASE_URL;
afterAll(() => {
  restore();
  if (savedBase === undefined) delete process.env.OPENAI_BASE_URL;
  else process.env.OPENAI_BASE_URL = savedBase;
});
beforeEach(() => {
  process.env.OPENAI_BASE_URL = 'http://gateway.test/v1';
  jest.clearAllMocks();
  sent.length = 0;
  mockCreate.mockResolvedValue({ data: [{ index: 0, embedding: [1, 0] }] });
});

it.each(['single', 'batch'] as const)('forwards cancellation, headers, and zero retries for a native %s request', async mode => {
  const input = mode === 'single' ? 'first' : ['first'];
  const controller = new AbortController();
  const headers = { 'x-request-id': 'batch-1' };
  const options = { backend: 'native' as const, abortSignal: controller.signal, headers, maxRetries: 0 };
  const run = () => (typeof input === 'string' ? embed(input, options) : embedMany(input, options));
  await run();
  expect(sent).toEqual([expect.objectContaining({
    url: 'http://gateway.test/v1/embeddings',
    body: expect.objectContaining({ input, encoding_format: 'float' }),
    headers: expect.objectContaining(headers),
  })]);

  mockCreate.mockRejectedValue(Object.assign(new Error('busy'), { status: 503 }));
  await expect(run()).rejects.toMatchObject({ status: 503 });
  expect(sent).toHaveLength(2);

  controller.abort();
  await expect(run()).rejects.toMatchObject({ name: 'AbortError' });
  expect(sent).toHaveLength(2);
});

it.each(['single', 'batch'] as const)('does not fall back after cancelling a %s AI SDK request', async mode => {
  const controller = new AbortController();
  const aborted = new Error('request cancelled');
  const method = mode === 'single' ? mockAISDKEmbed : mockAISDKEmbedMany;
  method.mockImplementationOnce(async () => {
    controller.abort();
    throw aborted;
  });
  const options = { backend: 'auto' as const, model: 'google/gemini-embedding-2', abortSignal: controller.signal };
  const response = mode === 'single' ? embed('first', options) : embedMany(['first'], options);
  await expect(response).rejects.toBe(aborted);
  expect(mockCreate).not.toHaveBeenCalled();
});

it('retains automatic fallback after an uncancelled AI SDK failure', async () => {
  mockAISDKEmbed.mockRejectedValueOnce(new Error('provider unavailable'));
  await expect(embed('first', { backend: 'auto', model: 'google/gemini-embedding-2' })).resolves.toMatchObject({ embedding: [1, 0] });
  expect(mockAISDKEmbed).toHaveBeenCalledTimes(1);
  expect(mockCreate).toHaveBeenCalledTimes(1);
});
