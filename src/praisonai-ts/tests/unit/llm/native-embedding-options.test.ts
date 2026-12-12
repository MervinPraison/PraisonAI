import { embed, embedMany } from '../../../src/llm/embeddings';

const mockCreate = jest.fn();
const mockAISDKEmbed = jest.fn();
const mockAISDKEmbedMany = jest.fn();

jest.mock('openai', () => ({
  __esModule: true,
  default: jest.fn().mockImplementation(() => ({
    embeddings: { create: mockCreate },
  })),
}));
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
}));

beforeEach(() => {
  jest.clearAllMocks();
  mockCreate.mockResolvedValue({ data: [{ index: 0, embedding: [1, 0] }] });
});

it.each(['single', 'batch'] as const)('forwards cancellation, headers, and zero retries for a native %s request', async mode => {
  const input = mode === 'single' ? 'first' : ['first'];
  const signal = new AbortController().signal;
  const headers = { 'x-request-id': 'batch-1' };
  const options = { backend: 'native' as const, abortSignal: signal, headers, maxRetries: 0 };
  if (typeof input === 'string') await embed(input, options);
  else await embedMany(input, options);

  expect(mockCreate).toHaveBeenCalledWith(
    expect.objectContaining({ input }),
    expect.objectContaining({ signal, headers, maxRetries: 0 }),
  );
});

it.each(['single', 'batch'] as const)('does not fall back after cancelling a %s AI SDK request', async mode => {
  const controller = new AbortController();
  const aborted = new Error('request cancelled');
  const method = mode === 'single' ? mockAISDKEmbed : mockAISDKEmbedMany;
  method.mockImplementationOnce(async () => {
    controller.abort();
    throw aborted;
  });
  const options = { backend: 'auto' as const, abortSignal: controller.signal };
  const response = mode === 'single' ? embed('first', options) : embedMany(['first'], options);
  await expect(response).rejects.toBe(aborted);
  expect(mockCreate).not.toHaveBeenCalled();
});

it('retains automatic fallback after an uncancelled AI SDK failure', async () => {
  mockAISDKEmbed.mockRejectedValueOnce(new Error('provider unavailable'));
  await expect(embed('first', { backend: 'auto' })).resolves.toMatchObject({ embedding: [1, 0] });
  expect(mockCreate).toHaveBeenCalledTimes(1);
});
