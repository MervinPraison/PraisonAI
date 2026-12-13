import OpenAI from 'openai';
import { getOpenAIClient, resetOpenAIClient, OpenAIService } from '../../../src/llm/openai';
import { OpenAIProvider } from '../../../src/llm/providers/openai';
import { BaseLLM } from '../../../src/llm';

jest.mock('openai', () => ({ __esModule: true, default: jest.fn() }));

// Mirrors Python's OpenAIClient: a custom base URL (Ollama, LM Studio, ...)
// does not require OPENAI_API_KEY.
describe('OpenAI-compatible local server without an API key', () => {
  const savedKey = process.env.OPENAI_API_KEY;
  const savedBase = process.env.OPENAI_BASE_URL;
  const local = 'http://localhost:11434/v1';
  const lastOptions = () => jest.mocked(OpenAI).mock.calls.at(-1)?.[0];

  beforeEach(() => {
    (OpenAI as unknown as jest.Mock).mockClear();
    resetOpenAIClient();
    delete process.env.OPENAI_API_KEY;
    process.env.OPENAI_BASE_URL = local;
  });

  afterAll(() => {
    if (savedKey === undefined) delete process.env.OPENAI_API_KEY;
    else process.env.OPENAI_API_KEY = savedKey;
    if (savedBase === undefined) delete process.env.OPENAI_BASE_URL;
    else process.env.OPENAI_BASE_URL = savedBase;
    resetOpenAIClient();
  });

  it('getOpenAIClient uses a placeholder key', async () => {
    await getOpenAIClient();
    expect(lastOptions()).toMatchObject({ apiKey: 'not-needed', baseURL: local });
  });

  it('OpenAIService with an explicit baseURL uses a placeholder key', async () => {
    delete process.env.OPENAI_BASE_URL;
    const service = new OpenAIService('llama3', { baseURL: local });
    await service['getClient']();
    expect(lastOptions()).toMatchObject({ apiKey: 'not-needed', baseURL: local });
  });

  it('OpenAIProvider uses a placeholder key', () => {
    new OpenAIProvider('llama3');
    expect(lastOptions()?.apiKey).toBe('not-needed');
  });

  it('BaseLLM uses a placeholder key', () => {
    const llm = new BaseLLM({ model: 'llama3', baseURL: local });
    expect(llm.buildClientOptions().apiKey).toBe('not-needed');
  });

  it('keeps a configured environment key', async () => {
    process.env.OPENAI_API_KEY = 'test-environment-key';
    await getOpenAIClient();
    expect(lastOptions()?.apiKey).toBe('test-environment-key');
  });

  it.each(['', 'test-explicit-key'])('uses an explicit client credential (%j)', async apiKey => {
    process.env.OPENAI_API_KEY = 'test-environment-key';
    const service = new OpenAIService('llama3', { apiKey });
    await service['getClient']();
    expect(lastOptions()?.apiKey).toBe(apiKey);

    new OpenAIProvider('llama3', { apiKey, baseUrl: local });
    expect(lastOptions()).toMatchObject({ apiKey, baseURL: local });

    const llm = new BaseLLM({ model: 'llama3', apiKey, baseURL: local });
    await llm.getClient();
    expect(lastOptions()).toMatchObject({ apiKey, baseURL: local });
  });

  it('honours the auth and failover credential order and keeps their selected URLs', async () => {
    const authURL = 'http://localhost:1234/v1';
    const failoverURL = 'http://localhost:8000/v1';
    const createLLM = (authKey: string) => new BaseLLM({
      model: 'llama3',
      apiKey: 'test-explicit-key',
      baseURL: local,
      auth: () => ({ apiKey: authKey, baseURL: authURL }),
    });

    await createLLM('').getClient();
    expect(lastOptions()).toMatchObject({ apiKey: '', baseURL: authURL });

    await createLLM('test-auth-key')['getClientFor']({ apiKey: '', baseURL: failoverURL });
    expect(lastOptions()).toMatchObject({ apiKey: '', baseURL: failoverURL });
  });

  it.each([undefined, 'https://api.openai.com/v1'])('requires a key on the hosted fallback (%s)', async baseURL => {
    if (baseURL === undefined) delete process.env.OPENAI_BASE_URL;
    else process.env.OPENAI_BASE_URL = baseURL;
    await expect(getOpenAIClient()).rejects.toThrow('OPENAI_API_KEY not found');
    expect(OpenAI).not.toHaveBeenCalled();
  });

  it('preserves the provider SDK default when its base URL is explicitly empty', () => {
    new OpenAIProvider('llama3', { baseUrl: '' });
    expect(lastOptions()).toMatchObject({ apiKey: undefined, baseURL: '' });
  });
});
