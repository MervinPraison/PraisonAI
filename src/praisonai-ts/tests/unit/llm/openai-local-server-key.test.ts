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
  const lastKey = () => (OpenAI as unknown as jest.Mock).mock.calls.at(-1)?.[0].apiKey;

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
    expect(lastKey()).toBe('not-needed');
  });

  it('OpenAIService with an explicit baseURL uses a placeholder key', async () => {
    delete process.env.OPENAI_BASE_URL;
    const service = new OpenAIService('llama3', { baseURL: local });
    await (service as any).getClient();
    expect(lastKey()).toBe('not-needed');
  });

  it('OpenAIProvider uses a placeholder key', () => {
    new OpenAIProvider('llama3');
    expect(lastKey()).toBe('not-needed');
  });

  it('BaseLLM uses a placeholder key', () => {
    const llm = new BaseLLM({ model: 'llama3', baseURL: local });
    expect(llm.buildClientOptions().apiKey).toBe('not-needed');
  });

  it('keeps a real key when one is set', async () => {
    process.env.OPENAI_API_KEY = 'sk-real';
    await getOpenAIClient();
    expect(lastKey()).toBe('sk-real');
  });
});
