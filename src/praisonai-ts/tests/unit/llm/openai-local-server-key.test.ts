import { fakeFetch } from '../../helpers/fake-fetch';
import { getOpenAIClient, resetOpenAIClient, OpenAIService } from '../../../src/llm/openai';
import { OpenAIProvider } from '../../../src/llm/providers/openai';
import { BaseLLM, type LLMConfig } from '../../../src/llm';

jest.unmock('openai');

// Mirrors Python's OpenAIClient: a custom base URL (Ollama, LM Studio, ...)
// does not require OPENAI_API_KEY.
describe('OpenAI-compatible local server without an API key', () => {
  const savedKey = process.env.OPENAI_API_KEY;
  const savedBase = process.env.OPENAI_BASE_URL;
  const local = 'http://localhost:11434/v1';
  const { sent, restore } = fakeFetch(() => ({ choices: [{ message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }] }));
  /** Where the last request went, and with which key. */
  const last = () => ({ key: sent.at(-1)?.headers.authorization, url: sent.at(-1)?.url.replace('/chat/completions', '') });
  const ask = (provider: OpenAIProvider) => provider.generateText({ messages: [{ role: 'user', content: 'hi' }] });

  beforeEach(() => {
    sent.length = 0;
    resetOpenAIClient();
    delete process.env.OPENAI_API_KEY;
    process.env.OPENAI_BASE_URL = local;
  });

  afterAll(() => {
    restore();
    if (savedKey === undefined) delete process.env.OPENAI_API_KEY;
    else process.env.OPENAI_API_KEY = savedKey;
    if (savedBase === undefined) delete process.env.OPENAI_BASE_URL;
    else process.env.OPENAI_BASE_URL = savedBase;
    resetOpenAIClient();
  });

  it('getOpenAIClient uses a placeholder key', async () => {
    expect(await getOpenAIClient()).toMatchObject({ apiKey: 'not-needed', baseURL: local });
  });

  it('OpenAIService uses a placeholder key, with a base URL from the environment or its own', async () => {
    await new OpenAIService('llama3').generateText('hi');
    expect(last()).toEqual({ key: 'Bearer not-needed', url: local });
    delete process.env.OPENAI_BASE_URL;
    await new OpenAIService('llama3', { baseURL: `${local}/` }).generateText('hi');
    expect(last()).toEqual({ key: 'Bearer not-needed', url: local });
  });

  it('OpenAIProvider uses a placeholder key', async () => {
    await ask(new OpenAIProvider('llama3'));
    expect(last()).toEqual({ key: 'Bearer not-needed', url: local });
  });

  it('BaseLLM uses a placeholder key', () => {
    const llm = new BaseLLM({ model: 'llama3', baseURL: local });
    expect(llm.buildClientOptions().apiKey).toBe('not-needed');
  });

  it('keeps a configured environment key', async () => {
    process.env.OPENAI_API_KEY = 'test-environment-key';
    expect(await getOpenAIClient()).toMatchObject({ apiKey: 'test-environment-key' });
    await new OpenAIService('llama3').generateText('hi');
    expect(last().key).toBe('Bearer test-environment-key');
  });

  it.each(['', 'test-explicit-key'])('uses an explicit client credential (%j)', async apiKey => {
    process.env.OPENAI_API_KEY = 'test-environment-key';
    const expected = { key: `Bearer ${apiKey}`.trim(), url: local };
    await new OpenAIService('llama3', { apiKey }).generateText('hi');
    expect(last()).toEqual(expected);
    await ask(new OpenAIProvider('llama3', { apiKey, baseUrl: local }));
    expect(last()).toEqual(expected);
    await new BaseLLM({ model: 'llama3', apiKey, baseURL: local }).generate('hi');
    expect(last()).toEqual(expected);
  });

  it('honours the auth and failover credential order and keeps their selected URLs', async () => {
    const authURL = 'http://localhost:1234/v1';
    const failoverURL = 'http://localhost:8000/v1';
    const ask = (authKey: string, extra: Partial<LLMConfig> = {}) => new BaseLLM({
      model: 'llama3',
      apiKey: 'test-explicit-key',
      baseURL: local,
      auth: () => ({ apiKey: authKey, baseURL: authURL }),
      ...extra,
    }).generate('hi');

    await ask('');
    expect(last()).toEqual({ key: 'Bearer', url: authURL });

    await ask('test-auth-key', { failoverManager: { getNextProfile: () => ({ apiKey: '', baseURL: failoverURL }) } });
    expect(last()).toEqual({ key: 'Bearer', url: failoverURL });
  });

  it.each([undefined, 'https://api.openai.com/v1'])('requires a key on the hosted fallback (%s)', async baseURL => {
    if (baseURL === undefined) delete process.env.OPENAI_BASE_URL;
    else process.env.OPENAI_BASE_URL = baseURL;
    await expect(getOpenAIClient()).rejects.toThrow('OPENAI_API_KEY not found');
    await expect(new OpenAIService('gpt-4o-mini').generateText('hi')).rejects.toThrow('OPENAI_API_KEY not found');
    expect(() => new OpenAIProvider('gpt-4o-mini')).toThrow(/Missing credentials.*OPENAI_API_KEY/);
    expect(sent).toEqual([]);
  });

  it('sends an explicitly empty base URL to OpenAI, never with the placeholder key', async () => {
    expect(() => new OpenAIProvider('llama3', { baseUrl: '' })).toThrow('Missing credentials');
    await ask(new OpenAIProvider('llama3', { baseUrl: '', apiKey: 'k' }));
    expect(last()).toEqual({ key: 'Bearer k', url: 'https://api.openai.com/v1' });
  });
});
