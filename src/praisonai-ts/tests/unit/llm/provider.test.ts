/**
 * createProvider(): the same calls and the same answers on every built-in
 * provider, over real HTTP. How a model name picks its provider is covered by
 * tests/unit/providers/provider-factory.test.ts.
 */
import { startModelServer, type ModelServer, type ScriptedReply } from '../../helpers/http-model-server';
import { createProvider, type LLMProvider, type ProviderConfig } from '../../../src/llm/providers';

const MODELS = ['openai/gpt-4o-mini', 'anthropic/claude-3-5-sonnet', 'google/gemini-2.0-flash'];
const ask = { messages: [{ role: 'user' as const, content: 'Hello' }] };
const USAGE = { promptTokens: 7, completionTokens: 3, totalTokens: 10 };

let server: ModelServer;
afterEach(() => server.close());

const provider = async (model: string, script: ScriptedReply[], config: ProviderConfig = {}): Promise<LLMProvider> => {
  server = await startModelServer(script);
  const baseUrl = model.startsWith('openai') ? server.url : model.startsWith('google') ? server.geminiUrl : server.origin;
  return createProvider(model, { apiKey: 'test', baseUrl, ...config });
};

describe.each(MODELS)('%s', (model) => {
  it('answers with text and the tokens it used', async () => {
    const llm = await provider(model, [{ text: 'Hi there', usage: { prompt: 7, completion: 3 } }]);
    expect(await llm.generateText({ ...ask, temperature: 0.7 })).toMatchObject({ text: 'Hi there', finishReason: 'stop', usage: USAGE });
  });

  it('streams pieces, to the reader and to onToken', async () => {
    const llm = await provider(model, [{ chunks: ['one ', 'two ', 'three'] }]);
    const tokens: string[] = [];
    const pieces: string[] = [];
    for await (const chunk of await llm.streamText({ ...ask, onToken: (token) => tokens.push(token) })) {
      if (chunk.text) pieces.push(chunk.text);
    }
    expect(pieces).toEqual(['one ', 'two ', 'three']);
    expect(tokens).toEqual(pieces);
  });

  it('offers tools and returns the call the model made', async () => {
    const llm = await provider(model, [{ tools: [{ name: 'get_weather', args: { location: 'London' } }] }]);
    const parameters = { type: 'object', properties: { location: { type: 'string' } }, required: ['location'] };
    const result = await llm.generateText({ ...ask, tools: [{ name: 'get_weather', description: 'Get weather', parameters }] });
    expect(server.requests[0].toolNames).toEqual(['get_weather']);
    expect(result.toolCalls).toHaveLength(1);
    expect(result.toolCalls![0].function.name).toBe('get_weather');
    expect(JSON.parse(result.toolCalls![0].function.arguments)).toEqual({ location: 'London' });
  });

  it('returns an object for a schema', async () => {
    // Claude is asked through a tool, the others for JSON text.
    const reply = { name: 'Ada' };
    const llm = await provider(model, [{ text: JSON.stringify(reply) }]);
    server.setScript((request) => request.toolNames.length
      ? { tools: [{ name: request.toolNames[0], args: reply }] }
      : { text: JSON.stringify(reply) });
    const { object } = await llm.generateObject({ ...ask, schema: { type: 'object', properties: { name: { type: 'string' } } } });
    expect(object).toEqual(reply);
  });

  it('tries again after a rate limit', async () => {
    // The wait between tries is about a second; only that one is shortened.
    const real = setTimeout;
    const wait = jest.spyOn(global, 'setTimeout').mockImplementation(((fn: () => void, ms = 0) =>
      real(fn, ms >= 300 && ms <= 2000 ? 1 : ms)) as typeof setTimeout);
    try {
      const llm = await provider(model, [{ status: 429 }, { text: 'ok' }], { maxRetries: 1 });
      expect((await llm.generateText(ask)).text).toBe('ok');
    } finally {
      wait.mockRestore();
    }
    expect(server.requests).toHaveLength(2);
  });

  it('rejects a wrong key at once', async () => {
    const llm = await provider(model, [{ status: 401, error: { message: 'Bad key' } }, { text: 'never' }]);
    await expect(llm.generateText(ask)).rejects.toMatchObject({ status: 401 });
    expect(server.requests).toHaveLength(1);
  });

  it('leaves the key out of an error that quotes it', async () => {
    const llm = await provider(model, [{ status: 401, error: { message: 'Wrong key: k-0123456789.' } }], { apiKey: 'k-0123456789' });
    await expect(llm.generateText(ask)).rejects.toThrow('Wrong key: [REDACTED].');
  });
});

it('gives up on a slow answer after `timeout` (OpenAI)', async () => {
  const llm = await provider('openai/gpt-4o-mini', [{ hang: true }], { timeout: 50, maxRetries: 0 });
  // In Jest the client cannot tell the abort of its own timer from a lost connection.
  await expect(llm.generateText(ask)).rejects.toThrow(/timed out|connection error/i);
});
