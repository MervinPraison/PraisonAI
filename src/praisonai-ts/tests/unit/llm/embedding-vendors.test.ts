/** Mistral and Voyage embeddings: their own address, key and field names. */
import '../../helpers/http-model-server';
import { embed, embedMany, type EmbeddingOptions } from '../../../src/llm/embeddings';
import * as importAi from '../../../src/llm/providers/ai-sdk/import-ai';
import { embed as rootEmbed, setEmbeddingConfig } from '../../../src/embeddings';
import { Agent, aiEmbed, aiEmbedMany, EmbeddingAgent } from '../../../src';
import { Knowledge } from '../../../src/knowledge/knowledge';
import { embeddingOf } from '../../../src/memory/adapters';

const saved = { ...process.env };
let sent: Array<{ url: string; key: string | null; body: any }>;
beforeEach(() => {
  sent = [];
  for (const name of ['OPENAI_BASE_URL', 'PRAISONAI_BACKEND', 'MISTRAL_API_KEY', 'VOYAGE_API_KEY', 'OLLAMA_BASE_URL', 'OLLAMA_API_BASE', 'OLLAMA_HOST', 'OLLAMA_API_KEY']) delete process.env[name];
  process.env.OPENAI_API_KEY = 'openai-key';
  jest.spyOn(globalThis, 'fetch').mockImplementation(async (input: any, init: any) => {
    const body = JSON.parse(init.body);
    sent.push({ url: String(input), key: new Headers(init.headers).get('authorization'), body });
    const data = [body.input].flat().map((_: string, index: number) => ({ index, embedding: [index, 1] }));
    return new Response(JSON.stringify({ data, usage: { total_tokens: 2 } }), { headers: { 'content-type': 'application/json' } });
  });
});
afterEach(() => { process.env = { ...saved }; jest.restoreAllMocks(); });

it.each([
  [{ model: 'mistral/mistral-embed', dimensions: 256 }, 'https://api.mistral.ai/v1/embeddings', 'mistral-embed', 256],
  [{ provider: 'mistral' }, 'https://api.mistral.ai/v1/embeddings', 'mistral-embed', undefined],
  [{ model: 'voyage/voyage-4-lite' }, 'https://api.voyageai.com/v1/embeddings', 'voyage-4-lite', undefined],
  [{ provider: 'anthropic' }, 'https://api.voyageai.com/v1/embeddings', 'voyage-3', undefined],
])('%j', async (options, url, model, size) => {
  Object.assign(process.env, { MISTRAL_API_KEY: 'vendor-key', VOYAGE_API_KEY: 'vendor-key' });
  expect((await embed('a', options)).embedding).toEqual([0, 1]);
  expect(sent).toEqual([{ url, key: 'Bearer vendor-key', body: { model, input: 'a', ...(size ? { output_dimension: size } : {}) } }]);
});

it('uses a key given for the vendor, and never one given for another', async () => {
  expect((await rootEmbed('a', { provider: 'mistral', apiKey: 'mine' })).model).toBe('mistral-embed');
  expect(sent[0].key).toBe('Bearer mine');
  await expect(embed('a', { provider: 'anthropic', apiKey: 'claude-key' })).rejects.toThrow('VOYAGE_API_KEY');
  await expect(embed('a', { model: 'mistral/mistral-embed' })).rejects.toThrow('MISTRAL_API_KEY');
  expect(sent).toHaveLength(1);
});

it('sends Voyage at most 1,000 texts at once', async () => {
  const { embeddings } = await embedMany(Array(1500).fill('a'), { provider: 'voyage', apiKey: 'k' });
  expect(embeddings).toHaveLength(1500);
  expect(sent.map(({ body }) => body.input.length)).toEqual([1000, 500]);
});

it.each([
  [undefined, { error: { message: "Invalid 'input': maximum request size is 300000 tokens per request." } }],
  ['mistral', { message: 'Too many tokens overall, split into more batches.' }],
  ['voyage', { detail: 'The max allowed tokens per submitted batch is 320000. Please lower the number of tokens in the batch.' }],
])('sends smaller batches when %s finds one too long', async (provider, refusal) => {
  const answer = (globalThis.fetch as jest.Mock).getMockImplementation()!;
  (globalThis.fetch as jest.Mock).mockImplementation(async (input, init) => {
    const texts: string[] = JSON.parse(init.body).input;
    if (texts.length > 3) return new Response(JSON.stringify(refusal), { status: 400, headers: { 'content-type': 'application/json' } });
    return answer(input, init);
  });
  const { embeddings, usage } = await embedMany(['1', '2', '3', '4', '5', '6', '7'], { provider, ...(provider ? { apiKey: 'k' } : {}) });
  expect(embeddings).toHaveLength(7);
  expect(usage).toEqual({ tokens: 8 });
  expect(sent.map(({ body }) => body.input)).toEqual([['1', '2'], ['3', '4'], ['5', '6'], ['7']]);
});

const [OPENAI, MISTRAL, VOYAGE] = ['api.openai.com', 'api.mistral.ai', 'api.voyageai.com'].map((host) => `https://${host}/v1/embeddings`);
const asked = () => sent.map(({ url, key, body }) => [url, key, body.model, body.dimensions ?? body.output_dimension]);

describe('the settings for the whole program', () => {
  beforeEach(() => { Object.assign(process.env, { MISTRAL_API_KEY: 'mistral-key', VOYAGE_API_KEY: 'voyage-key' }); });
  afterEach(() => setEmbeddingConfig({ model: undefined, provider: undefined, apiKey: undefined, baseUrl: undefined, dimensions: undefined, headers: undefined }));

  it('are for the vendor they were set with', async () => {
    setEmbeddingConfig({ apiKey: 'shared', dimensions: 256, headers: { 'x-a': '1' } });
    await rootEmbed('a');
    await rootEmbed('a', { model: 'text-embedding-3-large' });
    await rootEmbed('a', { model: 'mistral/mistral-embed' });
    await rootEmbed('a', { model: 'mistral-embed' });
    await rootEmbed('a', { model: 'voyage-4' });
    await rootEmbed('a', { provider: 'mistral', dimensions: 64 });
    await new EmbeddingAgent({ verbose: false }).embed('a', { provider: 'mistral' });
    await new EmbeddingAgent({ verbose: false, apiKey: 'mine' }).embed('a', { model: 'voyage-4' });
    expect(asked()).toEqual([
      [OPENAI, 'Bearer shared', 'text-embedding-3-small', 256],
      [OPENAI, 'Bearer shared', 'text-embedding-3-large', 256],
      [MISTRAL, 'Bearer mistral-key', 'mistral-embed', undefined],
      [MISTRAL, 'Bearer mistral-key', 'mistral-embed', undefined],
      [VOYAGE, 'Bearer voyage-key', 'voyage-4', undefined],
      [MISTRAL, 'Bearer mistral-key', 'mistral-embed', 64],
      [MISTRAL, 'Bearer mistral-key', 'mistral-embed', undefined],
      [VOYAGE, 'Bearer voyage-key', 'voyage-4', undefined],
    ]);
  });

  it('serve that vendor, and no other', async () => {
    setEmbeddingConfig({ provider: 'mistral', apiKey: 'shared', dimensions: 256 });
    await rootEmbed('a');
    await rootEmbed('a', { model: 'codestral-embed' });
    await rootEmbed('a', { model: 'text-embedding-3-small' });
    expect(asked()).toEqual([
      [MISTRAL, 'Bearer shared', 'mistral-embed', 256],
      [MISTRAL, 'Bearer shared', 'codestral-embed', 256],
      [OPENAI, 'Bearer openai-key', 'text-embedding-3-small', undefined],
    ]);
  });

  it('with an address of your own serve every model, but a call to another address does not get the key', async () => {
    setEmbeddingConfig({ baseURL: 'http://gateway/v1', apiKey: 'shared' });
    await rootEmbed('a', { model: 'voyage-4' });
    await rootEmbed('a', { model: 'gemini-embedding-2' });
    await rootEmbed('a', { baseUrl: 'http://other/v1' });
    expect(sent.map(({ url, key }) => [url, key])).toEqual([
      ['http://gateway/v1/embeddings', 'Bearer shared'], ['http://gateway/v1/embeddings', 'Bearer shared'], ['http://other/v1/embeddings', 'Bearer openai-key'],
    ]);
  });

  it('are used by aiEmbed, which goes to the vendor of the model', async () => {
    await aiEmbed({ model: 'mistral/mistral-embed', value: 'a' });
    expect(await aiEmbedMany({ model: 'voyage-4', values: ['a', 'b'] })).toEqual({ embeddings: [[0, 1], [1, 1]], usage: { tokens: 2 } });
    setEmbeddingConfig({ provider: 'mistral', apiKey: 'shared' });
    await aiEmbed({ value: 'a' });
    expect(asked().map(([url, key]) => [url, key])).toEqual([[MISTRAL, 'Bearer mistral-key'], [VOYAGE, 'Bearer voyage-key'], [MISTRAL, 'Bearer shared']]);
    await expect(aiEmbed({ model: 'nonsense/x', value: 'a' })).rejects.toThrow("Unknown embedding provider 'nonsense'");
  });

  it.each([['ai', '@ai-sdk/openai', '@ai-sdk/google'], ['@ai-sdk/openai', '@ai-sdk/google']])('aiEmbed needs no AI SDK package for OpenAI models, and names it for others (without %s)', async (...missing) => {
    for (const name of missing) jest.doMock(name, () => { throw Object.assign(new Error(`Cannot find module '${name}'\nRequire stack:\n- x`), { code: 'MODULE_NOT_FOUND' }); });
    process.env.GOOGLE_API_KEY = 'google-key';
    try {
      await jest.isolateModulesAsync(async () => {
        const ai = await import('../../../src/ai/embed');
        expect(await ai.embed({ model: 'text-embedding-3-small', value: 'a' })).toEqual({ embedding: [0, 1], usage: { tokens: 2 } });
        expect((await ai.embedMany({ model: 'text-embedding-3-small', values: ['a', 'b'] })).embeddings).toHaveLength(2);
        expect(asked().map(([url]) => url)).toEqual(Array(2).fill('https://api.openai.com/v1/embeddings'));
        await expect(ai.embed({ model: 'google/gemini-embedding-2', value: 'a' })).rejects.toThrow('npm install ai @ai-sdk/google');
      });
    } finally {
      missing.forEach((name) => jest.dontMock(name));
    }
  });

  it('do not decide where aiEmbed sends a key and an address of its own', async () => {
    await aiEmbed({ model: 'text-embedding-3-small', value: 'a', apiKey: 'mine', baseUrl: 'http://own/v1' } as any);
    expect(asked()).toEqual([['http://own/v1/embeddings', 'Bearer mine', 'text-embedding-3-small', undefined]]);
  });

  it('say where Ollama is, for memory and knowledge too, and OPENAI_BASE_URL does not', async () => {
    process.env.OPENAI_BASE_URL = 'http://gateway/v1';
    const embedder = { provider: 'ollama', config: { model: 'm' } };
    const both = async () => {
      await new Knowledge({ embedder }).add('text');
      await embeddingOf({ embedder }).embed('text', 'ollama/m');
    };
    await both();
    setEmbeddingConfig({ provider: 'ollama', baseUrl: 'http://gpu:11434/v1' });
    await both();
    expect(sent.map(({ url, key }) => [new URL(url).host, key])).toEqual([
      ...Array(2).fill(['127.0.0.1:11434', 'Bearer ollama']), ...Array(2).fill(['gpu:11434', 'Bearer ollama']),
    ]);
  });
});

it('memory keeps the key and address of its embedder beside an embeddingModel', async () => {
  const { embed: embedText, model } = embeddingOf({ embeddingModel: 'big', embedder: { provider: 'openai', config: { api_key: 'mine', base_url: 'http://own/v1' } } });
  await embedText('a', model);
  expect(asked()).toEqual([['http://own/v1/embeddings', 'Bearer mine', 'big', undefined]]);
});

describe('the vendor of a name', () => {
  it('is known without a prefix', async () => {
    process.env.GOOGLE_GENERATIVE_AI_API_KEY = 'google-key';
    await embed('a', { model: 'mistral-embed', apiKey: 'mine' });
    await embed('a', { model: 'anthropic/voyage-3', apiKey: undefined }).catch((error) => expect(error.message).toContain('VOYAGE_API_KEY'));
    await embed('a', { model: 'gemini-embedding-2', maxRetries: 0 }).catch(() => undefined); // the answer is not in Google's format
    expect(sent.map(({ url }) => new URL(url).host)).toEqual(['api.mistral.ai', 'generativelanguage.googleapis.com']);
  });

  it('says nothing on a server of your own', async () => {
    process.env.OPENAI_BASE_URL = 'http://gateway/v1';
    Object.assign(process.env, { MISTRAL_API_KEY: 'mistral-key', GOOGLE_GENERATIVE_AI_API_KEY: 'google-key' });
    for (const model of ['mistral-embed', 'gemini-embedding-2']) expect((await embed('a', { model })).model).toBe(model);
    expect(sent.map(({ url }) => url)).toEqual(Array(2).fill('http://gateway/v1/embeddings'));
  });

  it('is an error when nobody knows it, and nothing is sent', async () => {
    await expect(embed('a', { provider: 'nonsense' })).rejects.toThrow(/Unknown embedding provider 'nonsense'.*mistral.*baseUrl/);
    await expect(embedMany(['a'], { model: 'nonsense/x' })).rejects.toThrow("'nonsense'");
    await expect(new Knowledge({ embedder: { provider: 'nonsense' } }).add('text')).rejects.toThrow("'nonsense'");
    expect(sent).toEqual([]);
  });

  it('is this computer for Ollama, with or without /v1', async () => {
    await embed('a', { model: 'ollama/nomic-embed-text' });
    await new Knowledge({ embedder: { provider: 'ollama', config: { model: 'nomic-embed-text', ollama_base_url: 'http://gpu:11434' } } }).add('text');
    expect(asked()).toEqual([
      ['http://127.0.0.1:11434/v1/embeddings', 'Bearer ollama', 'nomic-embed-text', undefined],
      ['http://gpu:11434/v1/embeddings', 'Bearer ollama', 'nomic-embed-text', undefined],
    ]);
  });

  it("is what Python's embedder block says, also in the knowledge of an agent", async () => {
    const embedder: any = { provider: 'ollama', config: { model: 'nomic-embed-text' } };
    const agent = new Agent({ instructions: 'x', llm: 'gpt-4o-mini', verbose: false, knowledge: { sources: ['Refunds take 5 days.'], embedder } });
    expect((await agent.retrieve('refunds')).citations).toHaveLength(1);
    expect(new Set(asked().map(String))).toEqual(new Set(['http://127.0.0.1:11434/v1/embeddings,Bearer ollama,nomic-embed-text,']));
  });
});

describe('backend selection and fallback in embed() and embedMany()', () => {
  const callers: Array<[string, (options: EmbeddingOptions) => Promise<{ backend?: string }>]> = [
    ['embed', (options) => embed('a', options)],
    ['embedMany', (options) => embedMany(['a', 'b'], options)],
  ];

  describe.each(callers)('%s', (_name, run) => {
    it('falls back to the built-in client when the AI SDK fails', async () => {
      process.env.OPENAI_BASE_URL = 'http://gateway/v1';
      process.env.GOOGLE_GENERATIVE_AI_API_KEY = 'google-key';
      const boom = jest.fn().mockRejectedValue(new Error('ai-sdk unavailable'));
      jest.spyOn(importAi, 'importAISDK').mockResolvedValue({ embed: boom, embedMany: boom } as any);

      const result = await run({ model: 'google/gemini-embedding-2' });
      expect(result.backend).toBe('native');
      expect(sent.map(({ url }) => url)).toEqual(['http://gateway/v1/embeddings']);
    });

    it('throws the AI SDK error when backend is forced to ai-sdk', async () => {
      const boom = jest.fn().mockRejectedValue(new Error('forced ai-sdk failed'));
      jest.spyOn(importAi, 'importAISDK').mockResolvedValue({ embed: boom, embedMany: boom } as any);

      await expect(run({ model: 'text-embedding-3-small', backend: 'ai-sdk' })).rejects.toThrow('forced ai-sdk failed');
      expect(sent).toEqual([]);
    });

    it('does not fall back to the built-in client when the caller aborts', async () => {
      process.env.OPENAI_BASE_URL = 'http://gateway/v1';
      process.env.GOOGLE_GENERATIVE_AI_API_KEY = 'google-key';
      const controller = new AbortController();
      const abort = jest.fn().mockImplementation(async () => {
        controller.abort();
        throw new Error('caller aborted');
      });
      jest.spyOn(importAi, 'importAISDK').mockResolvedValue({ embed: abort, embedMany: abort } as any);

      await expect(run({ model: 'google/gemini-embedding-2', abortSignal: controller.signal })).rejects.toThrow('caller aborted');
      expect(sent).toEqual([]);
    });

    it('does not swallow the AI SDK error when the built-in client refuses the model', async () => {
      const boom = jest.fn().mockRejectedValue(new Error('google sdk error'));
      jest.spyOn(importAi, 'importAISDK').mockResolvedValue({ embed: boom, embedMany: boom } as any);

      await expect(run({ model: 'google/gemini-embedding-2', apiKey: 'google-key' })).rejects.toThrow('google sdk error');
      expect(sent).toEqual([]);
    });
  });

  it('embedMany([]) answers an empty list even with an unknown model', async () => {
    expect(await embedMany([], { model: 'nonsense/x' })).toEqual({ embeddings: [] });
    expect(sent).toEqual([]);
  });
});
