/** Everything in `praisonai/ai` that talks to OpenAI uses `OPENAI_BASE_URL`, with every version of `ai`. */
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { z } from 'zod';
import { embed } from '../../../src/ai/embed';
import { setEmbeddingConfig } from '../../../src/embeddings';
import { generateImage } from '../../../src/ai/generate-image';
import { generateObject } from '../../../src/ai/generate-object';
import { generateText, streamText } from '../../../src/ai/generate-text';
import { createModel, getModel, parseModel } from '../../../src/ai/models';
import { generateSpeech, transcribe } from '../../../src/ai/speech';
import { parseModelString } from '../../../src/llm/model-string';

describe('OPENAI_BASE_URL', () => {
  const saved = { ...process.env };
  let server: http.Server;
  let url: string;
  let requests: Array<{ path: string; key?: string; body: Buffer }>;

  beforeAll(async () => {
    server = http.createServer((req, res) => {
      const parts: Buffer[] = [];
      req.on('data', part => parts.push(part));
      req.on('end', () => {
        requests.push({ path: req.url!, key: req.headers.authorization, body: Buffer.concat(parts) });
        if (req.url!.endsWith('/speech')) return res.end(Buffer.from([7, 8, 9]));
        res.setHeader('content-type', 'application/json');
        res.end(JSON.stringify({ text: 'heard' }));
      });
    });
    await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
    url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`;
  });
  afterAll(() => new Promise(resolve => server.close(resolve)));
  beforeEach(() => {
    requests = [];
    process.env.OPENAI_API_KEY = 'env-key';
    process.env.OPENAI_BASE_URL = `${url}/`;
  });
  afterEach(() => {
    process.env = { ...saved };
    jest.dontMock('@ai-sdk/openai');
    jest.dontMock('ai');
  });

  it('embed() keeps to the backend and the retries of setEmbeddingConfig()', async () => {
    jest.doMock('ai', () => { throw new Error('the AI SDK is not wanted'); });
    setEmbeddingConfig({ model: 'openai/text-embedding-3-small', backend: 'native', maxRetries: 0 });
    try {
      await expect(embed({ value: 'hi' })).rejects.not.toThrow('not wanted'); // this server knows no vectors
      expect(requests.map(({ path }) => path)).toEqual(['/v1/embeddings']);
    } finally {
      setEmbeddingConfig({ model: undefined, backend: undefined, maxRetries: undefined });
    }
  });

  it('is used by generateSpeech()', async () => {
    const { audio } = await generateSpeech({ model: 'openai/tts-1', text: 'hi' });
    expect([...audio]).toEqual([7, 8, 9]);
    expect(requests).toEqual([expect.objectContaining({ path: '/v1/audio/speech', key: 'Bearer env-key' })]);
  });

  it('is used by transcribe(), which sends the audio and nothing else', async () => {
    const { text } = await transcribe({ model: 'openai/whisper-1', audio: Buffer.from('SOUND') });
    expect(text).toBe('heard');
    expect(requests[0].path).toBe('/v1/audio/transcriptions');
    expect(requests[0].body.toString('latin1')).toContain('\r\n\r\nSOUND\r\n--');
  });

  it('needs no key for a local server', async () => {
    delete process.env.OPENAI_API_KEY;
    await generateSpeech({ model: 'tts-1', text: 'hi' });
    expect(requests).toHaveLength(1);
    delete process.env.OPENAI_BASE_URL;
    await expect(generateSpeech({ model: 'tts-1', text: 'hi' })).rejects.toThrow('OPENAI_API_KEY');
  });

  it('is not used by generateImage() for the models of another provider', async () => {
    jest.doMock('@ai-sdk/fal', () => ({
      createFal: (settings: object) => jest.requireActual('@ai-sdk/openai-compatible')
        .createOpenAICompatible({ name: 'fal', apiKey: 'fal-key', baseURL: url.replace('/v1', '/fal'), ...settings }),
    }), { virtual: true });
    await generateImage({ model: 'fal/fal-ai/flux/dev', prompt: 'a fox', maxRetries: 0 }).catch(() => { /* The answer holds no picture. */ });
    expect(requests).toEqual([expect.objectContaining({ path: '/fal/images/generations', key: 'Bearer fal-key' })]);
    expect(JSON.parse(String(requests[0].body))).toMatchObject({ model: 'fal-ai/flux/dev', prompt: 'a fox' });
    jest.dontMock('@ai-sdk/fal');
  });

  it('is not used by getModel() and createModel() for the models of another provider', async () => {
    jest.doMock('@ai-sdk/mistral', () => ({
      createMistral: (settings: object) => jest.requireActual('@ai-sdk/openai-compatible')
        .createOpenAICompatible({ name: 'mistral', apiKey: 'mistral-key', baseURL: url.replace('/v1', '/mistral'), ...settings }),
    }), { virtual: true });
    const ask = async (model: Promise<any>) => {
      requests = [];
      await generateText({ model: await model, prompt: 'x', maxRetries: 0 }).catch(() => { /* The answer is no completion. */ });
      return requests.map(({ path, key, body }) => [path.replace(/(chat.completions|responses)$/, '*'), key, JSON.parse(String(body)).model]);
    };
    expect(await ask(getModel('mistral/mistral-small'))).toEqual([['/mistral/*', 'Bearer mistral-key', 'mistral-small']]);
    expect(await ask(createModel('mistral/mistral-small', { baseURL: url, apiKey: 'given' }))).toEqual([['/v1/*', 'Bearer given', 'mistral-small']]);
    // Without a provider in front, a server of your own has the name; OpenAI does not.
    expect(await ask(getModel('mistral-small'))).toEqual([['/v1/*', 'Bearer env-key', 'mistral-small']]);
    delete process.env.OPENAI_BASE_URL;
    expect(await ask(getModel('mistral-small'))).toEqual([['/mistral/*', 'Bearer mistral-key', 'mistral-small']]);
    jest.dontMock('@ai-sdk/mistral');
  });

  it('is not used by generateText(), generateObject() and streamText() for the models of another provider', async () => {
    jest.doMock('@ai-sdk/mistral', () => ({
      createMistral: (settings: object) => jest.requireActual('@ai-sdk/openai-compatible')
        .createOpenAICompatible({ name: 'mistral', apiKey: 'mistral-key', baseURL: url.replace('/v1', '/mistral'), ...settings }),
    }), { virtual: true });
    const calls: Array<(model: string) => Promise<unknown>> = [
      (model) => generateText({ model, prompt: 'x', maxRetries: 0 }),
      (model) => generateObject({ model, prompt: 'x', schema: z.object({}) as any, maxRetries: 0 }),
      async (model) => { for await (const _ of (await streamText({ model, prompt: 'x', maxRetries: 0 })).fullStream); },
    ];
    for (const call of calls) {
      const ask = async (model: string) => {
        requests = [];
        await call(model).catch(() => { /* The answer is no completion. */ });
        return requests.map(({ path, key, body }) => [path.replace(/(chat.completions|responses)$/, '*'), key, JSON.parse(String(body)).model]);
      };
      expect(await ask('mistral/mistral-small')).toEqual([['/mistral/*', 'Bearer mistral-key', 'mistral-small']]);
      // A server of your own has these names, also those that are an alias of getModel().
      for (const name of ['mistral-small', 'deepseek-r1', 'llama3.2']) expect(await ask(name)).toEqual([['/v1/*', 'Bearer env-key', name]]);
    }
    jest.dontMock('@ai-sdk/mistral');
  });

  it.each([undefined, 'http://localhost:8000/v1'])('getModel() and an Agent take the same provider for a plain name (address: %s)', (address) => {
    if (address) process.env.OPENAI_BASE_URL = address;
    else delete process.env.OPENAI_BASE_URL;
    const names = ['gpt-4o-2024-08-06', 'o3-pro', 'claude3', 'claude-sonnet-5-5', 'gemini', 'gemini-3-flash', 'deepseek', 'deepseek-chat',
      'llama3', 'llama3.2', 'llama-3.3-70b-versatile', 'mistral-small-latest', 'grok-4', 'qwen3', 'my-own-model'];
    const seen = Object.fromEntries(names.map((name) => [name, parseModel(name).provider]));
    expect(seen).toEqual(Object.fromEntries(names.map((name) => [name, parseModelString(name).providerId])));
    expect(seen).toMatchObject({ claude3: 'anthropic', gemini: 'google', llama3: 'openai', 'deepseek-chat': address ? 'openai' : 'deepseek' });
  });

  it('getModel() knows the short names of NVIDIA', async () => {
    Object.assign(process.env, { NVIDIA_API_KEY: 'nv', NVIDIA_NIM_API_BASE: url });
    await generateText({ model: await getModel('nvidia/nemotron-super'), prompt: 'x', maxRetries: 0 }).catch(() => { /* The answer is no completion. */ });
    expect(JSON.parse(String(requests[0].body)).model).toBe('nvidia/nemotron-3-super-120b-a12b');
  });

  it('createModel() finds the keys that getModel() finds', async () => {
    for (const name of ['OPENAI_API_KEY', 'OPENAI_BASE_URL', 'GOOGLE_API_KEY', 'GOOGLE_GENERATIVE_AI_API_KEY']) delete process.env[name];
    process.env.GEMINI_API_KEY = 'gemini-key';
    const ask = async (name: string) =>
      generateText({ model: await createModel(name, { baseURL: url }), prompt: 'x', maxRetries: 0 }).catch((error: Error) => error.message);
    expect(await ask('google/gemini-x')).not.toContain('key is missing');
    expect(await ask('gpt-4o-mini')).not.toContain('key is missing');
    expect(requests).toHaveLength(2);
  });

  /** `@ai-sdk/openai` for ai 4: its ready-made provider only knows api.openai.com. */
  function asInAI4() {
    jest.resetModules();
    const provider = (address: string) => Object.assign(
      (id: string) => ({ id, address }),
      { embedding: (id: string) => ({ id, address }), image: (id: string) => ({ id, address }) },
    );
    jest.doMock('@ai-sdk/openai', () => ({
      openai: provider('https://api.openai.com/v1'),
      createOpenAI: (settings: any = {}) => provider(settings.baseURL ?? 'https://api.openai.com/v1'),
    }));
    const calls: any[] = [];
    const answer = (result: object) => async (options: any) => { calls.push(options.model); return result; };
    jest.doMock('ai', () => ({
      generateText: answer({ text: 'ok' }), generateObject: answer({ object: {} }), embed: answer({ embedding: [1] }),
      experimental_generateImage: answer({ images: [{ base64: 'eA==' }] }),
    }));
    return calls;
  }

  it('is passed on where the OpenAI package does not read it (ai 4)', async () => {
    const calls = asInAI4();
    const load = <T>(name: string) => jest.requireActual(`../../../src/ai/${name}`) as T;
    await load<{ generateText: typeof generateText }>('generate-text').generateText({ model: 'gpt-4o-mini', prompt: 'x' });
    await load<{ generateObject: typeof generateObject }>('generate-object').generateObject({ model: 'gpt-4o-mini', prompt: 'x', schema: {} as any });
    await load<{ embed: typeof embed }>('embed').embed({ model: 'text-embedding-3-small', value: 'x' });
    const { images } = await load<{ generateImage: typeof generateImage }>('generate-image').generateImage({ model: 'dall-e-3', prompt: 'x' });
    expect(images).toHaveLength(1);
    const models = load<{ getModel: typeof getModel; createModel: typeof createModel }>('models');
    calls.push(await models.getModel('gpt-4o-mini'), await models.createModel('gpt-4o-mini', { apiKey: 'k' }));
    expect(calls.map(model => model.address)).toEqual(Array(6).fill(`${url}/`));
    expect(await models.createModel('gpt-4o-mini', { baseURL: 'http://other/v1' })).toMatchObject({ address: 'http://other/v1' });
  });

  it('is not needed: without it requests go to OpenAI', async () => {
    delete process.env.OPENAI_BASE_URL;
    asInAI4();
    const { getModel: load } = await import('../../../src/ai/models');
    expect(await load('gpt-4o-mini')).toMatchObject({ address: 'https://api.openai.com/v1' });
  });
});
