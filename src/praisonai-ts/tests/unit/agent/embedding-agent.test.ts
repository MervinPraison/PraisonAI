/** EmbeddingAgent over real HTTP: every option reaches the server. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { EmbeddingAgent } from '../../../src/agent/embedding';
import { Agent } from '../../../src/agent/simple';
import { embed, embedMany, registerAuthProvider, setEmbeddingConfig } from '../../../src';

const VECTORS: Record<string, number[]> = { cat: [1, 0], kitten: [0.9, 0.1], car: [0, 1], nothing: [0, 0] };
let server: ModelServer;
const saved = { ...process.env };
beforeEach(async () => {
  for (const name of ['PRAISONAI_EMBEDDING_MODEL', 'OPENAI_EMBEDDING_MODEL', 'PRAISONAI_BACKEND', 'OPENAI_BASE_URL']) delete process.env[name];
  server = await startModelServer(({ body }) => ({
    body: { data: [body.input].flat().map((text: string, index: number) => ({ index, embedding: VECTORS[text] })), usage: { total_tokens: 3 } },
  }));
});
afterEach(async () => { process.env = { ...saved }; await server.close(); });
const agentWith = (more = {}) => new EmbeddingAgent({ verbose: false, apiKey: 'k', baseUrl: server.url, ...more });

it('sends key, address, model and size', async () => {
  const agent = agentWith({ embedding: { model: 'text-embedding-3-large', dimensions: 2 } });
  expect(await agent.embed('cat')).toMatchObject({ embedding: [1, 0], model: 'text-embedding-3-large', usage: { totalTokens: 3 } });
  expect(server.requests[0].headers.authorization).toBe('Bearer k');
  expect(server.requests[0].body).toMatchObject({ model: 'text-embedding-3-large', dimensions: 2 });
  expect((await agent.embed('cat', { model: 'other' })).model).toBe('other');
  expect(server.requests[1].body.model).toBe('other');
  expect(JSON.stringify(agent)).not.toContain('"k"');
});

it('splits into batches and adds the tokens up', async () => {
  const result = await agentWith({ embedding: { batchSize: 2 } }).embedMany(['cat', 'kitten', 'car']);
  expect(server.requests.map(({ body }) => body.input)).toEqual([['cat', 'kitten'], ['car']]);
  expect(result).toMatchObject({ embeddings: [[1, 0], [0.9, 0.1], [0, 1]], usage: { totalTokens: 6 } });
  expect(() => agentWith({ embedding: { batchSize: 0 } })).toThrow('batchSize');
});

it('gives up after the timeout', async () => {
  server.setScript([{ hang: true }]);
  await expect(agentWith({ embedding: { timeout: 0.05 } }).embed('cat')).rejects.toThrow();
});

it('compares and ranks texts', async () => {
  const agent = agentWith();
  expect(await agent.similarity('cat', 'cat')).toBeCloseTo(1);
  expect(await agent.similarity('cat', 'nothing')).toBe(0);
  expect(await agent.findMostSimilar('cat', ['car', 'kitten'])).toMatchObject({ text: 'kitten', index: 1 });
  expect((await agent.findMostSimilar('cat', ['car', 'nothing', 'kitten'], 2)).map(({ text }) => text)).toEqual(['kitten', 'car']);
  expect(await agent.findMostSimilar('cat', [], 2)).toEqual([]);
});

it.each([0, -1])('returns empty without calling the embedding endpoint when topK is %s', async (topK) => {
  const agent = agentWith();
  expect(await agent.findMostSimilar('cat', ['car', 'kitten'], topK)).toEqual([]);
  expect(server.requests).toHaveLength(0);
});

it('reads the model from the environment', async () => {
  process.env.PRAISONAI_EMBEDDING_MODEL = 'from-env';
  await agentWith().aembed('cat');
  expect(server.requests[0].body.model).toBe('from-env');
});

describe('setEmbeddingConfig()', () => {
  afterEach(() => setEmbeddingConfig({ model: undefined, apiKey: undefined, baseUrl: undefined, dimensions: undefined, provider: undefined }));
  const asked = () => server.requests.map(({ body, headers }) => [body.model, body.dimensions, headers.authorization]);

  it('is used by everything that makes vectors, so that they match', async () => {
    setEmbeddingConfig({ model: 'shared', dimensions: 2, apiKey: 'shared-key', baseUrl: server.url });
    await embed('cat');
    await embedMany(['cat']);
    await new EmbeddingAgent({ verbose: false }).embed('cat');
    await new EmbeddingAgent({ verbose: false }).embedMany(['cat']);
    const agent = new Agent({ instructions: 'x', verbose: false });
    await agent.embed('cat');
    await agent.embed(['cat']);
    expect(asked()).toEqual(Array(6).fill(['shared', 2, 'Bearer shared-key']));
  });

  it('gives an agent the default model of the provider', async () => {
    const asked = jest.spyOn(globalThis, 'fetch').mockImplementation(async () => new Response(JSON.stringify({ data: [{ index: 0, embedding: [1] }] }), { headers: { 'content-type': 'application/json' } }));
    setEmbeddingConfig({ provider: 'mistral' });
    try {
      expect((await new EmbeddingAgent({ verbose: false, apiKey: 'k' }).embed('cat')).model).toBe('mistral/mistral-embed');
      expect(String(asked.mock.calls[0][0])).toBe('https://api.mistral.ai/v1/embeddings');
    } finally {
      asked.mockRestore();
    }
  });

  it('does not reach an agent that names its own model, and gives no key to an address of its own', async () => {
    setEmbeddingConfig({ model: 'shared', apiKey: 'shared-key', baseUrl: 'http://127.0.0.1:9' });
    await agentWith({ model: 'mine' }).embed('cat');
    process.env.OPENAI_API_KEY = 'env-key';
    await new EmbeddingAgent({ verbose: false, baseUrl: server.url }).embed('cat');
    expect(asked()).toEqual([['mine', undefined, 'Bearer k'], ['shared', undefined, 'Bearer env-key']]);
  });
});

describe('agent.embed()', () => {
  const quiet = { instructions: 'x', verbose: false };
  const sent = () => server.requests.map(({ body, headers }) => [body.model, headers.authorization]);
  let elsewhere: jest.Mock;
  beforeEach(() => {
    Object.assign(process.env, { OPENAI_API_KEY: 'env-key', MISTRAL_API_KEY: 'env-mistral' });
    // Requests that leave this computer end here.
    const real = globalThis.fetch;
    elsewhere = jest.fn(async (_url: string, _key: string | null) => new Response(JSON.stringify({ data: [{ index: 0, embedding: [1] }] }), { headers: { 'content-type': 'application/json' } }));
    jest.spyOn(globalThis, 'fetch').mockImplementation((url: any, init: any) => (
      String(url).startsWith(server.url) ? real(url, init) : elsewhere(new URL(String(url)).host, new Headers(init.headers).get('authorization'))
    ));
  });
  afterEach(() => {
    jest.restoreAllMocks();
    setEmbeddingConfig({ model: undefined, apiKey: undefined, baseUrl: undefined });
  });

  it('uses the key, the address and the fetch of the agent', async () => {
    const own = jest.fn((url: any, init: any) => fetch(url, init));
    const agent = new Agent({ ...quiet, apiKey: 'mine', baseURL: server.url, fetch: own as any });
    expect(await agent.embed('cat')).toEqual([1, 0]);
    expect(await agent.embed(['cat', 'car'], { model: 'BAAI/bge-m3' })).toHaveLength(2);
    registerAuthProvider('embed-seat', () => ({ apiKey: 'seat', baseURL: server.url }));
    await new Agent({ ...quiet, llm: 'gpt-4o-mini', auth: 'embed-seat' }).embed('cat');
    expect(sent()).toEqual([['text-embedding-3-small', 'Bearer mine'], ['bge-m3', 'Bearer mine'], ['text-embedding-3-small', 'Bearer seat']]);
    expect(own).toHaveBeenCalledTimes(2);
    expect(elsewhere).not.toHaveBeenCalled();
  });

  it('gives them to no other provider', async () => {
    const own = jest.fn();
    await new Agent({ ...quiet, apiKey: 'mine', baseURL: server.url, fetch: own }).embed('cat', { model: 'mistral/mistral-embed' });
    await new Agent({ ...quiet, llm: 'mistral/mistral-small', apiKey: 'mine' }).embed('cat', { model: 'mistral-embed' });
    await new Agent({ ...quiet, llm: 'mistral/mistral-small', apiKey: 'mine' }).embed('cat');
    await new Agent({ ...quiet, llm: 'anthropic/claude-sonnet-5-5', apiKey: 'mine', baseURL: server.url }).embed('cat');
    expect(elsewhere.mock.calls).toEqual([
      ['api.mistral.ai', 'Bearer env-mistral'], ['api.mistral.ai', 'Bearer mine'], ['api.openai.com', 'Bearer env-key'], ['api.openai.com', 'Bearer env-key'],
    ]);
    expect(own).not.toHaveBeenCalled();
    expect(server.requests).toHaveLength(0);
  });

  it('takes the model of setEmbeddingConfig(), and a key or an address there comes first', async () => {
    setEmbeddingConfig({ model: 'shared' });
    await new Agent({ ...quiet, apiKey: 'mine', baseURL: server.url }).embed('cat');
    setEmbeddingConfig({ apiKey: 'shared-key', baseUrl: server.url });
    await new Agent({ ...quiet, apiKey: 'mine', baseURL: 'http://127.0.0.1:9/v1' }).embed('cat');
    expect(sent()).toEqual([['shared', 'Bearer mine'], ['shared', 'Bearer shared-key']]);
  });
});

it('asks the provider in the settings, unless the call names another', async () => {
  server.setScript(() => ({ body: { data: [{ index: 0, embedding: [1, 0] }], usage: { total_tokens: 1 } } }));
  const agent = agentWith({ embedding: { provider: 'voyage', model: 'some-model' } });
  expect(await agent.embed('cat')).toMatchObject({ embedding: [1, 0], model: 'some-model' });
  await agent.embed('cat', { model: 'openai/text-embedding-3-small', dimensions: 2 });
  expect(server.requests.map(({ body }) => body.model)).toEqual(['some-model', 'text-embedding-3-small']);
  // Their keys and packages are not here: the error says who was asked.
  await expect(new EmbeddingAgent({ verbose: false, embedding: { provider: 'voyage' } }).embed('cat')).rejects.toThrow('VOYAGE_API_KEY');
  await expect(agentWith({ embedding: { provider: 'cohere', model: 'embed-v4.0' } }).embed('cat')).rejects.toThrow('@ai-sdk/cohere');
  await expect(agent.embed('cat', { provider: 'cohere', model: 'embed-v4.0' })).rejects.toThrow('@ai-sdk/cohere');
});
