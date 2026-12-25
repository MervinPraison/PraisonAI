/** EmbeddingAgent over real HTTP: every option reaches the server. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { EmbeddingAgent } from '../../../src/agent/embedding';
import { Agent } from '../../../src/agent/simple';
import { embed, embedMany, setEmbeddingConfig } from '../../../src';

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
