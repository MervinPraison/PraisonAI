/** EmbeddingAgent over real HTTP: every option reaches the server. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { EmbeddingAgent } from '../../../src/agent/embedding';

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
