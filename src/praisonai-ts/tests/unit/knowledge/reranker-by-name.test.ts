/** `reranker` settings of Knowledge and `rerankModel` of an agent pick the service that ranks. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';
import { Knowledge } from '../../../src/knowledge/knowledge';
import { createReranker } from '../../../src/knowledge/reranker';

let server: ModelServer | undefined;
const env = { ...process.env };
afterEach(async () => { await server?.close(); process.env = { ...env }; jest.restoreAllMocks(); });

/** Cohere's /rerank: the last document is the best. */
function cohere() {
  const asked: any[] = [];
  jest.spyOn(globalThis, 'fetch').mockImplementation(async (url: any, init: any) => {
    const body = JSON.parse(init.body);
    asked.push({ url: String(url), key: init.headers.Authorization, ...body });
    const results = body.documents.map((_: string, index: number) => ({ index, relevance_score: (index + 1) / 10 })).reverse();
    return new Response(JSON.stringify({ results: results.slice(0, body.top_n) }));
  });
  return asked;
}

it('Cohere, from the name of the model', async () => {
  const asked = cohere();
  const kb = new Knowledge({ reranker: { default_rerank: true, config: { model: 'cohere/rerank-v3.5', api_key: 'k' } } });
  for (const text of ['refunds one', 'refunds two', 'refunds three']) await kb.store(text);
  const { results } = await kb.search('refunds', { limit: 1 });
  expect(asked).toMatchObject([{ url: expect.stringContaining('cohere'), key: 'Bearer k', model: 'rerank-v3.5', query: 'refunds' }]);
  expect(results.map((r) => r.text)).toEqual([asked[0].documents.at(-1)]);
});

it('for an agent', async () => {
  const asked = cohere();
  process.env.COHERE_API_KEY = 'k';
  const agent = new Agent({ instructions: 'Help', verbose: false, knowledge: { rerankModel: 'cohere/rerank-v3.5' } });
  const kb: Knowledge = await (agent.getKnowledge() as any).open();
  for (const text of ['refunds one', 'refunds two']) await kb.store(text);
  expect((await agent.retrieve('refunds')).citations.map((c) => c.text)).toEqual([...asked[0].documents].reverse());
});

it('a model of yours', async () => {
  server = await startModelServer((request) => ({ text: /parking/.test(JSON.stringify(request.messages)) ? '9' : '1' }));
  Object.assign(process.env, { OPENAI_BASE_URL: server.url, OPENAI_API_KEY: 'test' });
  const ranked = await createReranker({ provider: 'llm', config: { model: 'gpt-4o-mini' } })
    .rerank('where to park', [{ id: 'a', content: 'refunds' }, { id: 'b', content: 'parking' }]);
  expect(server.requests.length).toBeGreaterThan(0);
  expect(server.requests[0].body.model).toBe('gpt-4o-mini');
  expect(ranked.map((r) => [r.id, r.score])).toEqual([['b', 0.9], ['a', 0.1]]);
});

it.each(['gpt-6-luna', 'openai/gpt-6-luna'])('a chat model by its name: %s', async (rerankModel) => {
  server = await startModelServer((request) => ({ text: /two/.test(JSON.stringify(request.messages)) ? '9' : '1' }));
  Object.assign(process.env, { OPENAI_BASE_URL: server.url, OPENAI_API_KEY: 'test' });
  const agent = new Agent({ instructions: 'Help', verbose: false, knowledge: { sources: ['refund one', 'refund two'], rerankModel } });
  expect((await agent.retrieve('refund')).citations.map((c) => c.text)).toEqual(['refund two', 'refund one']);
  expect(server.requests.map(({ body }) => body.model)).toEqual(['gpt-6-luna', 'gpt-6-luna']);
});

it('asks the model about the best texts only', async () => {
  server = await startModelServer(() => ({ text: '5' }));
  Object.assign(process.env, { OPENAI_BASE_URL: server.url, OPENAI_API_KEY: 'test' });
  const kb = new Knowledge({ reranker: { default_rerank: true, config: { model: 'gpt-6-luna' } } });
  await kb.add(Array.from({ length: 30 }, (_, i) => `refund ${i}`));
  expect((await kb.search('refund', { limit: 2 })).totalCount).toBe(30);
  expect(server.requests).toHaveLength(8);
});

it('says once that the model did not answer, and keeps the order of the search', async () => {
  server = await startModelServer(() => ({ status: 400, error: { message: 'no such model' } }));
  Object.assign(process.env, { OPENAI_BASE_URL: server.url, OPENAI_API_KEY: 'test' });
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
  const config = { model: 'gpt-6-luna' };
  const kb = new Knowledge({ reranker: { default_rerank: true, config } });
  await kb.add(['refund one', 'refund for two']);
  const plain = (await kb.search('refund one', { rerank: false })).results;
  expect((await kb.search('refund one')).results).toEqual(plain);
  await kb.search('refund one');
  expect(warn.mock.calls.flat()).toEqual([expect.stringMatching(/reranking failed.*no such model/)]);
  await expect(createReranker({ config }).rerank('x', [{ id: 'a', content: 'a' }])).rejects.toThrow('no such model');
});

it('an unknown name is refused', () => {
  expect(() => createReranker({ config: { model: 'cross-encoder/ms-marco' } })).toThrow('Unknown reranker "cross-encoder/ms-marco"');
  expect(() => createReranker({ provider: 'nobody' })).toThrow(/"nobody".*cohere.*llm.*simple/);
});
