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
  const agent = new Agent({ instructions: 'Help', verbose: false, knowledge: { rerank: true, rerankModel: 'cohere/rerank-v3.5' } });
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

it('an unknown name is refused', () => {
  expect(() => createReranker({ provider: 'nobody' })).toThrow(/"nobody".*cohere.*llm.*simple/);
});
