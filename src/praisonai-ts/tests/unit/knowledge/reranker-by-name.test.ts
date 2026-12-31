/** `reranker` settings of Knowledge and `rerankModel` of an agent pick the service that ranks. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';
import { Knowledge } from '../../../src/knowledge/knowledge';
import { createReranker } from '../../../src/knowledge/reranker';
import { RAG } from '../../../src/rag/pipeline';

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

it.each([
  ['claude-haiku-5-5', 'anthropic'], ['anthropic/claude-haiku-5-5', 'anthropic'], ['llama3', 'openai'],
])('a chat model at an address of yours: %s', async (model, protocol) => {
  server = await startModelServer([{ text: '9' }]);
  await createReranker({ provider: 'llm', config: { model, api_key: 'k', base_url: server.url } }).rerank('q', [{ id: 'a', content: 'x' }]);
  expect(server.requests.map((request) => [request.protocol, request.body.model])).toEqual([[protocol, model.split('/').at(-1)]]);
});

it.each(['gpt-6-luna', 'openai/gpt-6-luna'])('a chat model by its name: %s', async (rerankModel) => {
  server = await startModelServer((request) => ({ text: /two/.test(JSON.stringify(request.messages)) ? '9' : '1' }));
  Object.assign(process.env, { OPENAI_BASE_URL: server.url, OPENAI_API_KEY: 'test' });
  const agent = new Agent({ instructions: 'Help', verbose: false, knowledge: { sources: ['refund one', 'refund two'], rerankModel } });
  expect((await agent.retrieve('refund')).citations.map((c) => c.text)).toEqual(['refund two', 'refund one']);
  expect(server.requests.map(({ body }) => body.model)).toEqual(['gpt-6-luna', 'gpt-6-luna']);
});

it('ranks once when a question asks for it, with the reranker of the knowledge', async () => {
  server = await startModelServer((request) => ({ text: /refund 7\b/.test(JSON.stringify(request.messages)) ? '9' : '1' }));
  Object.assign(process.env, { OPENAI_BASE_URL: server.url, OPENAI_API_KEY: 'test' });
  const sources = Array.from({ length: 30 }, (_, i) => `refund ${i}`);
  const embeddingProvider = { embed: async () => [1], embedBatch: async (texts: string[]) => texts.map(() => [1]) };
  const agent = new Agent({ instructions: 'Help', verbose: false, knowledge: { sources, embeddingProvider, rerankModel: 'gpt-6-luna' } });
  const { citations } = await agent.retrieve('refund 3', { rerank: true });
  expect(citations.map((c) => c.text)).toEqual(['refund 7', expect.any(String), expect.any(String)]);
  expect(server.requests).toHaveLength(20);

  // A reranker of the RAG itself wins, and the other one is not asked.
  const knowledge = new Knowledge({ embeddingProvider, reranker: { default_rerank: true, config: { model: 'gpt-6-luna' } } });
  await knowledge.add(sources);
  const reranker = { name: 'last first', rerank: jest.fn(async (_query: string, docs: any[]) => docs.map((doc, i) => ({ ...doc, score: i })).reverse()) } as any;
  expect((await new RAG({ knowledge, reranker, config: { rerank: true, topK: 2 } }).getCitations('refund')).map((c) => c.text)).toEqual(['refund 7', 'refund 6']);
  expect(reranker.rerank).toHaveBeenCalledTimes(1);
  expect(server.requests).toHaveLength(20);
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

it('says that the texts were ranked, also when the knowledge does it by its own setting', async () => {
  const kb = new Knowledge({ reranker: { default_rerank: true } });
  await kb.store('refunds one');
  const reranked = async (knowledge: unknown, options?: object) => (await new RAG({ knowledge }).retrieve('refunds', options)).metadata.reranked;
  expect([await reranked(kb), await reranked(kb, { rerank: false }), await reranked(new Knowledge())]).toEqual([true, false, false]);
});

it("takes Python's reranker block in the knowledge of an agent", async () => {
  server = await startModelServer((request) => ({ text: /two/.test(JSON.stringify(request.messages)) ? '9' : '1' }));
  Object.assign(process.env, { OPENAI_BASE_URL: server.url, OPENAI_API_KEY: 'test' });
  const reranker: any = { default_rerank: true, config: { model: 'gpt-6-luna' } };
  const agent = new Agent({ instructions: 'Help', verbose: false, knowledge: { sources: ['refund one', 'refund two'], reranker } });
  expect((await agent.retrieve('refund')).citations.map((c) => c.text)).toEqual(['refund two', 'refund one']);
});

it('a cancelled turn or question cancels the requests of the reranker', async () => {
  let gone = 0;
  let waiting: () => void = () => undefined;
  server = await startModelServer(() => { waiting(); return { hang: true }; });
  Object.assign(process.env, { OPENAI_BASE_URL: server.url, OPENAI_API_KEY: 'test' });
  const own = globalThis.fetch;
  const fetch = (url: any, init: any) => { init.signal?.addEventListener('abort', () => { gone++; }); return own(url, init); };
  const knowledge = { sources: ['refund one', 'refund two'], rerankModel: 'gpt-6-luna' };
  const agent = new Agent({ instructions: 'Help', verbose: false, fetch, knowledge } as any);
  for (const ask of [
    (signal: AbortSignal) => agent.chat('refund', undefined, undefined, { signal }),
    (signal: AbortSignal) => agent.query('refund', { signal }),
  ]) {
    const [stop, before] = [new AbortController(), gone];
    const asked = new Promise<void>((resolve) => { waiting = resolve; });
    const answer = ask(stop.signal);
    answer.catch(() => undefined);
    await asked;
    stop.abort();
    await expect(answer).rejects.toMatchObject({ name: 'AbortError' });
    expect(gone).toBe(before + 1);
  }
  expect(server.requests).toHaveLength(2);
});
