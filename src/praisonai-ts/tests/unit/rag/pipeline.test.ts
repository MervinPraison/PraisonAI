/** RAG: a question goes to the knowledge, the texts to a model on a real socket, and the sources come back. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { Agent } from '../../../src/agent/simple';
import { AutoRagAgent } from '../../../src/protocols';
import { RAG, RetrievalPolicy, type RetrievedText } from '../../../src/rag';
import { KnowledgeBase } from '../../../src/knowledge/rag';
import { createRAGPipeline, createSimpleRAGPipeline } from '../../../src/knowledge/rag-pipeline';
import { Knowledge } from '../../../src/knowledge/knowledge';
import { createMemoryVectorStore } from '../../../src/integrations/vector';
import { createCrossEncoderReranker } from '../../../src/knowledge/reranker';
import { startQdrant } from '../../helpers/vector-servers';
import { removeFolder } from '../../helpers/remove-folder';

let server: ModelServer;
const env = { ...process.env };
async function model(...answers: string[]) {
  server = await startModelServer(answers.map((text) => ({ text })));
  process.env.OPENAI_BASE_URL = server.url;
  process.env.OPENAI_API_KEY = 'test';
}
afterEach(async () => { process.env = { ...env }; await server?.close(); });

/** The texts sent to the model in request `i`. */
const sent = (i = 0) => server.requests[i].messages as Array<{ role: string; content: string }>;

async function shop(): Promise<KnowledgeBase> {
  const kb = new KnowledgeBase();
  await kb.addBatch([
    { id: 'a', content: 'Refunds take 5 days.', metadata: { source: 'docs/refunds.md', filename: 'refunds.md', lang: 'en' } },
    { id: 'b', content: 'Refunds need a receipt.', metadata: { source: 'docs/receipts.md', lang: 'en' } },
    { id: 'c', content: 'Parking is behind the house.', metadata: { lang: 'de' } },
  ]);
  return kb;
}

describe('RAG', () => {
  it('answers with the model, and the numbers in the prompt are those of the citations', async () => {
    await model('They take 5 days [1].');
    const result = await new RAG({ knowledge: await shop(), llm: 'openai/gpt-4o-mini' }).query('How long do refunds take?');
    expect(result.answer).toBe('They take 5 days [1].');
    expect(result.citations).toMatchObject([
      { id: '1', source: 'refunds.md', text: 'Refunds take 5 days.', docId: 'a' },
      { id: '2', source: 'docs/receipts.md', text: 'Refunds need a receipt.' },
    ]);
    expect(result.metadata).toMatchObject({ num_citations: 2, retrieval_strategy: 'basic', reranked: false });
    const [system, user] = sent();
    expect(system.content).toMatch(/like \[1\]/);
    expect(user.content).toContain('[1] refunds.md\nRefunds take 5 days.\n\n---\n\n[2] docs/receipts.md\nRefunds need a receipt.');
    expect(user.content).toContain('Question: How long do refunds take?');
  });

  it('streams the answer and returns the same result at the end', async () => {
    await model('They take 5 days [1].');
    const stream = new RAG({ knowledge: await shop() }).stream('refunds');
    const pieces: string[] = [];
    let step = await stream.next();
    for (; !step.done; step = await stream.next()) pieces.push(step.value);
    expect(pieces.length).toBeGreaterThan(1);
    expect(step.value).toMatchObject({ answer: 'They take 5 days [1].', citations: [{ id: '1' }, { id: '2' }] });
    expect(pieces.join('')).toBe(step.value.answer);
  });

  it('asks no model when nothing was found', async () => {
    const llm = jest.fn();
    expect(await new RAG({ knowledge: await shop(), llm }).query('zebra')).toMatchObject({ answer: 'No relevant information found.', citations: [] });
    expect(llm).not.toHaveBeenCalled();
  });

  it('names retrieve() when no model has a key, and retrieve() works without one', async () => {
    for (const name of ['OPENAI_API_KEY', 'OPENAI_BASE_URL', 'ANTHROPIC_API_KEY', 'GEMINI_API_KEY', 'GOOGLE_API_KEY']) delete process.env[name];
    for (const options of [{}, { llm: 'gpt-4o-mini' }, { config: { model: 'anthropic/claude-sonnet-5-6' } }]) {
      const rag = new RAG({ knowledge: await shop(), ...options });
      await expect(rag.query('refunds')).rejects.toThrow(/retrieve\(\)/);
      await expect(rag.query('refunds')).rejects.toThrow(/API_KEY/);
      await expect(rag.stream('refunds').next()).rejects.toThrow(/retrieve\(\)/);
      expect((await rag.retrieve('refunds')).citations.map((c) => c.text)).toEqual(['Refunds need a receipt.', 'Refunds take 5 days.']);
    }
    const late = new RAG({ knowledge: await shop() });
    await expect(late.query('refunds')).rejects.toThrow(/llm/);
    await model('Five days.');
    expect((await late.query('refunds')).answer).toBe('Five days.');
  });

  it('asks the provider that an Agent would ask', async () => {
    const names = ['OPENAI_API_KEY', 'OPENAI_BASE_URL', 'ANTHROPIC_API_KEY', 'GEMINI_API_KEY', 'GOOGLE_API_KEY', 'GROQ_API_KEY', 'COHERE_API_KEY', 'OLLAMA_HOST'];
    const only = (key: string, value: string) => { for (const name of names) delete process.env[name]; process.env[key] = value; };
    for (const [key, llm] of [['GROQ_API_KEY', undefined], ['COHERE_API_KEY', undefined], ['GROQ_API_KEY', 'groq/openai/gpt-oss-120b']] as const) {
      only(key, 'test');
      const provider = await new RAG({ knowledge: await shop(), llm })['model']();
      const backend = await new Agent({ instructions: 'x', verbose: false, llm })['getBackend']();
      expect([provider.providerId, provider.modelId]).toEqual([backend.providerId, backend.modelId]);
      expect(provider.constructor).toBe(backend.constructor);
    }
    await model('Five days.');
    only('OLLAMA_HOST', new URL(server.url).origin);
    expect((await new RAG({ knowledge: await shop() }).query('refunds')).answer).toBe('Five days.');
    expect(server.requests[0].body.model).toBe('llama3.2');
  });

  it('throws the error of the model', async () => {
    const rag = new RAG({ knowledge: await shop(), llm: async () => { throw new Error('no credit'); } });
    await expect(rag.query('refunds')).rejects.toThrow('no credit');
  });

  it('takes an own template, system prompt and answer function, and leaves dollar signs alone', async () => {
    const kb = new KnowledgeBase();
    await kb.add({ id: 'p', content: "Costs $& or $' dollars" });
    const llm = jest.fn(async (_prompt: string, _options: object) => 'ok');
    await new RAG({ knowledge: kb, llm, config: { template: 'Q={question} C={context}', systemPrompt: 'Be short.' } }).query('costs {context}');
    expect(llm.mock.calls[0]).toMatchObject(["Q=costs {context} C=[1] Source 1\nCosts $& or $' dollars", { systemPrompt: 'Be short.' }]);
  });

  it('asks an agent', async () => {
    await model('From the agent.');
    const agent = new Agent({ instructions: 'You are kind.', llm: 'gpt-4o-mini', stream: false, verbose: false });
    expect((await new RAG({ knowledge: await shop(), llm: agent }).query('refunds')).answer).toBe('From the agent.');
    expect(sent()[0].content).toContain('You are kind.');
  });

  it('applies topK, filters and the least score to one call', async () => {
    const rag = new RAG({ knowledge: await shop() });
    expect(await rag.getCitations('refunds parking', { topK: 1 })).toHaveLength(1);
    expect((await rag.getCitations('refunds parking', { filters: { lang: 'de' } })).map((c) => c.docId)).toEqual(['c']);
    expect(await rag.getCitations('refunds parking')).toHaveLength(3);
    expect(await new RAG({ knowledge: await shop(), config: { minScore: 1e9 } }).getCitations('refunds')).toEqual([]);
  });

  it('keeps to the token budget, and names each text once', async () => {
    const hits = ['a', 'a', 'b', 'c'].map((id) => ({ id, text: `${id} word `.repeat(150), score: 1, metadata: { source: id } }));
    const pack = await new RAG({ knowledge: { search: async () => ({ results: hits }) }, config: { maxContextTokens: 700 } }).retrieve('x');
    expect(pack.citations.map((c) => c.source)).toEqual(['a', 'b', 'c']); // the last one is cut
    expect(pack.context.length / 4).toBeLessThan(700);
    expect(pack.context).toMatch(/ [cword]+\.\.\.$/);
    expect(pack.citations[0].text).toHaveLength(500);
  });

  it('reranks a wider choice', async () => {
    const texts = ['refunds', 'refunds and parking', 'refunds and receipts', 'refunds take five days here'];
    const search = jest.fn(async (_q: string, limit: number) => texts.slice(0, limit).map((text, i) => ({ id: String(i), text, score: 1 - i / 10 })));
    const rag = new RAG({ knowledge: { search }, config: { rerank: true, topK: 1 }, reranker: createCrossEncoderReranker() });
    expect((await rag.getCitations('refunds five days'))[0].text).toBe('refunds take five days here');
    expect(search).toHaveBeenCalledWith('refunds five days', 4);
    expect((await rag.getCitations('refunds five days', { rerank: false }))[0].text).toBe('refunds');
  });

  it('compares minScore with the score of the search, not with that of the reranker', async () => {
    const knowledge = new Knowledge({ rerankerInstance: { name: 'low', rerank: async (_q: string, docs: any[]) => docs.map(({ id, content }) => ({ id, content, score: 0.01 })) } as any });
    await knowledge.store('Refunds take 5 days');
    await knowledge.store('Parking is free');
    const lowest = (await knowledge.search('refunds', { rerank: false })).results[0].score;
    const texts = async (minScore: number) => (await new RAG({ knowledge, config: { rerank: true, minScore } }).getCitations('refunds')).map((c) => c.text);
    expect(await texts(lowest)).toEqual(['Refunds take 5 days']);
    expect(await texts(lowest + 1)).toEqual([]);
  });

  it('keeps the order of the search when the reranker fails', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    const reranker = { name: 'broken', rerank: async () => { throw new Error('down'); } };
    expect(await new RAG({ knowledge: await shop(), config: { rerank: true }, reranker }).getCitations('refunds')).toHaveLength(2);
    warn.mockRestore();
  });

  it('takes an own context builder and citation formatter', async () => {
    const contextBuilder = { build: (results: RetrievedText[]) => results.map((r) => r.text.toUpperCase()).join('|') };
    const citationFormatter = { format: (results: RetrievedText[]) => results.map((r) => ({ id: r.id, source: 'x', text: '', score: 0, metadata: {} })) };
    const pack = await new RAG({ knowledge: await shop(), contextBuilder, citationFormatter }).retrieve('refunds 5 days');
    expect(pack).toMatchObject({ context: 'REFUNDS TAKE 5 DAYS.|REFUNDS NEED A RECEIPT.', citations: [{ id: 'a' }, { id: 'b' }] });
  });

  it('keeps users apart with Knowledge', async () => {
    const knowledge = new Knowledge();
    await knowledge.store('Refunds take 5 days', { userId: 'u1' });
    await knowledge.store('Refunds take 9 days', { userId: 'u2' });
    expect((await new RAG({ knowledge }).getCitations('refunds', { userId: 'u2' })).map((c) => c.text)).toEqual(['Refunds take 9 days']);
  });
});

describe('an agent with knowledge', () => {
  const agentWith = (knowledge: any) => new Agent({ instructions: 'You are kind.', llm: 'gpt-4o-mini', stream: false, verbose: false, knowledge });
  let folder: string;
  beforeEach(() => {
    folder = fs.mkdtempSync(path.join(os.tmpdir(), 'rag-'));
    fs.mkdirSync(path.join(folder, 'docs'));
    fs.writeFileSync(path.join(folder, 'docs', 'faq.txt'), 'Refunds take 5 days.');
  });
  afterEach(() => removeFolder(folder));
  const embeddingProvider = {
    embed: async (text: string) => [/refund/i.test(text) ? 1 : 0.1, /parking/i.test(text) ? 1 : 0.1],
    embedBatch: async (texts: string[]) => Promise.all(texts.map((text) => embeddingProvider.embed(text))),
  };

  it('answers from its files with query(), and names them', async () => {
    await model('They take 5 days [1].');
    const result = await agentWith([path.join(folder, 'docs')]).query('How long do refunds take?');
    expect(result).toMatchObject({ answer: 'They take 5 days [1].', citations: [{ id: '1', source: path.join(folder, 'docs', 'faq.txt') }] });
    expect(sent()[1].content).toContain('Refunds take 5 days.');
  });

  it('finds first and chats later, with the sources under the answer', async () => {
    await model('5 days.', '5 days.');
    const agent = agentWith({ sources: [path.join(folder, 'docs')], autoRetrieve: false });
    const context = await agent.retrieve('refunds');
    expect(server.requests).toHaveLength(0);
    expect(await agent.chatWithContext('How long?', context)).toBe(`5 days.\n\nSources:\n  [1] ${path.join(folder, 'docs', 'faq.txt')}\n`);
    expect(sent().at(-1)!.content).toMatch(/^Based on the following context[^]*Refunds take 5 days\.[^]*Question: How long\?/);
    expect(sent()[0].content).not.toContain('Relevant knowledge');
    expect(await agent.chatWithContext('How long?', context, { citationsMode: 'none' })).toBe('5 days.');
  });

  it('without knowledge says so', async () => {
    await expect(agentWith(undefined).query('x')).rejects.toThrow('No knowledge configured');
  });

  it('saves its files in a vector database once, and replaces a changed one', async () => {
    const qdrant = await startQdrant();
    const knowledge = () => ({ sources: [path.join(folder, 'docs')], embeddingProvider, vectorStore: { provider: 'qdrant', url: qdrant.url, collectionName: 'docs' } });
    const stored = () => qdrant.requests.filter((r) => r.method === 'PUT' && r.path.endsWith('/points')).length;
    try {
      await model('5 days.', '5 days.', '9 days.');
      expect(await agentWith(knowledge()).chat('refunds?')).toBe('5 days.');
      expect(sent()[0].content).toContain('Relevant knowledge:\n[1] Refunds take 5 days.');
      await agentWith(knowledge()).chat('refunds?');
      expect(sent(1)[0].content).toContain('[1] Refunds take 5 days.');
      expect(stored()).toBe(1);

      fs.writeFileSync(path.join(folder, 'docs', 'faq.txt'), 'Refunds take 9 days.');
      await agentWith(knowledge()).chat('refunds?');
      expect(sent(2)[0].content).toContain('[1] Refunds take 9 days.');
      expect(sent(2)[0].content).not.toContain('5 days');
    } finally {
      await qdrant.close();
    }
  });

  it('takes a vector store object, alone or as vectorStore', async () => {
    const vectorStore = createMemoryVectorStore();
    await new Knowledge({ vector_store: { provider: vectorStore }, embeddingProvider }).store('Refunds take 5 days.');
    expect((await agentWith({ vectorStore, embeddingProvider }).retrieve('refunds')).citations).toHaveLength(1);
    expect(agentWith(vectorStore).getKnowledge()).toBeDefined();
  });

  it('saves in a file and searches by words without an embedding model', async () => {
    const vectorStore = { provider: 'sqlite', dbPath: path.join(folder, 'k.db') };
    await agentWith({ sources: [path.join(folder, 'docs')], vectorStore }).retrieve('refunds');
    expect((await agentWith({ vectorStore }).retrieve('refunds')).citations.map((c) => c.text)).toEqual(['Refunds take 5 days.']);
  });

  it("takes Python's names of the settings, and names a setting that nothing reads", async () => {
    const db = path.join(folder, 'k.db');
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    const silent = process.env.PRAISONAI_PARITY_SILENT;
    delete process.env.PRAISONAI_PARITY_SILENT;
    try {
      await agentWith({ sources: ['Refunds take 5 days.', 'Refunds need a receipt.'], vector_store: { provider: 'sqlite', config: { db_path: db } } }).retrieve('refunds');
      expect(warn).not.toHaveBeenCalled();
      const again = agentWith({ vector_store: { provider: 'sqlite', config: { db_path: db } }, retrieval_k: 1, vectorstore: 'qdrant' });
      expect((await again.retrieve('refunds')).citations).toHaveLength(1);
      expect(warn.mock.calls.flat()).toEqual([expect.stringMatching(/knowledge: nothing reads vectorstore\. Valid fields: .*vectorStore/)]);
    } finally {
      if (silent !== undefined) process.env.PRAISONAI_PARITY_SILENT = silent;
      warn.mockRestore();
    }
  });

  it.each([{}, { embeddingProvider }, { vectorStore: createMemoryVectorStore(), embeddingProvider }])('keeps a text once that is in the list twice (%#)', async (settings) => {
    const sources = ['Refunds take 5 days.', 'Parking is free.', 'Refunds take 5 days.'];
    const { citations } = await agentWith({ sources, ...settings }).retrieve('refunds');
    expect(citations.filter((c) => c.text === 'Refunds take 5 days.')).toHaveLength(1);
    const agent = agentWith({ sources, ...settings });
    await agent.retrieve('refunds');
    const store: any = agent.getKnowledge();
    expect('size' in store ? store.size : (await (await store.open()).agetAll()).results.length).toBe(2);
  });

  it('reranks what it found, and returns retrievalK texts', async () => {
    for (const [name, text] of [['b', 'refund'], ['c', 'refund for a car'], ['d', 'refund of parking takes days']]) fs.writeFileSync(path.join(folder, 'docs', name), text);
    const same = { embed: async () => [1], embedBatch: async (texts: string[]) => texts.map(() => [1]) };
    const found = await agentWith({ sources: [path.join(folder, 'docs')], embeddingProvider: same, rerank: true, retrievalK: 1 }).retrieve('refund parking days');
    expect(found.citations.map((c) => c.text)).toEqual(['refund of parking takes days']);
  });

  it('does not rank again when a call says so, also not in the store', async () => {
    const reranker = { name: 'last first', rerank: jest.fn(async (_query: string, docs: any[]) => docs.map((doc, i) => ({ ...doc, score: i })).reverse()) } as any;
    const agent = agentWith({ sources: ['refund one', 'refund two'], embeddingProvider: { embed: async () => [1], embedBatch: async (t: string[]) => t.map(() => [1]) }, reranker });
    const texts = async (options?: object) => (await agent.retrieve('refund', options)).citations.map((c) => c.text);
    expect(await texts()).toEqual(['refund two', 'refund one']);
    expect(await texts({ rerank: false })).toEqual(['refund one', 'refund two']);
    expect(reranker.rerank).toHaveBeenCalledTimes(1);
  });

  it('AutoRagAgent looks something up only for a question, and its options reach the search', async () => {
    await model('5 days.', 'Hi.', '5 days.', '5 days.');
    const reranker = { name: 'r', rerank: jest.fn(async (_query: string, docs: any[]) => docs.map((doc) => ({ ...doc, score: 1 }))) } as any;
    const agent = agentWith({ sources: ['Refunds take 5 days.', 'Refunds need a receipt.'], reranker });
    const auto = new AutoRagAgent({ agent, topK: 1, rerank: false, retrievalPolicy: RetrievalPolicy.AUTO });
    expect(await auto.chat('How long do refunds take?')).toBe('5 days.\n\nSources:\n  [1] text 1\n');
    expect(sent().at(-1)!.content).toContain('Refunds take 5 days.');
    expect(JSON.stringify(sent())).not.toContain('receipt');
    expect(JSON.stringify(sent())).not.toContain('Relevant knowledge');
    expect(reranker.rerank).not.toHaveBeenCalled();

    expect(await auto.chat('Hello!')).toBe('Hi.');
    expect(JSON.stringify(sent(1).slice(-1))).not.toContain('Context');

    const quiet = new AutoRagAgent({ agent, includeCitations: false, maxContextTokens: 20 });
    expect(await quiet.chat('How long do refunds take?')).toBe('5 days.');
    expect(sent(2).at(-1)!.content).toContain('5 days');
    expect(sent(2).at(-1)!.content).not.toContain('receipt');
    expect(reranker.rerank).toHaveBeenCalled(); // as the agent is set up
    expect(await auto.chat('refunds', { forceRetrieval: true, topK: 2 })).toMatch(/\[2\] text/);
    await expect(new AutoRagAgent().chat('x')).rejects.toThrow('new AutoRagAgent({ agent })');
  });

  it('does not show keys', () => {
    const agent = agentWith({ vectorStore: { provider: 'qdrant', apiKey: 'secret-key' }, embedderConfig: { apiKey: 'secret-key' } });
    expect(JSON.stringify(agent.getKnowledge())).not.toContain('secret-key');
  });
});

describe('RAGPipeline', () => {
  it('without embeddings it finds by the words of the question', async () => {
    const rag = createSimpleRAGPipeline();
    await rag.ingestMany([
      { content: 'Refunds take 14 days', metadata: { source: 'p.md', lang: 'en' } },
      { content: 'My dog is called Rex', metadata: { lang: 'en' } },
      { content: 'The office is closed in August. No dog is there.', metadata: { lang: 'de' } },
    ]);
    const texts = async (query: string, options?: object) => (await rag.retrieve(query, options)).map((r) => r.content);
    expect(await texts('dog called Rex', { topK: 1 })).toEqual(['My dog is called Rex']);
    expect(await texts('zebra')).toEqual([]);
    expect(await texts('dog', { filter: { lang: 'de' } })).toEqual(['The office is closed in August. No dog is there.']);
    expect((await rag.retrieve('refunds'))[0]).toMatchObject({ source: 'p.md', score: expect.any(Number) });
    expect(await rag.augment('refunds')).toBe('[1] Refunds take 14 days');
    await rag.clear();
    expect(await texts('dog')).toEqual([]);
  });

  it('keeps to the filter with the store in memory, before it cuts to topK', async () => {
    const rag = createRAGPipeline({ embedder: async (text) => [text.length, 1] });
    for (const lang of ['en', 'en', 'en', 'de']) await rag.ingest('dog', { lang });
    expect((await rag.retrieve('dog', { topK: 1, filter: { lang: 'de' } })).map((r) => r.metadata?.lang)).toEqual(['de']);
    expect(await rag.retrieve('dog')).toHaveLength(4);
  });
});
