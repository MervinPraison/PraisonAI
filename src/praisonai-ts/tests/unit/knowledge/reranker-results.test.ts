/** Every reranker gives its results in the same form: best first, equal scores in the order of the texts. */
import { CohereReranker, CrossEncoderReranker, LLMReranker, type BaseReranker } from '../../../src/knowledge/reranker';

const documents = ['one', 'two', 'three', 'four'].map((content, i) => ({ id: `id-${i}`, content, metadata: { i } }));
const scores: Record<string, number> = { one: 0.5, two: 0.9, three: 0.5, four: 0.1 };

afterEach(() => jest.restoreAllMocks());

const cohere = () => {
  jest.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => {
    const { top_n: count } = JSON.parse(String(init!.body));
    const results = documents.map(({ content }, index) => ({ index, relevance_score: scores[content] }))
      .sort((a, b) => b.relevance_score - a.relevance_score).slice(0, count);
    return new Response(JSON.stringify({ results }));
  });
  return new CohereReranker({ apiKey: 'k' });
};
const rerankers: [string, () => BaseReranker][] = [
  ['Cohere', cohere],
  ['embeddings', () => new CrossEncoderReranker({
    embedFn: async (texts) => texts.map((text) => (text === 'query' ? [1, 0] : [scores[text], Math.sqrt(1 - scores[text] ** 2)])),
  })],
  ['a model', () => new LLMReranker({
    generateFn: async (prompt) => String(10 * scores[/Document: (\w+)/.exec(prompt)![1]]),
  })],
];

describe.each(rerankers)('%s', (_name, make) => {
  const rank = async (config?: { topK?: number; threshold?: number }) =>
    (await make().rerank('query', documents, config)).map(({ score, ...rest }) => ({ ...rest, score: Number(score.toFixed(6)) }));
  const result = (originalRank: number, newRank: number) =>
    ({ ...documents[originalRank], originalRank, newRank, score: scores[documents[originalRank].content] });

  it('ranks', async () => {
    expect(await rank()).toEqual([result(1, 0), result(0, 1), result(2, 2), result(3, 3)]);
    expect(await rank({ topK: 2 })).toEqual([result(1, 0), result(0, 1)]);
    expect(await rank({ threshold: 0.3 })).toEqual([result(1, 0), result(0, 1), result(2, 2)]);
    expect(await rank({ threshold: 0.3, topK: 1 })).toEqual([result(1, 0)]);
  });

  it('returns nothing when topK asks for no results', async () => {
    expect(await rank({ topK: 0 })).toEqual([]);
    expect(await rank({ topK: -1 })).toEqual([]);
  });
});

it.each([0, -1])('calls no provider when topK is %s', async (topK) => {
  const fetchSpy = jest.spyOn(globalThis, 'fetch').mockImplementation(async () => new Response('{}'));
  const embedFn = jest.fn(async () => []);
  const generateFn = jest.fn(async () => '0');
  const savedKey = process.env.COHERE_API_KEY;
  delete process.env.COHERE_API_KEY;
  try {
    expect(await new CohereReranker().rerank('query', documents, { topK })).toEqual([]);
  } finally {
    if (savedKey === undefined) delete process.env.COHERE_API_KEY;
    else process.env.COHERE_API_KEY = savedKey;
  }
  expect(await new CrossEncoderReranker({ embedFn }).rerank('query', documents, { topK })).toEqual([]);
  expect(await new LLMReranker({ generateFn }).rerank('query', documents, { topK })).toEqual([]);
  expect(fetchSpy).not.toHaveBeenCalled();
  expect(embedFn).not.toHaveBeenCalled();
  expect(generateFn).not.toHaveBeenCalled();
});

it('calls no provider when documents is empty', async () => {
  const fetchSpy = jest.spyOn(globalThis, 'fetch').mockImplementation(async () => new Response('{}'));
  const embedFn = jest.fn(async () => []);
  const generateFn = jest.fn(async () => '0');
  const savedKey = process.env.COHERE_API_KEY;
  delete process.env.COHERE_API_KEY;
  try {
    expect(await new CohereReranker().rerank('query', [])).toEqual([]);
    expect(await new CohereReranker({ apiKey: 'k' }).rerank('query', [])).toEqual([]);
  } finally {
    if (savedKey === undefined) delete process.env.COHERE_API_KEY;
    else process.env.COHERE_API_KEY = savedKey;
  }
  expect(await new CrossEncoderReranker({ embedFn }).rerank('query', [])).toEqual([]);
  expect(await new CrossEncoderReranker().rerank('query', [])).toEqual([]);
  expect(await new LLMReranker({ generateFn }).rerank('query', [])).toEqual([]);
  expect(fetchSpy).not.toHaveBeenCalled();
  expect(embedFn).not.toHaveBeenCalled();
  expect(generateFn).not.toHaveBeenCalled();
});

it('ranks by the words without embeddings', async () => {
  const found = await new CrossEncoderReranker().rerank('three', documents);
  expect(found.map(({ id, originalRank, newRank }) => [id, originalRank, newRank])).toEqual([['id-2', 2, 0], ['id-0', 0, 1], ['id-1', 1, 2], ['id-3', 3, 3]]);
  expect(await new CrossEncoderReranker().rerank('three', documents, { threshold: 0.001 })).toHaveLength(1);
  expect(await new CrossEncoderReranker().rerank('three', documents, { topK: 2 })).toHaveLength(2);
});
