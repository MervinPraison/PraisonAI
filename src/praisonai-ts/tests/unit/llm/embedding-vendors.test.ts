/** Mistral and Voyage embeddings: their own address, key and field names. */
import '../../helpers/http-model-server';
import { embed, embedMany } from '../../../src/llm/embeddings';
import { embed as rootEmbed } from '../../../src/embeddings';

const saved = { ...process.env };
let sent: Array<{ url: string; key: string | null; body: any }>;
beforeEach(() => {
  sent = [];
  for (const name of ['OPENAI_BASE_URL', 'PRAISONAI_BACKEND', 'MISTRAL_API_KEY', 'VOYAGE_API_KEY']) delete process.env[name];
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
