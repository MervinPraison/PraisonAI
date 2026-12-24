/** `cache: true` must not keep answers that can never be served again. */
jest.unmock('openai');
import { Agent } from '../../../src/agent/simple';

describe('the response cache', () => {
  let now = 1_000_000;
  let calls = 0;
  const answer = (async () => {
    calls++;
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: `a${calls}` } }] }),
      { headers: { 'content-type': 'application/json' } });
  }) as typeof fetch;
  const agent = () => new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'k', fetch: answer, verbose: false, stream: false, cache: true, cacheTTL: 10 });
  const size = (a: Agent) => (a as unknown as { responseCache: Map<string, unknown> }).responseCache.size;

  beforeEach(() => {
    calls = 0;
    jest.spyOn(Date, 'now').mockImplementation(() => now);
  });
  afterEach(() => jest.restoreAllMocks());

  it('drops expired answers and keeps the live ones', async () => {
    const a = agent();
    for (const prompt of ['one', 'two', 'three']) await a.chat(prompt);
    now += 6_000;
    await a.chat('four');
    expect(size(a)).toBe(4);
    now += 6_000;
    await a.chat('five');
    expect(size(a)).toBe(2);
    await expect(a.chat('four')).resolves.toBe('a4');
    expect(calls).toBe(5);
  });

  it('renews an answer that is asked for again after it expired', async () => {
    const a = agent();
    await a.chat('one');
    now += 9_000;
    await a.chat('two');
    now += 2_000;
    await expect(a.chat('one')).resolves.toBe('a3');
    now += 9_000;
    await a.chat('three');
    expect(size(a)).toBe(2);
    await expect(a.chat('one')).resolves.toBe('a3');
  });
});
