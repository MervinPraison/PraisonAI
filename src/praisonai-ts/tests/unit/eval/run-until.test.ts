import { startModelServer, type ModelScript, type ModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/index';

let server: ModelServer;
const serve = async (script: ModelScript) => (server = await startModelServer(script));
afterEach(async () => { await server?.close(); jest.restoreAllMocks(); });
const agent = (config: Record<string, unknown> = {}) =>
  new Agent({ instructions: 'Explain.', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false, ...config } as any);
const lastUser = (i: number): string => server.requests[i].messages.filter((m) => m.role === 'user').pop().content;
/** Even requests are answers, odd ones the judge. */
const scores = (...list: number[]): ModelScript => (_, i) =>
  i % 2 === 0
    ? { text: `answer ${i / 2 + 1}` }
    : { text: `SCORE: ${list[(i - 1) / 2]}\nREASONING: needs work ${(i + 1) / 2}\nSUGGESTIONS:\n- add an example` };

describe('runUntil', () => {
  it('improves the answer until the score is reached', async () => {
    await serve(scores(4, 6, 9));
    const seen: number[] = [];
    const result = await agent().runUntil('Explain closures', { criteria: 'clear, with an example', onIteration: (it) => { seen.push(it.score); } });
    expect(result).toMatchObject({ success: true, numIterations: 3, bestScore: 9, bestOutput: 'answer 3', scoreHistory: [4, 6, 9] });
    expect(seen).toEqual([4, 6, 9]);
    expect(server.requests).toHaveLength(6);
    expect(lastUser(1)).toContain('clear, with an example');
    expect(lastUser(1)).toContain('answer 1');
    expect(lastUser(2)).toContain('Explain closures\n\nPrevious feedback to address:\nneeds work 1');
    expect(lastUser(2)).toContain('- add an example');
  });

  it('stops at maxIterations with the best answer, not the last', async () => {
    await serve(scores(3, 7, 5));
    const result = await agent().runUntil('Explain', { criteria: 'c', maxIterations: 3 });
    expect(result).toMatchObject({ success: false, numIterations: 3, bestScore: 7, bestOutput: 'answer 2', finalScore: 5, finalOutput: 'answer 3' });
  });

  it("'review' makes every iteration", async () => {
    await serve(scores(9, 9));
    await expect(agent().runUntil('Explain', { criteria: 'c', mode: 'review', maxIterations: 2 })).resolves.toMatchObject({ success: true, numIterations: 2 });
  });

  it('scores with a function', async () => {
    await serve((_, i) => ({ text: 'x'.repeat(i + 1) }));
    const result = await agent().runUntil('Explain', { metric: (output) => output.length, threshold: 3 });
    expect(result.scoreHistory).toEqual([1, 2, 3]);
    expect(lastUser(1)).toContain('scored 1; at least 3');
  });

  it('a metric that gives no number never passes', async () => {
    await serve(() => ({ text: 'x' }));
    await expect(agent().runUntil('Explain', { metric: () => NaN, threshold: 0.5, maxIterations: 2 })).resolves.toMatchObject({ success: false, scoreHistory: [0, 0] });
  });

  it('uses another model, or another judge, when asked to', async () => {
    await serve(scores(9));
    await agent().runUntil('Explain', { criteria: 'c', judgeModel: 'gpt-4o' });
    expect(server.requests.map((r) => r.body.model)).toEqual(['gpt-4o-mini', 'gpt-4o']);
    await server.close();
    await serve([{ text: 'a' }]);
    await expect(agent().runUntil('Explain', { judge: { run: async () => ({ score: 10 }) } })).resolves.toMatchObject({ success: true });
  });

  it('rejects when the judge cannot be asked, instead of scoring 0', async () => {
    jest.spyOn(console, 'error').mockImplementation(() => undefined);
    await serve([{ text: 'a' }, { status: 401, error: { message: 'bad key' } }]);
    await expect(agent().runUntil('Explain', { criteria: 'c' })).rejects.toThrow('bad key');
    expect(server.requests).toHaveLength(2);
  });

  it('cancels while the judge scores', async () => {
    await serve([{ text: 'a' }, { hang: true }]);
    const controller = new AbortController();
    const run = agent().runUntil('Explain', { criteria: 'c', signal: controller.signal });
    await server.waitForRequests(2);
    controller.abort();
    await expect(run).rejects.toMatchObject({ code: 'CANCELLED' });
    await server.waitForAborts(1);
    expect(server.requests).toHaveLength(2);
  });

  it.each([{ maxIterations: Infinity }, { maxIterations: 0 }, { threshold: NaN }, { mode: 'x' as any }])('refuses %j', async (options) => {
    await serve([]);
    await expect(agent().runUntil('Explain', options)).rejects.toThrow();
    expect(server.requests).toHaveLength(0);
  });
});
