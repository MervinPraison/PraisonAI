import { startModelServer, type ModelScript, type ModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/index';
import { MemoryDbAdapter } from '../../../src/db';

let server: ModelServer;
const serve = async (script: ModelScript) => (server = await startModelServer(script));
afterEach(async () => { await server?.close(); jest.restoreAllMocks(); });
const agent = (config: Record<string, unknown> = {}) =>
  new Agent({ instructions: 'Work.', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false, planning: true, ...config } as any);
const lastUser = (i: number): string => server.requests[i].messages.filter((m) => m.role === 'user').pop().content;
const PLAN = { text: '1. find the facts\n2. write the text' };

describe('start() with planning', () => {
  it('plans, works through every step with its tools, then writes one report', async () => {
    await serve([PLAN, { tools: [{ name: 'search', args: { q: 'bees' } }] }, { text: 'bees fly' }, { text: 'a text' }, { text: 'the report' }]);
    const asked: string[] = [];
    const a = agent({ tools: [function search(q: string) { asked.push(q); return 'they fly'; }] });
    await expect(a.start('Write about bees')).resolves.toBe('the report');
    expect(asked).toHaveLength(1);
    expect(lastUser(1)).toContain('Step 1 of 2: find the facts');
    expect(lastUser(3)).toContain('Step 2 of 2: write the text');
    expect(JSON.stringify(server.requests[3].messages)).toContain('bees fly');
    expect(lastUser(4)).toContain('### Step 1: find the facts\n\nbees fly');
    expect(server.requests).toHaveLength(5);
    expect(a.lastPlan?.steps.map((step) => step.status)).toEqual(['completed', 'completed']);
  });

  it('answers directly when the plan is empty, as in Python', async () => {
    await serve([{ text: ' ' }, { text: 'the answer' }]);
    const a = agent();
    await expect(a.start('Write')).resolves.toBe('the answer');
    expect(a.lastPlan?.steps).toEqual([]);
  });

  it('saves the tokens of the plan with the first run', async () => {
    const usage = { prompt: 10, completion: 5 };
    await serve([{ ...PLAN, usage }, { text: 'a', usage }, { text: 'b', usage }, { text: 'c', usage }]);
    const db = new MemoryDbAdapter();
    const a = agent({ db, sessionId: 's' });
    await a.start('Write');
    const runs = await db.listRuns('s');
    expect(runs.map((run) => [run.status, run.tokenUsage?.totalTokens]).sort()).toEqual([['completed', 15], ['completed', 15], ['completed', 30]]);
    expect(a.costSummary.tokensIn + a.costSummary.tokensOut).toBe(60);
    expect(await db.getMessages('s')).toHaveLength(6);
  });

  it('saves a run that failed when there is no plan', async () => {
    await serve([{ status: 401, error: { message: 'bad key' } }]);
    jest.spyOn(console, 'error').mockImplementation(() => undefined);
    const db = new MemoryDbAdapter();
    await expect(agent({ db, sessionId: 's' }).start('Write')).rejects.toThrow('bad key');
    expect(await db.listRuns('s')).toMatchObject([{ status: 'failed', error: expect.stringContaining('bad key') }]);
  });

  it('a plan of one step needs no report', async () => {
    await serve([{ text: '1. answer' }, { text: 'the answer' }]);
    await expect(agent().start('Write')).resolves.toBe('the answer');
    expect(server.requests).toHaveLength(2);
  });

  it('runs at most maxSteps steps, and says so', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    await serve((_, i) => (i === 0 ? { text: '1. a\n2. b\n3. c\n4. d' } : { text: `r${i}` }));
    await agent({ planning: { maxSteps: 2 } }).start('Write');
    expect(server.requests).toHaveLength(1 + 2 + 1);
    expect(JSON.stringify(warn.mock.calls)).toContain('only the first 2');
  });

  it('stops on abort, in a step', async () => {
    await serve([PLAN, { hang: true }]);
    const controller = new AbortController();
    const a = agent({ signal: controller.signal });
    const run = a.start('Write');
    await server.waitForRequests(2);
    controller.abort();
    await expect(run).rejects.toMatchObject({ code: 'CANCELLED' });
    expect(server.requests).toHaveLength(2);
    expect(a.lastPlan?.steps.map((step) => step.status)).toEqual(['failed', 'pending']);
  });

  it('stops on abort, while it plans', async () => {
    await serve([{ hang: true }]);
    const controller = new AbortController();
    const run = agent({ signal: controller.signal }).start('Write');
    await server.waitForRequests(1);
    controller.abort();
    await expect(run).rejects.toMatchObject({ code: 'CANCELLED' });
    expect(server.requests).toHaveLength(1);
  });

  it('only the report has to fit an output schema', async () => {
    const schema = { type: 'object', properties: { title: { type: 'string' } }, required: ['title'], additionalProperties: false };
    await serve([PLAN, { text: 'facts' }, { text: 'text' }, { text: '{"title":"Bees"}' }]);
    const answer = await agent({ outputSchema: schema }).start('Write');
    expect(String(answer)).toContain('Bees');
    expect(server.requests.map((r) => 'response_format' in r.body)).toEqual([false, false, false, true]);
  });

  it('chat() stays one turn that follows the plan', async () => {
    await serve([PLAN, { text: 'the answer' }]);
    await expect(agent().chat('Write')).resolves.toBe('the answer');
    expect(JSON.stringify(server.requests[1].messages)).toContain('find the facts');
  });

  it.each(['reasoning', 'read_only', 'auto'])("the preset '%s' is no model name", async (planning) => {
    jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    await serve((_, i) => (i === 0 ? PLAN : { text: 'r' }));
    await agent({ planning }).start('Write');
    expect(new Set(server.requests.map((r) => r.body.model))).toEqual(new Set(['gpt-4o-mini']));
  });
});

describe('seed and temperature of the call', () => {
  const settingsOf = () => server.requests.map(({ body }) => [body.model, body.seed, body.temperature]);

  it.each<true | { llm: string }>([true, { llm: 'gpt-4.1-mini' }])('hold for the plan too, with planning: %j', async (planning) => {
    await serve([PLAN, { text: 'a' }, { text: 'b' }, { text: 'c' }]);
    await agent({ planning }).start('Write', { seed: 7, temperature: 0.3 });
    const planner = planning === true ? 'gpt-4o-mini' : planning.llm;
    expect(settingsOf()).toEqual([[planner, 7, 0.3], ...Array(3).fill(['gpt-4o-mini', 7, 0.3])]);
  });

  it('are not in the plan of a call without them', async () => {
    await serve([{ text: '1. answer' }, { text: 'a' }]);
    await agent().start('Write');
    expect(settingsOf()).toEqual([['gpt-4o-mini', undefined, undefined], ['gpt-4o-mini', undefined, undefined]]);
  });
});
