import { startModelServer, type ModelScript, type ModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/index';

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
