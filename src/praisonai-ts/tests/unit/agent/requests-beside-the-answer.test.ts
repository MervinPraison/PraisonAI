/** What an agent asks beside its answer (facts to learn, a skill review, a judge) ends with the run. Over a real local server. */
import { startModelServer, type ModelServer, type RecordedRequest } from '../../helpers/http-model-server';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { Agent, type SimpleAgentConfig } from '../../../src/agent/simple';
import { LLMGuardrail } from '../../../src/guardrails/llm-guardrail';
import { openaiCompatible } from '../../../src/openai-compatible';

let server: ModelServer;
let home: string;
let logged: jest.SpyInstance[];
const before = process.env.PRAISONAI_HOME;
/** The helper request never gets an answer. */
const isHelper = ({ body }: RecordedRequest) => /extract learnings|against this criteria|skill_manage/i.test(JSON.stringify(body));
beforeEach(async () => {
  home = process.env.PRAISONAI_HOME = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-beside-'));
  server = await startModelServer((request) => (isHelper(request) ? { hang: true } : { text: 'the answer' }));
  logged = (['log', 'warn', 'error'] as const).map((level) => jest.spyOn(console, level).mockImplementation(() => undefined));
});
afterEach(async () => {
  logged.forEach((spy) => spy.mockRestore());
  await server.close();
  if (before === undefined) delete process.env.PRAISONAI_HOME; else process.env.PRAISONAI_HOME = before;
  fs.rmSync(home, { recursive: true, force: true });
});

const agentWith = (config: Partial<SimpleAgentConfig>) =>
  new Agent({ name: 'Ann', instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false, ...config });
const review = { shouldReview: () => true, reviewPrompt: () => 'Review it' };

const HELPERS: Array<[string, Partial<SimpleAgentConfig>]> = [['learn', { learn: 'agentic' }], ['selfImprove', { selfImprove: review as any }]];
describe.each(HELPERS)('%s', (_name, config) => {
  it('is given up when the caller aborts, and the finished answer is returned', async () => {
    const agent = agentWith(config);
    const stop = new AbortController();
    const run = agent.start('q', { signal: stop.signal });
    await server.waitForRequests(2);
    stop.abort();
    await expect(run).resolves.toBe('the answer');
    await server.waitForAborts(1);
    expect(agent.lastStopReason).toBe('completed');
    expect(agent.getHistory()).toHaveLength(2);
    expect(logged.flatMap((spy) => spy.mock.calls)).toEqual([]);
  });

  it('is given up at the time limit, also with returnOutcome', async () => {
    const run = await agentWith({ ...config, maxExecutionTime: 0.3 }).run('q', { returnOutcome: true });
    expect(run).toMatchObject({ succeeded: true, output: 'the answer', stopReason: 'completed' });
    await server.waitForAborts(1);
    expect(server.requests).toHaveLength(2);
  });

  it('does not hold the answer when the model object does not look at the signal', async () => {
    const model = openaiCompatible('m', { apiKey: 'test', baseURL: server.url });
    const deaf = Object.assign(Object.create(model), {
      generateText: ({ signal: _, ...options }: any) => model.generateText(options),
    });
    await expect(agentWith({ ...config, llm: deaf, baseURL: undefined, maxExecutionTime: 0.3 }).start('q')).resolves.toBe('the answer');
  });
});

it('ends the learning of the last step of a plan with the whole run', async () => {
  server.setScript((request, i) => (isHelper(request) ? { hang: true } : { text: i === 0 ? '1. answer' : 'the answer' }));
  await expect(agentWith({ planning: true, learn: 'agentic', maxExecutionTime: 0.3 }).start('q')).resolves.toBe('the answer');
});

describe('the judge of a guardrail', () => {
  it.each([['the caller aborts', {}, 'CANCELLED'], ['the time is up', { maxExecutionTime: 0.3 }, 'TIME_LIMIT']])('is given up when %s', async (_when, more, code) => {
    const agent = agentWith({ guardrails: 'must be polite', ...more });
    const stop = new AbortController();
    const run = agent.start('q', { signal: stop.signal });
    const ended = expect(run).rejects.toMatchObject({ code });
    await server.waitForRequests(2);
    if (code === 'CANCELLED') stop.abort();
    await ended;
    await server.waitForAborts(1);
    expect(server.requests).toHaveLength(2);
    expect(logged.flatMap((spy) => spy.mock.calls).join()).not.toMatch(/guardrail/i);
  });

  it('is given up too when it is a guardrail with a model of its own', async () => {
    const judge = new LLMGuardrail({ name: 'polite', criteria: 'polite', llm: openaiCompatible('judge', { apiKey: 'test', baseURL: server.url }) as any });
    await expect(agentWith({ guardrails: judge as any, maxExecutionTime: 0.3 }).start('q')).rejects.toMatchObject({ code: 'TIME_LIMIT' });
    await server.waitForAborts(1);
  });

  it('gives a check function the signal of the run', async () => {
    let seen: AbortSignal | undefined;
    await agentWith({ guardrails: (_text: string, context: any) => { seen = context.signal; return true; } }).start('q', { signal: new AbortController().signal });
    expect(seen).toBeInstanceOf(AbortSignal);
  });
});
