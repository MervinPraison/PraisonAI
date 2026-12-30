import { startModelServer, type ModelScript, type ModelServer } from '../../helpers/http-model-server';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Agent, db, GoalCriteria } from '../../../src/index';
import { parseGoalVerdict } from '../../../src/goal/judge';
import { removeFolder } from '../../helpers/remove-folder';

let server: ModelServer;
let judged: string[];
let worked: string[];
const dirs: string[] = [];

/** The judge and the worker share a server; the judge's prompt tells them apart. */
const serve = async (judge: (n: number) => ReturnType<Extract<ModelScript, Function>>, work = (n: number) => ({ text: `work ${n}` }) as any) => {
  judged = [];
  worked = [];
  server = await startModelServer((request) => {
    const prompt: string = request.messages[request.messages.length - 1].content;
    if (prompt.startsWith('You are an independent completion judge')) return judge(judged.push(prompt));
    return work(worked.push(prompt));
  });
};
const no = (reason = 'not yet') => ({ text: JSON.stringify({ verdict: 'continue', reason }) });
const yes = { text: 'Sure:\n```json\n{"verdict": "done", "reason": "all listed"}\n```' };
const agent = (config: Record<string, unknown> = {}) =>
  new Agent({ instructions: 'Work.', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false, ...config } as any);

afterEach(async () => {
  await server?.close();
  dirs.splice(0).forEach(removeFolder);
  jest.restoreAllMocks();
});

const TASK = 'Write the release notes and check every entry';

describe('runGoal', () => {
  it('works until the judge finds the goal met, and says why it was not', async () => {
    await serve((n) => (n < 3 ? no(`entry ${n} is missing`) : yes));
    const result = await agent().runGoal(TASK, 'every change is listed', {
      criteria: { outcome: 'notes.md lists all', verification: 'show the list', constraints: ['invent nothing'] },
    });
    expect(result).toMatchObject({ success: true, completionReason: 'goal_met', output: 'work 3', iterations: 3 });
    expect(judged[0]).toContain('GOAL: every change is listed');
    expect(judged[0]).toContain('  - invent nothing');
    expect(judged[0]).toContain('work 1');
    expect(worked[1]).toContain('Reason it is not done yet: entry 1 is missing');
    expect(worked[1]).toContain('CONSTRAINTS (never violate): invent nothing');
  });

  it('a claim of the agent does not end it', async () => {
    await serve((n) => (n < 2 ? no() : yes), () => ({ text: 'Task completed. <promise>DONE</promise>' }));
    await agent().runGoal(TASK, 'goal');
    expect(worked).toHaveLength(2);
  });

  it('pauses at maxTurns and goes on later, counting the turns before', async () => {
    await serve((n) => (n < 4 ? no() : yes));
    const a = agent();
    const paused = await a.runGoal(TASK, 'goal', { maxTurns: 2 });
    expect(paused).toMatchObject({ success: false, completionReason: 'budget_paused', iterations: 2 });
    const done = await a.runGoal(TASK, 'goal', { maxTurns: 10 });
    expect(done).toMatchObject({ success: true, iterations: 2 });
  });

  it('is saved with the session: another process goes on', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'goal-'));
    dirs.push(dir);
    await serve((n) => (n < 2 ? no('chapter 2 is missing') : yes));
    const open = () => db(`sqlite:${join(dir, 'data.db')}`);
    const first = agent({ db: open(), sessionId: 's1' });
    await first.runGoal(TASK, 'goal', { maxTurns: 1, criteria: new GoalCriteria({ outcome: 'a book' }) });

    const store = open();
    expect((await store.getSession('s1'))?.metadata?.goal_state).toMatchObject({ goal: 'goal', status: 'paused', turns_used: 1, last_reason: 'chapter 2 is missing' });
    expect((await store.getMessages('s1')).length).toBeGreaterThan(0);
    await agent({ db: store, sessionId: 's1' }).runGoal(TASK, 'goal', { maxTurns: 5 });
    // The criteria of the first run are still those of the second.
    expect(judged[1]).toContain('DEFINITION OF DONE: a book');
    expect((await open().getSession('s1'))?.metadata?.goal_state).toMatchObject({ status: 'done', turns_used: 2 });
  });

  it('stops when the judge never gives a verdict', async () => {
    await serve(() => ({ text: 'hmm' }));
    await expect(agent().runGoal(TASK, 'goal')).resolves.toMatchObject({ success: false, completionReason: 'budget_paused', iterations: 3 });
  });

  it('checks that fail are not put to the judge', async () => {
    await serve(() => yes);
    let runs = 0;
    const a = agent({ autonomy: { verificationHooks: [{ name: 'tests', run: () => (++runs < 2 ? { success: false, output: '1 failed' } : true) }] } });
    await expect(a.runGoal(TASK, 'goal')).resolves.toMatchObject({ success: true, iterations: 2 });
    expect(judged).toHaveLength(1);
    expect(judged[0]).toContain('[PASS] tests');
    expect(worked[1]).toContain('1 failed');
  });

  it('cancels while the judge thinks, and can go on after that', async () => {
    await serve((n) => (n < 2 ? { hang: true } : yes));
    const controller = new AbortController();
    const a = agent();
    const run = a.runGoal(TASK, 'goal', { signal: controller.signal });
    await server.waitForRequests(2);
    controller.abort();
    await expect(run).rejects.toMatchObject({ code: 'CANCELLED' });
    expect(server.requests).toHaveLength(2);
    await expect(a.runGoal(TASK, 'goal')).resolves.toMatchObject({ success: true });
  });

  it('the judge can be another model', async () => {
    await serve(() => yes);
    await agent().runGoal(TASK, 'goal', { judgeModel: 'gpt-4o' });
    expect(server.requests.map((r) => r.body.model)).toEqual(['gpt-4o-mini', 'gpt-4o']);
  });

  it('needs a real limit of turns', async () => {
    await serve(() => yes);
    await expect(agent().runGoal(TASK, 'goal', { maxTurns: Infinity })).rejects.toThrow('maxTurns');
    expect(server.requests).toHaveLength(0);
  });
});

it.each([
  ['{"verdict":"done","reason":"ok"}', 'done'],
  ['{"done": true}', 'done'],
  ['{"done": false}', 'continue'],
  ['text {bad} {"verdict":"continue","reason":"a } brace"}', 'continue'],
  ['{"verdict":"maybe"}', undefined],
  ['done', undefined],
])('parseGoalVerdict %s', (text, verdict) => {
  expect(parseGoalVerdict(text)?.verdict).toBe(verdict);
});
