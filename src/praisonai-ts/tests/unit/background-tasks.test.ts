import { startModelServer, type ModelServer } from '../helpers/http-model-server';
import { alarm, until } from '../helpers/wait';
import { Agent, AgentTeam, BackgroundConfig, BackgroundRunner, TaskStatus, getBackgroundRunner, handoff } from '../../src';
import { BackgroundRunner as FromJobs } from '../../src/jobs';

let server: ModelServer;
const unhandled = jest.fn();
beforeAll(async () => {
  server = await startModelServer();
  process.on('unhandledRejection', unhandled);
});
afterAll(async () => {
  process.off('unhandledRejection', unhandled);
  await server.close();
});
beforeEach(() => { server.requests.length = 0; });
let logged: jest.SpyInstance;
beforeEach(() => { logged = jest.spyOn(console, 'error').mockImplementation(() => undefined); });
afterEach(async () => {
  jest.restoreAllMocks();
  await sleep(5);
  expect(unhandled).not.toHaveBeenCalled();
});

const sleep = (ms: number) => new Promise((done) => setTimeout(done, ms));
const makeAgent = (options: object = {}) => new Agent({
  name: 'Worker', instructions: 'x', verbose: false, llm: 'gpt-6-luna', apiKey: 'test', baseURL: server.url, ...options,
} as any);

it('knows the type of the result, for a function that takes the task and for one that takes arguments', async () => {
  const runner = new BackgroundRunner();
  const plain: Promise<number> = runner.submit(async () => 5).wait();
  const withTask: Promise<number> = runner.submit(async (task) => (task.signal.aborted ? 0 : 5)).wait();
  const named: Promise<number> = runner.submit(async (task) => (task.signal.aborted ? 0 : 5), { name: 'n' }).wait();
  const withArgs: Promise<number> = runner.submit((a, b) => a.length + b, { args: ['four', 1] as [string, number] }).wait();
  const one: Promise<number> = runner.submit((a: number) => a, { args: [5] }).wait();
  expect(await Promise.all([plain, withTask, named, withArgs, one])).toEqual([5, 5, 5, 5, 5]);
});

it('runs the example of the docs', async () => {
  server.setScript(() => ({ text: 'the analysis' }));
  const agent = makeAgent();
  const runner = new BackgroundRunner({ maxConcurrentTasks: 5 });
  const task = await runner.submit(() => agent.start('Analyze this data'), { name: 'analysis-task', timeout: 300 });
  expect([task.name, task.isCompleted]).toEqual(['analysis-task', false]);
  expect(await runner.waitForTask(task.id)).toBe('the analysis');
  expect(task).toMatchObject({ status: TaskStatus.COMPLETED, result: 'the analysis', progress: 1, isSuccessful: true });
  expect(FromJobs).toBe(BackgroundRunner);
});

it('gives a function its arguments, keeps to the limit and to the order', async () => {
  const runner = new BackgroundRunner(new BackgroundConfig({ maxConcurrentTasks: 2 }));
  let running = 0;
  let most = 0;
  const order: number[] = [];
  const work = async (id: number, ms: number) => {
    order.push(id);
    most = Math.max(most, ++running);
    await sleep(ms);
    running--;
    return id * 10;
  };
  const tasks = [1, 2, 3, 4, 5].map((id) => runner.submit(work, { args: [id, 15] }));
  expect(tasks[0].status).toBe('pending'); // submit() never runs the work itself
  await sleep(1);
  expect([runner.runningTasks.length, runner.pendingTasks.length]).toEqual([2, 3]);
  await runner.waitAll();
  expect([most, order, tasks.map((task) => task.result)]).toEqual([2, [1, 2, 3, 4, 5], [10, 20, 30, 40, 50]]);
  expect(tasks[0].name).toBe('work');
});

it('keeps a failure in the task, says so once, and throws it only to who waits', async () => {
  const runner = new BackgroundRunner();
  const boom = Object.assign(new Error('no disk'), { code: 'ENOSPC' });
  const ends: unknown[] = [];
  const onComplete = (task: { status: string }) => ends.push(task.status);
  const tasks = [
    runner.submit(async () => { throw boom; }, { name: 'a', onComplete }),
    runner.submit(() => { throw new Error('at once'); }, { name: 'b', onComplete }),
    runner.submit(() => Promise.reject(undefined), { name: 'c', onComplete }),
  ];
  expect((await runner.waitAll()).map((task) => [task.status, task.error])).toEqual([
    ['failed', 'no disk'], ['failed', 'at once'], ['failed', 'undefined'],
  ]);
  await expect(tasks[0].wait()).rejects.toBe(boom);
  expect(ends).toEqual(['failed', 'failed', 'failed']);
  await sleep(5);
  expect(logged.mock.calls.filter(([line]) => /Background task a failed: no disk/.test(String(line)))).toHaveLength(1);
});

it('does not let a broken callback harm the task', async () => {
  const runner = new BackgroundRunner({ maxConcurrentTasks: 1 });
  const first = runner.submit(() => 1, { onComplete: () => { throw new Error('sync'); } });
  const second = runner.submit(() => 2, { onComplete: async () => { throw new Error('async'); } });
  expect([await first.wait(), await second.wait()]).toEqual([1, 2]);
});

it('reports progress', async () => {
  const seen: unknown[] = [];
  const task = new BackgroundRunner().submit(async (me) => {
    me.updateProgress(0.4, 'almost half');
    me.updateProgress(7);
    return 'done';
  }, { onProgress: ({ progress, metadata }) => seen.push([progress, metadata.lastMessage]) });
  await task.wait();
  task.updateProgress(0.1);
  expect([seen, task.progress]).toEqual([[[0.4, 'almost half'], [1, 'almost half']], 1]);
});

it('gives up waiting after a time, and the task goes on', async () => {
  const runner = new BackgroundRunner();
  let finish!: (answer: string) => void;
  const task = runner.submit(() => new Promise<string>((resolve) => { finish = resolve; }));
  await expect(task.wait(0.01)).rejects.toMatchObject({ name: 'TimeoutError' });
  expect((await runner.waitAll(0.001))[0].status).toBe('running');
  finish('late');
  expect(await task.wait(20)).toBe('late');
  await expect(runner.waitForTask('nope')).rejects.toThrow('No background task nope');
});

it('cancels a waiting and a running task, and ignores what they still do', async () => {
  const runner = new BackgroundRunner({ maxConcurrentTasks: 1 });
  const ends: string[] = [];
  const started = jest.fn();
  const options = { onComplete: ({ status }: { status: string }) => ends.push(status) };
  const running = runner.submit(async (me) => { await sleep(20); if (me.signal.aborted) throw new Error('late'); }, options);
  const waiting = runner.submit(started, options);
  await sleep(1);
  expect([runner.cancelTask(waiting.id), running.cancel(), running.cancel(), runner.cancelTask('nope')]).toEqual([true, true, false, false]);
  await expect(running.wait()).rejects.toMatchObject({ name: 'AbortError' });
  expect(await runner.submit(() => 'next').wait()).toBe('next'); // the place in line is free at once
  await sleep(30);
  expect([running.status, running.error, ends, started.mock.calls.length]).toEqual(['cancelled', undefined, ['cancelled', 'cancelled'], 0]);
});

it.each([['an agent', false], ['a streaming agent', true]])('stops the request of %s that is cancelled or out of time', async (_, stream) => {
  server.setScript(() => ({ hang: true }));
  const runner = new BackgroundRunner();
  const before = server.aborted;
  const cancelled = runner.submitAgent(makeAgent({ stream }), 'q');
  await server.waitForRequests(1);
  cancelled.cancel();
  await server.waitForAborts(before + 1);
  const time = alarm(50);
  const late = runner.submitAgent(makeAgent({ stream }), 'q', { timeout: 0.05 });
  const failed = expect(late.wait()).rejects.toThrow('Task timed out after 0.05s');
  await server.waitForRequests(2);
  await time.ring();
  await failed;
  time.restore();
  await server.waitForAborts(before + 2);
  expect([cancelled.name, cancelled.status, late.status, late.error]).toEqual(['agent_Worker', 'cancelled', 'failed', 'Task timed out after 0.05s']);
});

it('stops a team, and an agent whose own signal aborts', async () => {
  server.setScript(() => ({ hang: true }));
  const runner = new BackgroundRunner();
  const before = server.aborted;
  const team = runner.submitAgent(new AgentTeam({ agents: [makeAgent()], tasks: ['t'], verbose: false } as any), 'q');
  await server.waitForRequests(1);
  team.cancel();
  await server.waitForAborts(before + 1);
  const stop = new AbortController();
  const own = runner.submitAgent(makeAgent({ signal: stop.signal }), 'q');
  await server.waitForRequests(2);
  stop.abort();
  await expect(own.wait()).rejects.toThrow();
  expect(own.status).toBe('failed');
});

it('forgets finished tasks when asked, and later by itself', async () => {
  const runner = new BackgroundRunner({ cleanupDelay: 60 });
  const first = runner.submit(() => ({ rows: 3 }), { name: 'first' });
  await first.wait();
  const running = runner.submit(() => new Promise(() => undefined));
  expect(runner.listTasks(TaskStatus.COMPLETED)).toEqual([expect.objectContaining({ id: first.id, name: 'first', status: 'completed', result: { rows: 3 } })]);
  const later = Date.now() + 61_000;
  const clock = jest.spyOn(Date, 'now').mockImplementation(() => later);
  runner.submit(() => 1);
  expect(runner.getTask(first.id)).toBeUndefined();
  clock.mockRestore();
  await sleep(5);
  runner.clearCompleted();
  expect(runner.tasks).toEqual([running]);
  runner.cancelAll();
});

it('refuses what cannot run, and names a setting that nothing reads', () => {
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
  const runner = getBackgroundRunner();
  expect(getBackgroundRunner()).toBe(runner);
  expect(() => runner.submit('x' as any)).toThrow(TypeError);
  expect(() => runner.submitAgent({} as any, 'q')).toThrow('must have a start(), chat() or run()');
  expect(() => runner.submit(() => 1, { timeout: -1 })).toThrow(RangeError);
  expect(() => new BackgroundRunner({ maxConcurrentTasks: 0 })).toThrow(RangeError);
  expect(runner.tasks).toEqual([]);
  const silent = process.env.PRAISONAI_PARITY_SILENT;
  delete process.env.PRAISONAI_PARITY_SILENT;
  new BackgroundRunner({ maxConcurrent: 3 } as any);
  if (silent !== undefined) process.env.PRAISONAI_PARITY_SILENT = silent;
  expect(String(warn.mock.calls[0]?.[0])).toContain('nothing reads maxConcurrent.');
});

it('starts an agent afresh when a tool behind a handoff submitted it', async () => {
  const runner = new BackgroundRunner();
  let calls = 0;
  server.setScript((request) => {
    const { messages } = request.body;
    if (messages[messages.length - 1].role === 'tool') return { text: 'done' };
    if (messages[0].content.includes('FRONT')) return { tools: [{ name: 'to_back', args: {} }] };
    return ++calls === 1 ? { tools: [{ name: 'later', args: {} }] } : { text: 'answer' };
  });
  const later = () => { runner.submitAgent(front, 'again'); return 'submitted'; };
  const back: Agent = makeAgent({ name: 'Back', instructions: 'BACK', tools: [later] });
  const front: Agent = makeAgent({ name: 'Front', instructions: 'FRONT', handoffs: [handoff({ agent: back, name: 'to_back' })] });
  await front.start('go');
  await runner.waitAll();
  const results = server.requests.flatMap(({ body }) => body.messages).filter(({ role }: any) => role === 'tool').map(({ content }: any) => content);
  expect([calls, results.filter((text: string) => /cycl/i.test(text))]).toEqual([2, []]);
});
