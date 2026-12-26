import '../../helpers/http-model-server';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { createFileJobStorage, createJobQueue, type JobQueue } from '../../../src/cli/features/background-jobs';
import { createScheduler } from '../../../src/cli/features/scheduler';
import { startModelServer } from '../../helpers/http-model-server';
import { runCli } from '../../helpers/run-cli';

const saved = { ...process.env };
let dir: string;
let file: string;
beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-jobs-'));
  file = path.join(dir, 'jobs.json');
  process.env.PRAISONAI_HOME = dir;
});
afterEach(() => {
  queues.splice(0).forEach((queue) => queue.stop());
  process.env = { ...saved };
  fs.rmSync(dir, { recursive: true, force: true });
});
const until = async (done: () => unknown) => {
  for (let i = 0; i < 300 && !(await done()); i++) await new Promise((resolve) => setTimeout(resolve, 10));
};
const queues: JobQueue[] = [];
const queueOn = (config = {}) => {
  const queue = createJobQueue({ storage: createFileJobStorage(file), retryDelay: 1, ...config });
  queues.push(queue);
  return queue;
};

it('runs each job once when two workers share the file', async () => {
  const ran: string[] = [];
  const queues = [queueOn({ concurrency: 2 }), queueOn({ concurrency: 2 })];
  for (const queue of queues) {
    queue.register('*', async (job) => {
      ran.push(job.name);
      await new Promise((resolve) => setTimeout(resolve, 30));
    });
  }
  for (const name of ['a', 'b', 'c', 'd', 'e', 'f']) await queues[0].add(name, {});
  queues.forEach((queue) => queue.start());
  await until(async () => (await queues[0].getStats()).completed === 6);
  queues.forEach((queue) => queue.stop());
  expect([...ran].sort()).toEqual(['a', 'b', 'c', 'd', 'e', 'f']);
});

it('tries a failed job again, up to maxAttempts', async () => {
  const queue = queueOn();
  let tries = 0;
  queue.register('*', async () => { tries++; throw new Error('no'); });
  const { id } = await queue.add('a', {}, { maxAttempts: 2 });
  queue.start();
  await until(async () => (await queue.get(id))?.status === 'failed');
  queue.stop();
  expect(tries).toBe(2);
  expect(await queue.get(id)).toMatchObject({ attempts: 2, error: 'no' });
  expect(await queue.retry(id)).toBe(true);
  expect(await queue.get(id)).toMatchObject({ status: 'pending', attempts: 0 });
});

it('takes over a job whose program ended', async () => {
  const queue = queueOn();
  queue.register('*', async () => 'done');
  const { id } = await queue.add('a', {});
  const longAgo = new Date(Date.now() - 120_000);
  await createFileJobStorage(file).update(id, { status: 'running', attempts: 1, startedAt: longAgo, aliveAt: longAgo });
  queue.start();
  await until(async () => (await queue.get(id))?.status === 'completed');
  queue.stop();
  expect(await queue.get(id)).toMatchObject({ status: 'completed', attempts: 2, result: 'done' });
});

it('cancels a job that runs', async () => {
  const queue = queueOn();
  let stopped = false;
  queue.register('*', (_job, { signal }) => new Promise((resolve) => signal.addEventListener('abort', () => { stopped = true; resolve('late'); })));
  const { id } = await queue.add('a', {});
  queue.start();
  await until(async () => (await queue.get(id))?.status === 'running');
  expect(await queue.cancel(id)).toBe(true);
  await until(() => stopped);
  await until(() => queue.isIdle());
  queue.stop();
  expect(await queue.get(id)).toMatchObject({ status: 'cancelled' });
  expect((await queue.get(id))!.result).toBeUndefined();
});

it('jobs start --once works through the saved jobs', async () => {
  const server = await startModelServer(() => ({ text: 'Done.' }));
  Object.assign(process.env, { OPENAI_API_KEY: 'dummy', OPENAI_BASE_URL: server.url });
  try {
    await runCli('jobs', 'add', 'one', 'Write a poem');
    await runCli('jobs', 'add', 'two', 'Write a song', '--priority', 'high');
    const { code, out } = await runCli('jobs', 'start', '--once');
    expect({ code, out }).toMatchObject({ code: 0, out: expect.stringMatching(/two[\s\S]*one/) });
    expect((await runCli('jobs', 'stats', '--json')).json.stats).toMatchObject({ completed: 2, pending: 0 });
    expect((await runCli('jobs', 'add', 'x', 'y', '--priority', 'soon')).code).toBe(2);
    expect((await runCli('jobs', 'cleanup', '--days', 'abc')).code).toBe(2);
  } finally {
    await server.close();
  }
});

it('a task that fails uses up maxRuns too', async () => {
  const scheduler = createScheduler();
  let runs = 0;
  const said = jest.spyOn(console, 'error').mockImplementation(() => undefined);
  scheduler.add({ name: 'a', interval: 1, maxRuns: 2, task: async () => { runs++; throw new Error('no'); }, onError: () => { throw new Error('handler'); } } as any);
  scheduler.start();
  await new Promise((resolve) => setTimeout(resolve, 100));
  scheduler.stop();
  said.mockRestore();
  expect(runs).toBe(2);
});

it('is not idle while a job waits whose program ended', async () => {
  const queue = queueOn();
  queue.register('*', async () => 'done');
  const { id } = await queue.add('a', {});
  const longAgo = new Date(Date.now() - 120_000);
  await createFileJobStorage(file).update(id, { status: 'running', attempts: 1, startedAt: longAgo, aliveAt: longAgo });
  expect(await queue.isIdle()).toBe(false);
  queue.start();
  await until(() => queue.isIdle());
  expect(await queue.get(id)).toMatchObject({ status: 'completed' });
});

it('leaves a job alone that another queue has taken over', async () => {
  const ends: Array<(result: string) => void> = [];
  const progress: Array<(value: number) => Promise<void>> = [];
  const [first, second] = [queueOn(), queueOn()];
  for (const queue of [first, second]) {
    queue.register('*', (_job, { updateProgress }) => {
      progress.push(updateProgress);
      return new Promise((resolve) => ends.push(resolve));
    });
  }
  const { id } = await first.add('a', {});
  first.start();
  await until(() => ends.length === 1);
  await createFileJobStorage(file).update(id, { aliveAt: new Date(Date.now() - 120_000) }); // the first program slept
  second.start();
  await until(() => ends.length === 2);
  await progress[0](90);
  ends[0]('late');
  await until(() => first.isIdle());
  expect(await second.get(id)).toMatchObject({ status: 'running', attempts: 2 });
  expect((await second.get(id))!.progress).toBeUndefined();
  ends[1]('done');
  await until(() => second.isIdle());
  expect(await second.get(id)).toMatchObject({ status: 'completed', attempts: 2, result: 'done' });
});
