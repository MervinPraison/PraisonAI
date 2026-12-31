import '../../helpers/http-model-server';
import fs from 'fs';
import os from 'os';
import path from 'path';
import {
  AgentScheduler, FileScheduleStore, ScheduleLoop, parseSchedule, parse_schedule, scheduleAdd, scheduleList, scheduleTools, setDefaultStore,
} from '../../../src/scheduler';
import { Agent } from '../../../src/agent/simple';
import { until } from '../../helpers/wait';
import { startModelServer } from '../../helpers/http-model-server';
import { reportUnhandledRejections } from '../../helpers/unhandled-rejections';

const NY = 'America/New_York';
let dir: string;
let file: string;

beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-schedule-'));
  file = path.join(dir, 'schedules.json');
});
afterEach(() => {
  jest.useRealTimers();
  setDefaultStore(undefined);
  fs.rmSync(dir, { recursive: true, force: true });
});

describe('parseSchedule', () => {
  // What praisonaiagents.scheduler.parser.parse_schedule gives for the same text.
  it.each([
    ['hourly', { interval: 3600 }],
    ['daily', { interval: 86400 }],
    ['weekly', { interval: 604800 }],
    ['*/30m', { interval: 1800 }],
    ['2 hours', { interval: 7200 }],
    ['every 5 minutes', { interval: 300 }],
    ['every hour', { interval: 3600 }],
    ['3600', { interval: 3600 }],
    ['every day at 9am', { cron: '0 9 * * *' }],
    ['daily at 17:00', { cron: '0 17 * * *' }],
    ['weekdays at 9am', { cron: '0 9 * * 1-5' }],
    ['weekends 10am', { cron: '0 10 * * 0,6' }],
    ['every monday 9am', { cron: '0 9 * * 1' }],
    ['mon,wed 17:30', { cron: '30 17 * * 1,3' }],
    ['every friday at 5 pm', { cron: '0 17 * * 5' }],
    ['cron:0 7 * * *', { cron: '0 7 * * *' }],
    ['at:2026-03-01T09:00:00', { at: '2026-03-01T14:00:00.000Z' }],
    ['at:2026-03-01T09:00:00Z', { at: '2026-03-01T09:00:00.000Z' }],
    ['at:2026-03-01T09:00:00+05:30', { at: '2026-03-01T03:30:00.000Z' }],
  ])('%s', (text, expected) => {
    expect(parseSchedule(text, NY)).toEqual({ ...expected, timezone: NY });
    expect(parse_schedule(text, NY)).toEqual({ ...expected, timezone: NY });
  });

  it('keeps fractional seconds in an at: time', () => {
    expect(parseSchedule('at:2026-03-01T09:00:00.500Z', NY)).toMatchObject({ at: '2026-03-01T09:00:00.500Z' });
    expect(parseSchedule('at:2026-03-01T09:00:00.5Z', NY)).toMatchObject({ at: '2026-03-01T09:00:00.500Z' });
    expect(parseSchedule('at:2026-03-01T09:00:00.999+05:30', NY)).toMatchObject({ at: '2026-03-01T03:30:00.999Z' });
    // No offset: 09:00 in New York is 14:00 UTC on 1 March, fraction included.
    expect(parseSchedule('at:2026-03-01T09:00:00.250', NY)).toMatchObject({ at: '2026-03-01T14:00:00.250Z' });
    // More than three digits are truncated to milliseconds, not rounded.
    expect(parseSchedule('at:2026-03-01T09:00:00.1239Z', NY)).toMatchObject({ at: '2026-03-01T09:00:00.123Z' });
    expect(parseSchedule('at:2026-03-01T09:00:00Z', NY)).toMatchObject({ at: '2026-03-01T09:00:00.000Z' });
  });

  it('reads clock times and waits from now', () => {
    jest.useFakeTimers({ now: new Date('2026-12-24T23:22:32Z') });
    expect(parseSchedule('at 9am', NY)).toMatchObject({ at: '2026-12-25T14:00:00.000Z' });
    expect(parseSchedule('9:30pm', NY)).toMatchObject({ at: '2026-12-25T02:30:00.000Z' });
    expect(parseSchedule('in 2 mins', NY)).toMatchObject({ at: '2026-12-24T23:24:32.000Z' });
  });

  it.each(['every 0 minutes', 'cron:61 * * * *', 'at:2026-02-30T09:00:00', 'tomorrow', '13pm', 'monday', 'at 25:00', ''])('refuses "%s"', (text) => {
    expect(() => parseSchedule(text, NY)).toThrow();
  });
  it('refuses a time zone that does not exist', () => {
    expect(() => parseSchedule('at 9am', 'Mars/Base')).toThrow(/Mars\/Base/);
  });
});

describe('FileScheduleStore', () => {
  it('gives a due job to one of many programs', async () => {
    const stores = Array.from({ length: 5 }, () => new FileScheduleStore(file));
    await stores[0].add({ name: 'a', prompt: 'x', interval: 1 });
    const later = Date.now() + 1500;
    const claimed = await Promise.all(stores.map((store) => store.claimDue(later)));
    expect(claimed.flat()).toHaveLength(1);
    expect(await stores[4].list()).toMatchObject([{ name: 'a', runCount: 1 }]);
  });

  it('removes a job after its last run, and keeps it when that run failed', async () => {
    const store = new FileScheduleStore(file);
    await store.add({ name: 'once', prompt: 'x', at: new Date(Date.now() - 1000).toISOString() });
    await store.add({ name: 'twice', prompt: 'x', interval: 1, maxRuns: 2 });
    await store.add({ name: 'broken', prompt: 'x', interval: 1, maxRuns: 1 });
    await store.add({ name: 'over', prompt: 'x', interval: 1, until: new Date(Date.now() - 1).toISOString() });
    for (const at of [1500, 3000, 4500]) {
      for (const job of await store.claimDue(Date.now() + at)) {
        await store.finish(job, job.name === 'broken' ? 'no network' : undefined);
      }
    }
    expect(await store.list()).toMatchObject([{ name: 'broken', enabled: false, lastError: 'no network', runCount: 1 }]);
    expect(await store.setEnabled('broken', true)).toMatchObject({ enabled: true });
    expect(await store.claimDue(Date.now() + 9000)).toHaveLength(1);
  });

  it('refuses what cannot run', async () => {
    const store = new FileScheduleStore(file);
    await expect(store.add({ name: 'a', prompt: 'x' })).rejects.toThrow(/interval, cron and at/);
    await expect(store.add({ name: 'a', prompt: 'x', cron: '99 * * * *' })).rejects.toThrow(/99/);
    await expect(store.add({ name: 'a', prompt: 'x', interval: 1, maxRuns: 0 })).rejects.toThrow(/maxRuns/);
    await store.add({ name: 'a', prompt: 'x', interval: 1 });
    await expect(store.add({ name: 'a', prompt: 'x', interval: 1 })).rejects.toThrow(/exists/);
  });
});

describe('ScheduleLoop', () => {
  it('runs due jobs, keeps going after a failure, and stops', async () => {
    const store = new FileScheduleStore(file);
    const past = new Date(Date.now() - 1000).toISOString();
    await store.add({ name: 'good', prompt: 'hello', at: past });
    await store.add({ name: 'bad', prompt: 'boom', at: past });
    const seen: string[] = [];
    const errors: string[] = [];
    const loop = new ScheduleLoop({
      store, tickSeconds: 0.01,
      onTrigger: (job) => { seen.push(job.prompt); if (job.name === 'bad') throw new Error('no'); },
      onError: (error, job) => errors.push(`${job?.name}: ${error.message}`),
    });
    loop.start();
    await until(async () => (await store.list()).every((job) => job.lastError === 'no') && errors.length > 0);
    await store.add({ name: 'late', prompt: 'later', at: past });
    await until(() => seen.includes('later'));
    loop.stop();
    expect(loop.isRunning).toBe(false);
    expect(seen).toEqual(['hello', 'boom', 'later']);
    expect(errors).toEqual(['bad: no']);
  });
});

describe('schedule tools', () => {
  it('let an agent save a schedule that the loop then runs', async () => {
    const store = new FileScheduleStore(file);
    const server = await startModelServer([
      { tools: [{ name: 'schedule_add', args: { name: 'tea', schedule: 'in 1 seconds', message: 'Drink tea' } }] },
      { text: 'Saved.' },
    ]);
    try {
      const agent = new Agent({
        instructions: 'x', llm: 'gpt-6-luna', apiKey: 'test', baseURL: server.url, verbose: false,
        tools: Object.values(scheduleTools({ store })),
      } as any);
      expect(await agent.start('Remind me to drink tea')).toBe('Saved.');
      expect(server.requests[0].toolNames).toEqual(expect.arrayContaining(['schedule_add', 'schedule_list', 'schedule_remove', 'schedule_pause', 'schedule_resume']));
      expect(server.requests[1].toolMessages[0].content).toMatch(/'tea' added/);
      expect(await store.claimDue(Date.now() + 1100)).toMatchObject([{ name: 'tea', prompt: 'Drink tea' }]);
    } finally {
      await server.close();
    }
  });

  it('use the default store, and tell the model what is wrong', async () => {
    setDefaultStore(new FileScheduleStore(file));
    expect(await scheduleAdd.execute({ name: 'a', schedule: 'sometimes', message: 'x' })).toMatch(/Error adding schedule: .*sometimes/);
    expect(await scheduleAdd.execute({ name: 'a', schedule: 'hourly', message: 'x' })).toMatch(/added/);
    expect(await scheduleList.execute({})).toMatch(/a/);
    expect(await new FileScheduleStore(file).list()).toHaveLength(1);
  });
});

describe('AgentScheduler', () => {
  it('runs the agent now and again, and counts', async () => {
    const results: string[] = [];
    const scheduler = new AgentScheduler({ agent: { start: async (task: string) => `did ${task}` }, task: 'news', onSuccess: (result) => results.push(result) });
    expect(scheduler.start({ scheduleExpr: 'hourly', runImmediately: true })).toBe(true);
    expect(scheduler.start('hourly')).toBe(false);
    await until(() => results.length === 1);
    expect(scheduler.getStats()).toMatchObject({ isRunning: true, totalExecutions: 1, successfulExecutions: 1, successRate: 100, remainingBudget: 1 });
    expect(scheduler.getStats().nextExecutionAt!.getTime()).toBeGreaterThan(Date.now() + 3_590_000);
    scheduler.stop();
    expect(scheduler.isRunning).toBe(false);
    expect(() => scheduler.start('sometimes')).toThrow(/sometimes/);
  });

  it('gives up on a slow agent, and stops at the cost limit', async () => {
    const failed: string[] = [];
    const slow = new AgentScheduler({ agent: { start: () => new Promise(() => undefined) }, task: 'x', timeout: 0.05, onFailure: (error) => failed.push(error.message) });
    slow.start({ scheduleExpr: 'hourly', runImmediately: true, maxRetries: 1 });
    await until(() => failed.length);
    slow.stop();
    expect(failed[0]).toMatch(/0\.05/);

    const said = jest.spyOn(console, 'error').mockImplementation(() => undefined);
    const agent = { totalCost: 0, start: async () => { agent.totalCost += 2; } };
    jest.useFakeTimers();
    const dear = new AgentScheduler({ agent, task: 'x', maxCost: 1 });
    dear.start({ scheduleExpr: 'every 5 minutes', runImmediately: true });
    await jest.advanceTimersByTimeAsync(301_000);
    expect(dear.getStats()).toMatchObject({ isRunning: false, totalExecutions: 1, totalCost: 2, remainingBudget: 0 });
    expect(said).toHaveBeenCalledWith(expect.stringMatching(/limit is 1/));
    said.mockRestore();
  });
});

describe('callbacks that fail', () => {
  let logged: jest.SpyInstance;
  beforeEach(() => { logged = jest.spyOn(console, 'error').mockImplementation(() => undefined); });
  afterEach(() => { logged.mockRestore(); });

  it.each([
    ['throws', () => { throw new Error('mail is down'); }],
    ['rejects', async () => { throw new Error('mail is down'); }],
  ])('ScheduleLoop finishes a job whose onError %s', async (_how, onError) => {
    const store = new FileScheduleStore(file);
    await store.add({ name: 'bad', prompt: 'x', at: new Date(Date.now() - 1000).toISOString() });
    const loop = new ScheduleLoop({ store, tickSeconds: 100, onTrigger: () => { throw new Error('no'); }, onError });
    loop.start();
    await until(async () => (await store.list())[0].lastError === 'no');
    loop.stop();
    await reportUnhandledRejections();
    expect(logged.mock.calls.flat().map(String).join('\n')).toContain('mail is down');
  });

  it('fireDue() resolves although onError throws, and the job has the reason', async () => {
    const store = new FileScheduleStore(file);
    await store.add({ name: 'bad', prompt: 'x', at: new Date(Date.now() - 1000).toISOString() });
    const onError = () => { throw new Error('mail is down'); };
    await new ScheduleLoop({ store, onTrigger: () => { throw new Error('no'); }, onError }).fireDue();
    expect((await store.list())[0].lastError).toBe('no');
  });

  it('AgentScheduler goes on when an async onSuccess or onFailure rejects', async () => {
    const callback = jest.fn(async () => { throw new Error('mail is down'); });
    const good = new AgentScheduler({ agent: { start: async () => 'ok' }, task: 'x', onSuccess: callback });
    const bad = new AgentScheduler({ agent: { start: async () => { throw new Error('no'); } }, task: 'x', onFailure: callback });
    for (const scheduler of [good, bad]) scheduler.start({ scheduleExpr: 'hourly', runImmediately: true, maxRetries: 1 });
    await until(() => callback.mock.calls.length === 2);
    await reportUnhandledRejections();
    expect(logged.mock.calls.flat().map(String).join('\n')).toContain('mail is down');
    for (const scheduler of [good, bad]) {
      expect(scheduler.isRunning).toBe(true);
      scheduler.stop();
    }
  });
});
