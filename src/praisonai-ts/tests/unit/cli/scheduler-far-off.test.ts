import { afterEach, beforeEach, describe, expect, it, jest } from '@jest/globals';
import { createScheduler, Scheduler } from '../../../src/cli/features/scheduler';
import { Heartbeat } from '../../../src/agent/heartbeat';

const DAY = 24 * 60 * 60 * 1000;

describe('schedules further away than one timer can wait', () => {
  let scheduler: Scheduler;
  let task: jest.Mock<() => Promise<void>>;

  beforeEach(() => {
    jest.useFakeTimers({ now: new Date(2026, 0, 1, 12, 0, 0) });
    scheduler = createScheduler();
    task = jest.fn(async () => {});
  });
  afterEach(() => {
    scheduler.stop();
    jest.useRealTimers();
  });

  it('runs a 30-day job on day 30, then on day 60', async () => {
    scheduler.add({ name: 'monthly', interval: 30 * DAY, task });
    scheduler.start();
    await jest.advanceTimersByTimeAsync(29 * DAY);
    expect(task).toHaveBeenCalledTimes(0);
    await jest.advanceTimersByTimeAsync(DAY);
    expect(task).toHaveBeenCalledTimes(1);
    await jest.advanceTimersByTimeAsync(29 * DAY);
    expect(task).toHaveBeenCalledTimes(1);
    await jest.advanceTimersByTimeAsync(DAY);
    expect(task).toHaveBeenCalledTimes(2);
  });

  it('keeps to the date when a wait ends late, as after the computer slept', async () => {
    const id = scheduler.add({ name: 'monthly', interval: 30 * DAY, task });
    scheduler.start();
    const due = scheduler.getTask(id)!.nextRun!.getTime();
    jest.setSystemTime(Date.now() + 2 * DAY); // the clock went on, the timer did not
    await jest.advanceTimersByTimeAsync(due - Date.now() - 1000);
    expect(task).toHaveBeenCalledTimes(0);
    await jest.advanceTimersByTimeAsync(1000);
    expect(task).toHaveBeenCalledTimes(1);

    jest.setSystemTime(Date.now() + 40 * DAY); // past the next run
    await jest.advanceTimersByTimeAsync(25 * DAY);
    expect(task).toHaveBeenCalledTimes(2);
  });

  it('does not stretch a short interval when the clock is set back', async () => {
    scheduler.add({ name: 'often', interval: 1000, task });
    scheduler.start();
    jest.setSystemTime(Date.now() - DAY);
    await jest.advanceTimersByTimeAsync(1000);
    expect(task).toHaveBeenCalledTimes(1);
  });

  it('runs a cron job due months away once, on its date', async () => {
    const id = scheduler.add({ name: 'june', cron: '0 0 1 6 *', task });
    scheduler.start();
    const due = new Date(2026, 5, 1).getTime();
    expect(scheduler.getTask(id)?.nextRun?.getTime()).toBe(due);
    await jest.advanceTimersByTimeAsync(due - Date.now() - 1000);
    expect(task).toHaveBeenCalledTimes(0);
    await jest.advanceTimersByTimeAsync(2000);
    expect(task).toHaveBeenCalledTimes(1);
    await jest.advanceTimersByTimeAsync(60 * DAY);
    expect(task).toHaveBeenCalledTimes(1);
  });

  it('can still be stopped or disabled after the first wait', async () => {
    const id = scheduler.add({ name: 'monthly', interval: 30 * DAY, task });
    scheduler.start();
    await jest.advanceTimersByTimeAsync(26 * DAY);
    scheduler.disable(id);
    await jest.advanceTimersByTimeAsync(10 * DAY);
    expect(task).toHaveBeenCalledTimes(0);
    expect(jest.getTimerCount()).toBe(0);
    scheduler.enable(id);
    await jest.advanceTimersByTimeAsync(26 * DAY);
    scheduler.stop();
    await jest.advanceTimersByTimeAsync(10 * DAY);
    expect(task).toHaveBeenCalledTimes(0);
    expect(jest.getTimerCount()).toBe(0);
  });

  it('keeps one timer per job when it is enabled twice', async () => {
    const id = scheduler.add({ name: 'monthly', interval: 30 * DAY, task });
    scheduler.start();
    scheduler.enable(id);
    await jest.advanceTimersByTimeAsync(30 * DAY);
    expect(task).toHaveBeenCalledTimes(1);
  });

  it('keeps a 30-day heartbeat to 30 days', async () => {
    const start = jest.fn(async () => 'ok');
    const heartbeat = new Heartbeat({ name: 'a', start } as any, { schedule: String((30 * DAY) / 1000), onResult: () => {} });
    void heartbeat.start(false);
    await jest.advanceTimersByTimeAsync(29 * DAY);
    expect(start).toHaveBeenCalledTimes(1); // the first tick is immediate
    await jest.advanceTimersByTimeAsync(DAY);
    expect(start).toHaveBeenCalledTimes(2);
    heartbeat.stop();
    expect(jest.getTimerCount()).toBe(0);
  });
});
