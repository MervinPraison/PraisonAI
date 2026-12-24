import '../../helpers/http-model-server';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { nextCronTime } from '../../../src/cli/features/cron';
import { createScheduler } from '../../../src/cli/features/scheduler';
import { startModelServer } from '../../helpers/http-model-server';
import { runCli } from '../../helpers/run-cli';

/** The first four runs after 2026-01-15T10:07:30Z, as cron-parser 5.12.0 and croniter 8.0.1 both give them. */
const REFERENCE: Array<[string, string, string[]]> = [
  ['* * * * *', 'UTC', ['2026-01-15T10:08', '2026-01-15T10:09', '2026-01-15T10:10', '2026-01-15T10:11']],
  ['*/5 * * * *', 'UTC', ['2026-01-15T10:10', '2026-01-15T10:15', '2026-01-15T10:20', '2026-01-15T10:25']],
  ['0 * * * *', 'UTC', ['2026-01-15T11:00', '2026-01-15T12:00', '2026-01-15T13:00', '2026-01-15T14:00']],
  ['0 0 * * *', 'UTC', ['2026-01-16T00:00', '2026-01-17T00:00', '2026-01-18T00:00', '2026-01-19T00:00']],
  ['0 0 * * 0', 'UTC', ['2026-01-18T00:00', '2026-01-25T00:00', '2026-02-01T00:00', '2026-02-08T00:00']],
  ['0 0 1 * *', 'UTC', ['2026-02-01T00:00', '2026-03-01T00:00', '2026-04-01T00:00', '2026-05-01T00:00']],
  ['0 9 * * 1-5', 'UTC', ['2026-01-16T09:00', '2026-01-19T09:00', '2026-01-20T09:00', '2026-01-21T09:00']],
  ['0 10 * * 0,6', 'UTC', ['2026-01-17T10:00', '2026-01-18T10:00', '2026-01-24T10:00', '2026-01-25T10:00']],
  ['10-40/10 * * * *', 'UTC', ['2026-01-15T10:10', '2026-01-15T10:20', '2026-01-15T10:30', '2026-01-15T10:40']],
  ['0,15,30-35 8 * * *', 'UTC', ['2026-01-16T08:00', '2026-01-16T08:15', '2026-01-16T08:30', '2026-01-16T08:31']],
  ['5/20 * * * *', 'UTC', ['2026-01-15T10:25', '2026-01-15T10:45', '2026-01-15T11:05', '2026-01-15T11:25']],
  ['0 9-17/2 * * MON-FRI', 'UTC', ['2026-01-15T11:00', '2026-01-15T13:00', '2026-01-15T15:00', '2026-01-15T17:00']],
  ['0 0 * jan,JUL 1', 'UTC', ['2026-01-19T00:00', '2026-01-26T00:00', '2026-07-06T00:00', '2026-07-13T00:00']],
  ['0 0 * * 7', 'UTC', ['2026-01-18T00:00', '2026-01-25T00:00', '2026-02-01T00:00', '2026-02-08T00:00']],
  ['0 0 13 * 5', 'UTC', ['2026-01-16T00:00', '2026-01-23T00:00', '2026-01-30T00:00', '2026-02-06T00:00']],
  ['0 0 */10 * *', 'UTC', ['2026-01-21T00:00', '2026-01-31T00:00', '2026-02-01T00:00', '2026-02-11T00:00']],
  ['30 4 1,15 * 5', 'UTC', ['2026-01-16T04:30', '2026-01-23T04:30', '2026-01-30T04:30', '2026-02-01T04:30']],
  ['0 0 29 2 *', 'UTC', ['2028-02-29T00:00', '2032-02-29T00:00', '2036-02-29T00:00', '2040-02-29T00:00']],
  ['0 0 31 * *', 'UTC', ['2026-01-31T00:00', '2026-03-31T00:00', '2026-05-31T00:00', '2026-07-31T00:00']],
  ['59 23 31 12 *', 'UTC', ['2026-12-31T23:59', '2027-12-31T23:59', '2028-12-31T23:59', '2029-12-31T23:59']],
  ['0 0 * * 5-7', 'UTC', ['2026-01-16T00:00', '2026-01-17T00:00', '2026-01-18T00:00', '2026-01-23T00:00']],
  ['0 9 * * *', 'America/New_York', ['2026-01-15T14:00', '2026-01-16T14:00', '2026-01-17T14:00', '2026-01-18T14:00']],
  ['30 18 * * 1', 'Asia/Kolkata', ['2026-01-19T13:00', '2026-01-26T13:00', '2026-02-02T13:00', '2026-02-09T13:00']],
  ['0 8 1 * *', 'Australia/Sydney', ['2026-01-31T21:00', '2026-02-28T21:00', '2026-03-31T21:00', '2026-04-30T22:00']],
  ['15 6 * * *', 'Europe/London', ['2026-01-16T06:15', '2026-01-17T06:15', '2026-01-18T06:15', '2026-01-19T06:15']],
  ['0 0 * 6 *', 'Pacific/Auckland', ['2026-05-31T12:00', '2026-06-01T12:00', '2026-06-02T12:00', '2026-06-03T12:00']],
  ['0 */6 * * *', 'Asia/Tokyo', ['2026-01-15T15:00', '2026-01-15T21:00', '2026-01-16T03:00', '2026-01-16T09:00']],
  ['30 1 28-31 3 *', 'Europe/Berlin', ['2026-03-28T00:30', '2026-03-29T00:30', '2026-03-29T23:30', '2026-03-30T23:30']],
];

const runs = (cron: string, zone: string, from: string, count: number): string[] => {
  let time = new Date(from);
  return Array.from({ length: count }, () => (time = nextCronTime(cron, time, zone)).toISOString().slice(0, 16));
};

describe('cron expressions', () => {
  it.each(REFERENCE)('%s in %s', (cron, zone, expected) => {
    expect(runs(cron, zone, '2026-01-15T10:07:30Z', 4)).toEqual(expected);
  });

  // Checked against croniter, which the Python scheduler uses.
  it.each([
    ['30 2 * * *', '2026-03-07T12:00:00Z', ['2026-03-08T07:00', '2026-03-09T06:30']], // 02:30 does not exist
    ['*/30 * * * *', '2026-03-08T06:20:00Z', ['2026-03-08T06:30', '2026-03-08T07:00']],
    ['*/30 * * * *', '2026-11-01T05:20:00Z', ['2026-11-01T05:30', '2026-11-01T06:00']], // 01:00 comes twice
  ])('%s when the clocks change', (cron, from, expected) => {
    expect(runs(cron, 'America/New_York', from, 2)).toEqual(expected);
  });

  it.each(['', '* * * *', '60 * * * *', '* 24 * * *', '* * 0 * *', '* * * 13 *', '* * * * 8', '*/0 * * * *', '5-1 * * * *', 'a * * * *', '1,,2 * * * *', '0 0 30 2 *'])(
    'refuses %j', (cron) => expect(() => nextCronTime(cron)).toThrow(/Invalid cron expression/));

  it('refuses an unknown time zone', () => {
    expect(() => nextCronTime('* * * * *', new Date(), 'Mars/Base')).toThrow(/Unknown time zone: Mars\/Base/);
  });

  it('a Scheduler takes a time zone', () => {
    const scheduler = createScheduler();
    const id = scheduler.add({ name: 'x', cron: '0 9 * * *', timezone: 'Asia/Tokyo', task: async () => undefined });
    expect(scheduler.getTask(id)!.nextRun!.toISOString()).toMatch(/T00:00:00\.000Z$/);
  });
});

describe('praisonai-ts scheduler', () => {
  const saved = { ...process.env };
  let home: string;
  beforeEach(() => {
    home = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-cli-'));
    process.env.PRAISONAI_HOME = home;
  });
  afterEach(() => {
    jest.restoreAllMocks();
    process.env = { ...saved };
    fs.rmSync(home, { recursive: true, force: true });
  });
  const tasks = async () => (await runCli('scheduler', 'list', '--json')).json.tasks;

  it('keeps schedules until they are removed', async () => {
    expect((await runCli('scheduler', 'create', 'news', 'Tell the news', '--cron', '0 9 * * mon', '--timezone', 'Asia/Tokyo')).code).toBe(0);
    expect(await tasks()).toEqual([expect.objectContaining({
      name: 'news', prompt: 'Tell the news', cron: '0 9 * * mon', timezone: 'Asia/Tokyo', enabled: true,
      nextRun: expect.stringMatching(/T00:00:00\.000Z$/),
    })]);
    expect((await runCli('scheduler', 'create', 'news', '--interval', '5')).err).toMatch(/exists/);
    expect((await runCli('scheduler', 'disable', 'news')).code).toBe(0);
    expect((await tasks())[0]).toMatchObject({ enabled: false });
    expect((await runCli('scheduler', 'enable', 'news')).code).toBe(0);
    expect((await tasks())[0]).toMatchObject({ enabled: true });
    expect((await runCli('scheduler', 'remove', 'news')).code).toBe(0);
    expect(await tasks()).toEqual([]);
  });

  it.each([
    [['create', 'x', '--cron', '61 * * * *'], /not a minute/],
    [['create', 'x', '--cron', '* * * * *', '--timezone', 'Nowhere'], /Unknown time zone/],
    [['create', 'x', '--interval', 'soon'], /number of seconds/],
    [['create', 'x'], /either --cron or --interval/],
    [['enable', 'x'], /not found/],
    [['disable', 'x'], /not found/],
    [['remove', 'x'], /not found/],
    [['run', 'x'], /not found/],
  ])('%j fails and saves nothing', async (args, reason) => {
    const result = await runCli('scheduler', ...args);
    expect(result.code).toBe(1);
    expect(result.err + result.out).toMatch(reason);
    expect(await tasks()).toEqual([]);
  });

  it('start runs what is due with a model, once, also when it was due while nothing ran', async () => {
    const server = await startModelServer([{ text: 'the news' }, { text: 'again' }]);
    process.env.OPENAI_API_KEY = 'dummy';
    process.env.OPENAI_BASE_URL = server.url;
    try {
      await runCli('scheduler', 'create', 'news', 'Tell the news', '--interval', '3600');
      expect((await runCli('scheduler', 'start', '--once')).out).toBe('');
      const now = Date.now();
      jest.spyOn(Date, 'now').mockReturnValue(now + 5 * 3600_000);
      expect((await runCli('scheduler', 'start', '--once')).out).toMatch(/news\nthe news/);
      expect((await runCli('scheduler', 'start', '--once')).out).toBe('');
      expect(server.requests).toHaveLength(1);
      expect(server.requests[0].body.messages.at(-1)).toMatchObject({ role: 'user', content: 'Tell the news' });
      expect((await runCli('scheduler', 'run', 'news')).out).toBe('again\n');
      expect((await tasks())[0].runCount).toBe(2);
    } finally {
      await server.close();
    }
  });
});
