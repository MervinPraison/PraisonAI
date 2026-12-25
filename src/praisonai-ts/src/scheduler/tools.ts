/**
 * Tools with which an agent keeps schedules for its user.
 *
 * The jobs are saved. `ScheduleLoop` or `praisonai-ts scheduler start` runs them.
 */
import { createTool } from '../tools/base';
import { parseSchedule, parseTime } from './parse';
import { getDefaultStore, type ScheduleJob, type ScheduleStore } from './store';

export interface ScheduleToolsOptions {
  /** Default: the file that `ScheduleLoop` and the CLI use. Give each user a store of their own. */
  store?: ScheduleStore;
}

const nameOnly = (description: string) => ({
  type: 'object',
  properties: { name: { type: 'string', description } },
  required: ['name'],
});

const when = ({ interval, cron, at, timezone }: ScheduleJob) =>
  (at ? `at ${at}` : cron ? `cron ${cron}` : `every ${interval}s`) + (timezone ? ` (${timezone})` : '');

/** `schedule_add`, `schedule_list`, `schedule_remove`, `schedule_pause` and `schedule_resume`, on one store. */
export function scheduleTools(options: ScheduleToolsOptions = {}) {
  const store = () => options.store ?? getDefaultStore();

  const add = createTool({
    name: 'schedule_add',
    description: 'Save a job that runs on a schedule: a reminder, a report, a regular check.',
    parameters: {
      type: 'object',
      properties: {
        name: { type: 'string', description: 'A short name for this schedule, such as "morning-email-check"' },
        schedule: {
          type: 'string',
          description: 'When to run: "hourly", "daily", "every 5 minutes", "in 20 minutes", "at 9am", "every day at 9am", '
            + '"weekdays at 9am", "every monday 9am", "cron:0 7 * * *" or "at:2026-03-01T09:00:00"',
        },
        message: { type: 'string', description: 'The task or reminder text to act on when it runs' },
        tz: { type: 'string', description: 'IANA time zone of the clock times, such as America/New_York' },
        maxRuns: { type: 'integer', description: 'Run at most this many times, then remove the job' },
        until: { type: 'string', description: 'ISO 8601 time after which the job no longer runs' },
      },
      required: ['name', 'schedule', 'message'],
    },
    execute: async ({ name, schedule, message, tz, maxRuns, until }: Record<string, any>) => {
      try {
        const job = await store().add({
          name, prompt: message || name, ...parseSchedule(String(schedule), tz || undefined),
          ...(maxRuns ? { maxRuns } : {}),
          ...(until ? { until: parseTime(until, tz || undefined).toISOString() } : {}),
        });
        return `Schedule '${name}' added (id: ${job.id}, ${when(job)}).`;
      } catch (error) {
        return `Error adding schedule: ${(error as Error).message}`;
      }
    },
  });

  const list = createTool({
    name: 'schedule_list',
    description: 'List the saved schedules.',
    parameters: { type: 'object', properties: {} },
    execute: async () => {
      const jobs = await store().list();
      if (jobs.length === 0) return 'No schedules found. Use schedule_add to create one.';
      return [`Found ${jobs.length} schedule(s):`, ...jobs.map((job) =>
        `- ${job.name} (id: ${job.id}) [${job.enabled ? 'enabled' : 'disabled'}] ${when(job)}: "${job.prompt}"`)].join('\n');
    },
  });

  const remove = createTool({
    name: 'schedule_remove',
    description: 'Remove a saved schedule.',
    parameters: nameOnly('The name of the schedule to remove'),
    execute: async ({ name }: Record<string, any>) =>
      (await store().remove(name)) ? `Schedule '${name}' removed.` : `Schedule '${name}' not found.`,
  });

  const toggle = (enabled: boolean) => createTool({
    name: enabled ? 'schedule_resume' : 'schedule_pause',
    description: enabled ? 'Let a paused schedule run again.' : 'Stop a schedule from running, without removing it.',
    parameters: nameOnly(`The name of the schedule to ${enabled ? 'resume' : 'pause'}`),
    execute: async ({ name }: Record<string, any>) =>
      (await store().setEnabled(name, enabled)) ? `Schedule '${name}' ${enabled ? 'resumed' : 'paused'}.` : `Schedule '${name}' not found.`,
  });

  return { scheduleAdd: add, scheduleList: list, scheduleRemove: remove, schedulePause: toggle(false), scheduleResume: toggle(true) };
}

export const { scheduleAdd, scheduleList, scheduleRemove, schedulePause, scheduleResume } = scheduleTools();
