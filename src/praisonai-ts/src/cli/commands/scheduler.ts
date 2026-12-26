/**
 * CLI command: scheduler
 * Agent task scheduling with cron-like patterns
 */

import { cronExpressions } from '../features/scheduler';
import { askAgent } from '../runtime/ask-agent';
import { ScheduleLoop } from '../../scheduler/loop';
import { parseSchedule, parseTime, type Schedule } from '../../scheduler/parse';
import { FileScheduleStore, nextRunTime, type ScheduleJob } from '../../scheduler/store';
import { fail } from '../output/errors';
import { printPlainHelp } from '../output/help';

export async function execute(args: string[], options: Record<string, unknown>): Promise<void> {
  const isJson = Boolean(options.output === 'json' || options.json);
  try {
    await runSubcommand(args, options, isJson);
  } catch (error) {
    fail((error as Error).message, isJson);
  }
}

async function runSubcommand(args: string[], options: Record<string, unknown>, isJson: boolean): Promise<void> {
  const subcommand = args[0] || 'help';

  switch (subcommand) {
    case 'create':
      await handleCreate(args.slice(1), options, isJson);
      break;
    case 'list':
      await handleList(isJson);
      break;
    case 'start':
      await handleStart(options, isJson);
      break;
    case 'run':
      await handleRun(args.slice(1), options, isJson);
      break;
    case 'remove':
      await handleRemove(args.slice(1), isJson);
      break;
    case 'enable':
      await setEnabled(args.slice(1), true, isJson);
      break;
    case 'disable':
      await setEnabled(args.slice(1), false, isJson);
      break;
    case 'patterns':
      await handlePatterns(isJson);
      break;
    case 'help':
    default:
      showHelp(isJson);
  }
}

const store = () => new FileScheduleStore();

const notFound = (idOrName: string | undefined) =>
  new Error(idOrName ? `Task ${idOrName} not found` : 'Task name or ID is required');

async function find(idOrName: string | undefined): Promise<ScheduleJob> {
  const job = (await store().list()).find(({ id, name }) => id === idOrName || name === idOrName);
  if (!job) throw notFound(idOrName);
  return job;
}

/** When to run, from `--schedule`, `--cron` or `--interval`. */
function readSchedule({ schedule, cron, interval, timezone }: Record<string, unknown>): Schedule {
  if ([schedule, cron, interval].filter((given) => given !== undefined).length !== 1) {
    throw new Error('Give either --cron or --interval, or a --schedule such as "every day at 9am"');
  }
  const zone = timezone === undefined ? undefined : String(timezone);
  if (schedule !== undefined) return parseSchedule(String(schedule), zone);
  if (cron !== undefined) return { cron: String(cron), ...(zone ? { timezone: zone } : {}) };
  if (!(Number(interval) >= 1)) throw new Error('--interval needs a number of seconds, 1 or more');
  return { interval: Number(interval) };
}

async function handleCreate(args: string[], options: Record<string, unknown>, isJson: boolean): Promise<void> {
  const name = args[0];
  if (!name) throw new Error('Task name is required: scheduler create <name> "<prompt>" --cron "0 9 * * *"');
  const when = readSchedule(options);
  const until = options.until === undefined ? undefined : parseTime(String(options.until), when.timezone).toISOString();
  const job = await store().add({
    name,
    prompt: args.slice(1).join(' ') || name,
    ...when,
    ...(options.maxRuns === undefined ? {} : { maxRuns: Number(options.maxRuns) }),
    ...(until ? { until } : {})
  });

  if (isJson) {
    console.log(JSON.stringify({
      success: true, ...describe(job), message: `Task '${name}' created with ID: ${job.id}`
    }, null, 2));
  } else {
    console.log(`✓ Task '${name}' saved`);
    console.log(`  ID: ${job.id}`);
    console.log(`  When: ${describeWhen(job)}`);
    console.log(`  Next run: ${nextRunTime(job).toISOString()}, while "praisonai-ts scheduler start" is running`);
  }
}

function describeWhen({ at, cron, interval, timezone, maxRuns, until }: ScheduleJob): string {
  const when = at ? `once, ${at}` : cron ? `${cron}${timezone ? ` (${timezone})` : ''}` : `every ${interval}s`;
  return `${when}${maxRuns ? `, at most ${maxRuns} times` : ''}${until ? `, until ${until}` : ''}`;
}

function describe(job: ScheduleJob) {
  const { since: _since, lastRun, ...shown } = job;
  let nextRun: string | undefined;
  try {
    nextRun = job.enabled ? nextRunTime(job).toISOString() : undefined;
  } catch (error) {
    shown.lastError = (error as Error).message; // edited by hand
  }
  return { ...shown, ...(lastRun ? { lastRun: new Date(lastRun).toISOString() } : {}), ...(nextRun ? { nextRun } : {}) };
}

async function handleList(isJson: boolean): Promise<void> {
  const jobs = await store().list();

  if (isJson) {
    console.log(JSON.stringify({ success: true, tasks: jobs.map(describe) }, null, 2));
  } else if (jobs.length === 0) {
    console.log('No scheduled tasks');
  } else {
    console.log('Scheduled Tasks:');
    for (const job of jobs) {
      const { lastError, nextRun } = describe(job);
      console.log(`  ${job.name} (${job.id})`);
      console.log(`    Prompt: ${job.prompt}`);
      console.log(`    When: ${describeWhen(job)}`);
      console.log(`    Enabled: ${job.enabled}`);
      console.log(`    Run count: ${job.runCount}`);
      if (lastError) console.log(`    Last error: ${lastError}`);
      if (nextRun) console.log(`    Next run: ${nextRun}`);
    }
  }
}

async function handleRun(args: string[], options: Record<string, unknown>, isJson: boolean): Promise<void> {
  const { id } = await find(args[0]);
  const job = await store().claim(id, Date.now());
  if (!job) throw notFound(args[0]);
  let result: string;
  try {
    result = await askAgent(job.prompt, options);
  } catch (error) {
    await store().finish(job, (error as Error).message);
    throw error;
  }
  await store().finish(job);
  if (isJson) console.log(JSON.stringify({ success: true, result }, null, 2));
  else console.log(result);
}

/** Run what is saved, also what is added or changed meanwhile, until the command is stopped. */
async function handleStart(options: Record<string, unknown>, isJson: boolean): Promise<void> {
  const loop = new ScheduleLoop({
    store: store(),
    tickSeconds: 1,
    onTrigger: async ({ name, prompt }) => {
      const time = new Date().toISOString();
      const result = await askAgent(prompt, options);
      console.log(isJson ? JSON.stringify({ success: true, name, time, result }) : `[${time}] ${name}\n${result}`);
    },
    onError: ({ message }, job) => {
      const time = new Date().toISOString();
      if (isJson) console.log(JSON.stringify({ success: false, name: job?.name, time, error: message }));
      else console.error(`[${time}] ${job?.name ?? 'scheduler'} failed: ${message}`);
      if (options.once) process.exitCode = 1;
    }
  });
  if (options.once) return loop.fireDue();
  if (!isJson) console.log(`Running ${(await store().list()).length} scheduled tasks. Press Ctrl+C to stop.`);
  loop.start();
}

async function handleRemove(args: string[], isJson: boolean): Promise<void> {
  const { id, name } = await find(args[0]);
  if (!(await store().remove(id))) throw notFound(args[0]);
  if (isJson) console.log(JSON.stringify({ success: true, id }));
  else console.log(`✓ Task ${name} removed`);
}

async function setEnabled(args: string[], enabled: boolean, isJson: boolean): Promise<void> {
  const job = args[0] ? await store().setEnabled(args[0], enabled) : undefined;
  if (!job) throw notFound(args[0]);
  if (isJson) console.log(JSON.stringify({ success: true, id: job.id, enabled }));
  else console.log(`✓ Task ${job.name} ${enabled ? 'enabled' : 'disabled'}`);
}

async function handlePatterns(isJson: boolean): Promise<void> {
  const patterns = {
    everyMinute: cronExpressions.everyMinute,
    every5Minutes: cronExpressions.every5Minutes,
    every15Minutes: cronExpressions.every15Minutes,
    everyHour: cronExpressions.everyHour,
    everyDay: cronExpressions.everyDay,
    everyWeek: cronExpressions.everyWeek,
    everyMonth: cronExpressions.everyMonth,
    weekdays: cronExpressions.weekdays,
    weekends: cronExpressions.weekends
  };

  if (isJson) {
    console.log(JSON.stringify({ success: true, patterns }, null, 2));
  } else {
    console.log('Common Cron Patterns:');
    for (const [name, pattern] of Object.entries(patterns)) {
      console.log(`  ${name}: ${pattern}`);
    }
  }
}

function showHelp(isJson: boolean): void {
  const help = {
    command: 'scheduler',
    description: 'Agent task scheduling with cron-like patterns',
    subcommands: {
      create: 'Create a scheduled task',
      list: 'List all scheduled tasks',
      start: 'Run the saved tasks when they are due, until Ctrl+C',
      run: 'Run a task immediately',
      remove: 'Remove a scheduled task',
      enable: 'Enable a task',
      disable: 'Disable a task',
      patterns: 'Show common cron patterns'
    },
    flags: {
      '--schedule': 'When to run, in words: "every day at 9am", "in 20 minutes", "*/30m", "at:2026-03-01T09:00:00"',
      '--cron': 'Cron expression (e.g., "*/5 * * * *")',
      '--timezone': 'Time zone of --cron, such as Europe/London (default: PRAISONAI_SCHEDULE_TIMEZONE, else this computer)',
      '--interval': 'Interval in seconds',
      '--max-runs': 'Remove the task after this many runs',
      '--until': 'ISO time from which the task no longer runs',
      '--once': 'With start: run what is due now, then end',
      '--model': 'With start and run: the model to use',
      '--json': 'Output in JSON format'
    },
    examples: [
      'praisonai-ts scheduler create news "Summarize the AI news" --cron "0 9 * * mon-fri" --timezone Europe/London',
      'praisonai-ts scheduler create tip "Give me a tip" --interval 3600',
      'praisonai-ts scheduler create call "Remind me to call Ann" --schedule "in 20 minutes"',
      'praisonai-ts scheduler start',
      'praisonai-ts scheduler list',
      'praisonai-ts scheduler run news',
      'praisonai-ts scheduler patterns'
    ]
  };

  printPlainHelp(isJson, help, 'Scheduler - Agent task scheduling', [
    { label: 'Subcommands:', entries: help.subcommands },
    { label: 'Flags:', entries: help.flags },
    { label: 'Examples:', items: help.examples }
  ]);
}
