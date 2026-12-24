/**
 * CLI command: scheduler
 * Agent task scheduling with cron-like patterns
 */

import { cronExpressions } from '../features/scheduler';
import { nextCronTime } from '../features/cron';
import { askAgent } from '../runtime/ask-agent';
import { cliPath, readJson, updateJson } from '../runtime/local-store';
import { randomUUID } from '../../utils/uuid';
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

interface Schedule {
  id: string;
  name: string;
  /** What the agent is asked to do. */
  prompt: string;
  cron?: string;
  timezone?: string;
  /** Seconds */
  interval?: number;
  enabled: boolean;
  /** Runs that were due before this time do not count: when it was created or enabled. */
  since: number;
  lastRun?: number;
  runCount: number;
  lastError?: string;
}

const file = () => cliPath('schedules.json');
const load = () => readJson<Schedule[]>(file(), []);
const change = <R>(edit: (schedules: Schedule[]) => R) => updateJson<Schedule[], R>(file(), [], edit);

/** When it runs next. A run that was missed is due at once, one time, as in Python. */
function nextRun({ cron, timezone, interval, since, lastRun }: Schedule): Date {
  const last = Math.max(since, lastRun ?? 0);
  return cron ? nextCronTime(cron, new Date(last), timezone) : new Date(last + interval! * 1000);
}

/** Report the problem and exit. */
function fail(message: string, isJson: boolean): never {
  if (isJson) console.log(JSON.stringify({ success: false, error: message }));
  else console.error(`Error: ${message}`);
  process.exit(1);
}

function find(schedules: Schedule[], idOrName: string | undefined): Schedule {
  if (!idOrName) throw new Error('Task name or ID is required');
  const schedule = schedules.find(({ id, name }) => id === idOrName || name === idOrName);
  if (!schedule) throw new Error(`Task ${idOrName} not found`);
  return schedule;
}

async function handleCreate(args: string[], options: Record<string, unknown>, isJson: boolean): Promise<void> {
  const name = args[0];
  if (!name) fail('Task name is required: scheduler create <name> "<prompt>" --cron "0 9 * * *"', isJson);
  const { cron, timezone } = options as { cron?: string; timezone?: string };
  const interval = options.interval === undefined ? undefined : Number(options.interval);
  if ((cron === undefined) === (interval === undefined)) fail('Give either --cron or --interval', isJson);
  if (interval !== undefined && !(interval >= 1)) fail('--interval needs a number of seconds, 1 or more', isJson);

  const schedule: Schedule = {
    id: `task_${randomUUID().slice(0, 8)}`,
    name,
    prompt: args.slice(1).join(' ') || name,
    ...(cron !== undefined ? { cron: String(cron), ...(timezone ? { timezone: String(timezone) } : {}) } : { interval }),
    enabled: true,
    since: Date.now(),
    runCount: 0
  };
  const next = nextRun(schedule); // refuses a wrong expression or time zone
  const added = await change((schedules) => !schedules.some((other) => other.name === name) && schedules.push(schedule) > 0);
  if (!added) fail(`A task named ${name} exists. Remove it first: scheduler remove ${name}`, isJson);

  if (isJson) {
    console.log(JSON.stringify({
      success: true, ...describe(schedule), message: `Task '${name}' created with ID: ${schedule.id}`
    }, null, 2));
  } else {
    console.log(`✓ Task '${name}' saved`);
    console.log(`  ID: ${schedule.id}`);
    if (cron) console.log(`  Cron: ${cron}${timezone ? ` (${timezone})` : ''}`);
    if (interval) console.log(`  Interval: ${interval}s`);
    console.log(`  Next run: ${next.toISOString()}, while "praisonai-ts scheduler start" is running`);
  }
}

function describe({ since: _since, lastRun, ...schedule }: Schedule) {
  return {
    ...schedule,
    ...(lastRun ? { lastRun: new Date(lastRun).toISOString() } : {}),
    ...(schedule.enabled ? { nextRun: nextRun({ since: _since, lastRun, ...schedule }).toISOString() } : {})
  };
}

async function handleList(isJson: boolean): Promise<void> {
  const tasks = load().map(describe);

  if (isJson) {
    console.log(JSON.stringify({ success: true, tasks }, null, 2));
  } else if (tasks.length === 0) {
    console.log('No scheduled tasks');
  } else {
    console.log('Scheduled Tasks:');
    for (const task of tasks) {
      console.log(`  ${task.name} (${task.id})`);
      console.log(`    Prompt: ${task.prompt}`);
      console.log(`    When: ${task.cron ? `${task.cron}${task.timezone ? ` (${task.timezone})` : ''}` : `every ${task.interval}s`}`);
      console.log(`    Enabled: ${task.enabled}`);
      console.log(`    Run count: ${task.runCount}`);
      if (task.lastError) console.log(`    Last error: ${task.lastError}`);
      if (task.nextRun) console.log(`    Next run: ${task.nextRun}`);
    }
  }
}

/** Ask the agent, and save how it went. */
async function runSchedule({ id, prompt }: Schedule, options: Record<string, unknown>): Promise<string> {
  let error: Error | undefined;
  try {
    return await askAgent(prompt, options);
  } catch (caught) {
    error = caught instanceof Error ? caught : new Error(String(caught));
    throw error;
  } finally {
    await change((schedules) => {
      const saved = schedules.find((schedule) => schedule.id === id);
      if (!saved) return;
      saved.lastError = error?.message;
      if (!error) saved.runCount++;
    });
  }
}

async function handleRun(args: string[], options: Record<string, unknown>, isJson: boolean): Promise<void> {
  const schedule = find(load(), args[0]);
  const startedAt = Date.now();
  const result = await runSchedule(schedule, options);
  await change((schedules) => {
    const saved = schedules.find(({ id }) => id === schedule.id);
    if (saved) saved.lastRun = Math.max(saved.lastRun ?? 0, startedAt);
  });
  if (isJson) console.log(JSON.stringify({ success: true, result }, null, 2));
  else console.log(result);
}

/** Take the runs that are due, so that a second `start` does not run them too. */
async function claimDue(now: number): Promise<Schedule[]> {
  const isDue = (schedule: Schedule) => schedule.enabled && nextRun(schedule).getTime() <= now;
  if (!load().some(isDue)) return [];
  return change((schedules) => schedules.filter(isDue).map((schedule) => {
    schedule.lastRun = now;
    return { ...schedule };
  }));
}

/** Run what is saved, also what is added or changed meanwhile, until the command is stopped. */
async function handleStart(options: Record<string, unknown>, isJson: boolean): Promise<void> {
  if (!options.once && !isJson) console.log(`Running ${load().length} scheduled tasks. Press Ctrl+C to stop.`);
  for (;;) {
    const due = await claimDue(Date.now());
    await Promise.all(due.map(async (schedule) => {
      const time = new Date().toISOString();
      try {
        const result = await runSchedule(schedule, options);
        console.log(isJson ? JSON.stringify({ success: true, name: schedule.name, time, result }) : `[${time}] ${schedule.name}\n${result}`);
      } catch (error) {
        const { message } = error as Error;
        if (isJson) console.log(JSON.stringify({ success: false, name: schedule.name, time, error: message }));
        else console.error(`[${time}] ${schedule.name} failed: ${message}`);
        if (options.once) process.exitCode = 1;
      }
    }));
    if (options.once) return;
    await new Promise((resolve) => setTimeout(resolve, 1000));
  }
}

async function handleRemove(args: string[], isJson: boolean): Promise<void> {
  const { id, name } = await change((schedules) => {
    const schedule = find(schedules, args[0]);
    schedules.splice(schedules.indexOf(schedule), 1);
    return schedule;
  });
  if (isJson) console.log(JSON.stringify({ success: true, id }));
  else console.log(`✓ Task ${name} removed`);
}

async function setEnabled(args: string[], enabled: boolean, isJson: boolean): Promise<void> {
  const { id, name } = await change((schedules) => {
    const schedule = find(schedules, args[0]);
    if (enabled && !schedule.enabled) schedule.since = Date.now();
    schedule.enabled = enabled;
    return schedule;
  });
  if (isJson) console.log(JSON.stringify({ success: true, id, enabled }));
  else console.log(`✓ Task ${name} ${enabled ? 'enabled' : 'disabled'}`);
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
      '--cron': 'Cron expression (e.g., "*/5 * * * *")',
      '--timezone': 'Time zone of --cron, such as Europe/London (default: PRAISONAI_SCHEDULE_TIMEZONE, else this computer)',
      '--interval': 'Interval in seconds',
      '--once': 'With start: run what is due now, then end',
      '--model': 'With start and run: the model to use',
      '--json': 'Output in JSON format'
    },
    examples: [
      'praisonai-ts scheduler create news "Summarize the AI news" --cron "0 9 * * mon-fri" --timezone Europe/London',
      'praisonai-ts scheduler create tip "Give me a tip" --interval 3600',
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
