/**
 * CLI command: jobs
 * Background job queue management
 */

import { createJobQueue, createFileJobStorage, type Job, type JobQueue } from '../features/background-jobs';
import { cliPath } from '../runtime/local-store';
import { fail, createError, ERROR_CODES } from '../output/errors';
import { printPlainHelp } from '../output/help';
import { askAgent } from '../runtime/ask-agent';
import { EXIT_CODES } from '../spec/cli-spec';
import { JobsClient, type JobRunStatus } from '../../jobs';

let globalQueue: JobQueue | null = null;

function getQueue(storagePath?: string): JobQueue {
  if (!globalQueue) {
    const storage = createFileJobStorage(storagePath ?? cliPath('jobs.json'));
    globalQueue = createJobQueue({ storage });
  }
  return globalQueue;
}

export async function execute(args: string[], options: Record<string, unknown>): Promise<void> {
  const subcommand = args[0] || 'help';
  const isJson = Boolean(options.output === 'json' || options.json);
  const storagePath = options.storage as string | undefined;

  switch (subcommand) {
    case 'remote':
      await handleRemote(args.slice(1), options, isJson);
      break;
    case 'add':
      await handleAdd(args.slice(1), options, isJson, storagePath);
      break;
    case 'list':
      await handleList(options, isJson, storagePath);
      break;
    case 'get':
      await handleGet(args.slice(1), isJson, storagePath);
      break;
    case 'cancel':
      await handleCancel(args.slice(1), isJson, storagePath);
      break;
    case 'retry':
      await handleRetry(args.slice(1), isJson, storagePath);
      break;
    case 'start':
      await handleStart(options, isJson, storagePath);
      break;
    case 'process':
      await handleProcess(args.slice(1), options, isJson, storagePath);
      break;
    case 'stats':
      await handleStats(isJson, storagePath);
      break;
    case 'cleanup':
      await handleCleanup(options, isJson, storagePath);
      break;
    case 'help':
    default:
      showHelp(isJson);
  }
}

const remoteHelp = {
  command: 'jobs remote',
  description: 'Manage runs on a PraisonAI Jobs server',
  subcommands: {
    'submit <prompt>': 'Submit a run',
    list: 'List runs with optional filters and pagination',
    'status <job-id>': 'Get run status',
    'result <job-id>': 'Get a terminal run result',
    'cancel <job-id>': 'Cancel a run'
  },
  flags: {
    '--server-url': 'Jobs server URL (default: PRAISONAI_JOBS_URL or http://127.0.0.1:8005)',
    '--status': 'Filter runs by status (list)',
    '--session-id': 'Filter runs by session ID (list)',
    '--page': 'Page number, starting at 1 (list)',
    '--page-size': 'Runs per page, from 1 to 100 (list)',
    '--idempotency-key': 'Reuse a run when retrying a submission with the same key (submit)',
    '--json': 'Output in compact JSON format'
  }
};

function invalidArgs(message: string) {
  return createError(ERROR_CODES.INVALID_ARGS, message, EXIT_CODES.INVALID_ARGUMENTS);
}

function remoteStringOption(options: Record<string, unknown>, name: string): string | undefined {
  const value = options[name];
  if (value === undefined) return undefined;
  if (typeof value !== 'string' || !value.trim()) throw invalidArgs(`--${name} requires a value`);
  return value;
}

function remotePageOption(options: Record<string, unknown>, name: string, max?: number): number | undefined {
  const given = options[name];
  const value = typeof given === 'number' ? String(given) : remoteStringOption(options, name);
  if (value === undefined) return undefined;
  const number = Number(value);
  if (!/^\d+$/.test(value) || !Number.isSafeInteger(number) || number < 1 || (max !== undefined && number > max)) {
    const range = max === undefined ? 'a positive integer' : `an integer from 1 to ${max}`;
    throw invalidArgs(`--${name} must be ${range}`);
  }
  return number;
}

async function handleRemote(args: string[], options: Record<string, unknown>, isJson: boolean): Promise<void> {
  const [action, ...positionals] = args;
  if (!action || action === 'help' || options.help) {
    printPlainHelp(isJson, remoteHelp, remoteHelp.description, [
      { label: 'Subcommands:', entries: remoteHelp.subcommands },
      { label: 'Flags:', entries: remoteHelp.flags }
    ]);
    return;
  }

  const baseUrl = remoteStringOption(options, 'server-url') ?? process.env.PRAISONAI_JOBS_URL ?? 'http://127.0.0.1:8005';
  const jobs = new JobsClient({
    baseUrl,
    apiKey: process.env.PRAISONAI_JOBS_API_KEY,
    fetch: (url, init) => fetch(url, init).catch((error: Error & { cause?: { code?: string; message?: string } }) => {
      if (error.message !== 'fetch failed') throw error; // a timeout says so itself
      throw createError(ERROR_CODES.NETWORK_UNREACHABLE,
        `Could not reach a Jobs server at ${baseUrl} (${error.cause?.code ?? error.cause?.message ?? error.message}). Start one there, or give its address with --server-url or PRAISONAI_JOBS_URL.`,
        EXIT_CODES.NETWORK_ERROR);
    })
  });

  const print = (response: unknown) => console.log(JSON.stringify(response, null, isJson ? 0 : 2));
  if (action === 'list') {
    const status = remoteStringOption(options, 'status') as JobRunStatus | undefined;
    const sessionId = remoteStringOption(options, 'session-id');
    const page = remotePageOption(options, 'page');
    const pageSize = remotePageOption(options, 'page-size', 100);
    print(await jobs.list({ status, sessionId, page, pageSize }));
    return;
  }
  if (action === 'submit') {
    const prompt = positionals.join(' ');
    if (!prompt.trim()) throw invalidArgs('A prompt is required');
    const idempotencyKey = remoteStringOption(options, 'idempotency-key');
    print(await jobs.submit({ prompt }, { idempotencyKey }));
    return;
  }
  if (action !== 'status' && action !== 'result' && action !== 'cancel') {
    throw invalidArgs(`Unknown remote jobs command: ${action}`);
  }
  const [jobId] = positionals;
  if (!jobId) throw invalidArgs('A job ID is required');

  if (action === 'status') print(await jobs.getStatus(jobId));
  else if (action === 'result') print(await jobs.getResult(jobId));
  else print(await jobs.cancel(jobId));
}

const PRIORITIES = ['low', 'normal', 'high', 'critical'];
const STATUSES = ['pending', 'running', 'completed', 'failed', 'cancelled'];

function requireOneOf(flag: string, value: string, allowed: string[]): void {
  if (!allowed.includes(value)) throw invalidArgs(`${flag} must be one of ${allowed.join(', ')}`);
}

/** Give the job's prompt to an agent. */
async function runWithAgent({ data }: Job, signal: AbortSignal, options: Record<string, unknown>): Promise<string> {
  const prompt = data?.prompt ?? data?.input;
  if (typeof prompt !== 'string' || !prompt.trim()) {
    throw new Error('This job has nothing to do: add it with a prompt, as in: jobs add report "Write the report"');
  }
  return askAgent(prompt, options, signal);
}

/** Work through the queue, also what is added meanwhile, until the command is stopped. */
async function handleStart(options: Record<string, unknown>, isJson: boolean, storagePath?: string): Promise<void> {
  const concurrency = Number(options.concurrency ?? 1);
  if (!Number.isInteger(concurrency) || concurrency < 1) throw invalidArgs('--concurrency must be a whole number, 1 or more');
  const queue = createJobQueue({ storage: createFileJobStorage(storagePath ?? cliPath('jobs.json')), concurrency });
  queue.register('*', async (job, { signal }) => {
    const { id, name, attempts, maxAttempts } = job;
    try {
      const result = await runWithAgent(job, signal, options);
      if (!signal.aborted) console.log(isJson ? JSON.stringify({ success: true, id, name, result }) : `✓ ${name} (${id})\n${result}`);
      return result;
    } catch (error) {
      const { message } = error as Error;
      if (isJson) console.log(JSON.stringify({ success: false, id, name, error: message }));
      else console.error(`✗ ${name} (${id}), attempt ${attempts} of ${maxAttempts}: ${message}`);
      if (options.once && attempts >= maxAttempts) process.exitCode = EXIT_CODES.RUNTIME_ERROR;
      throw error;
    }
  });
  if (!options.once && !isJson) console.log('Working through the job queue. Press Ctrl+C to stop.');
  queue.start();
  if (!options.once) return;
  while (!(await queue.isIdle())) await new Promise((resolve) => setTimeout(resolve, 100));
  queue.stop();
}

async function handleAdd(args: string[], options: Record<string, unknown>, isJson: boolean, storagePath?: string): Promise<void> {
  const name = args[0];
  const dataStr = args[1] || '{}';

  if (!name) {
    fail('Job name is required', isJson);
  }

  let data: Record<string, unknown>;
  try {
    data = JSON.parse(dataStr);
  } catch {
    data = { input: dataStr };
  }

  const priority = (options.priority as string) || 'normal';
  requireOneOf('--priority', priority, PRIORITIES);
  const queue = getQueue(storagePath);
  
  const job = await queue.add(name, data, {
    priority: priority as 'low' | 'normal' | 'high' | 'critical'
  });

  if (isJson) {
    console.log(JSON.stringify({ success: true, job }, null, 2));
  } else {
    console.log(`✓ Job created: ${job.id}`);
    console.log(`  Name: ${job.name}`);
    console.log(`  Priority: ${job.priority}`);
    console.log(`  Status: ${job.status}`);
  }
}

async function handleList(options: Record<string, unknown>, isJson: boolean, storagePath?: string): Promise<void> {
  const queue = getQueue(storagePath);
  const status = options.status as string | undefined;
  if (status !== undefined) requireOneOf('--status', status, STATUSES);

  let jobs = await queue.getAll();
  if (status) {
    jobs = jobs.filter(j => j.status === status);
  }

  if (isJson) {
    console.log(JSON.stringify({ success: true, jobs }, null, 2));
  } else {
    if (jobs.length === 0) {
      console.log('No jobs found');
    } else {
      console.log('Jobs:');
      for (const job of jobs) {
        console.log(`  ${job.id}`);
        console.log(`    Name: ${job.name}`);
        console.log(`    Status: ${job.status}`);
        console.log(`    Priority: ${job.priority}`);
        console.log(`    Attempts: ${job.attempts}/${job.maxAttempts}`);
        if (job.error) console.log(`    Error: ${job.error}`);
      }
    }
  }
}

async function handleGet(args: string[], isJson: boolean, storagePath?: string): Promise<void> {
  const id = args[0];
  if (!id) {
    fail('Job ID is required', isJson);
  }

  const queue = getQueue(storagePath);
  const job = await queue.get(id);

  if (!job) {
    if (isJson) {
      console.log(JSON.stringify({ success: false, error: 'Job not found' }));
    } else {
      console.error(`Job ${id} not found`);
    }
    process.exit(1);
  }

  if (isJson) {
    console.log(JSON.stringify({ success: true, job }, null, 2));
  } else {
    console.log(`Job: ${job.id}`);
    console.log(`  Name: ${job.name}`);
    console.log(`  Status: ${job.status}`);
    console.log(`  Priority: ${job.priority}`);
    console.log(`  Attempts: ${job.attempts}/${job.maxAttempts}`);
    console.log(`  Created: ${job.createdAt.toISOString()}`);
    if (job.startedAt) console.log(`  Started: ${job.startedAt.toISOString()}`);
    if (job.completedAt) console.log(`  Completed: ${job.completedAt.toISOString()}`);
    if (job.error) console.log(`  Error: ${job.error}`);
    if (job.result) console.log(`  Result: ${typeof job.result === 'string' ? job.result : JSON.stringify(job.result)}`);
  }
}

async function handleCancel(args: string[], isJson: boolean, storagePath?: string): Promise<void> {
  const id = args[0];
  if (!id) {
    fail('Job ID is required', isJson);
  }

  const queue = getQueue(storagePath);
  const cancelled = await queue.cancel(id);

  if (isJson) {
    console.log(JSON.stringify({ success: cancelled, id }));
  } else {
    console.log(cancelled ? `✓ Job ${id} cancelled` : `Could not cancel job ${id}: there is no such job, or it is completed`);
  }
  if (!cancelled) process.exit(EXIT_CODES.RUNTIME_ERROR);
}

async function handleRetry(args: string[], isJson: boolean, storagePath?: string): Promise<void> {
  const id = args[0];
  if (!id) {
    fail('Job ID is required', isJson);
  }

  const queue = getQueue(storagePath);
  const retried = await queue.retry(id);

  if (isJson) {
    console.log(JSON.stringify({ success: retried, id }));
  } else {
    console.log(retried ? `✓ Job ${id} queued for retry` : `Could not retry job ${id}: only a failed job, or one whose program ended, can be retried`);
  }
  if (!retried) process.exit(EXIT_CODES.RUNTIME_ERROR);
}

async function handleProcess(args: string[], options: Record<string, unknown>, isJson: boolean, storagePath?: string): Promise<void> {
  const id = args[0];
  if (!id) {
    fail('Job ID is required', isJson);
  }

  const queue = getQueue(storagePath);
  
  try {
    queue.register('*', (job, { signal }) => runWithAgent(job, signal, options));
    const result = await queue.processNow(id);
    if (isJson) {
      console.log(JSON.stringify({ success: true, result }, null, 2));
    } else {
      console.log(`✓ Job ${id} processed`);
      console.log(`  Result: ${result}`);
    }
  } catch (error: any) {
    if (isJson) {
      console.log(JSON.stringify({ success: false, error: error.message }));
    } else {
      console.error(`Error: ${error.message}`);
    }
    process.exit(1);
  }
}

async function handleStats(isJson: boolean, storagePath?: string): Promise<void> {
  const queue = getQueue(storagePath);
  const stats = await queue.getStats();

  if (isJson) {
    console.log(JSON.stringify({ success: true, stats }, null, 2));
  } else {
    console.log('Job Queue Stats:');
    console.log(`  Pending: ${stats.pending}`);
    console.log(`  Running: ${stats.running}`);
    console.log(`  Completed: ${stats.completed}`);
    console.log(`  Failed: ${stats.failed}`);
    console.log(`  Cancelled: ${stats.cancelled}`);
  }
}

async function handleCleanup(options: Record<string, unknown>, isJson: boolean, storagePath?: string): Promise<void> {
  const queue = getQueue(storagePath);
  const days = options.days === undefined ? 7 : Number(options.days);
  if (!(days >= 0)) throw invalidArgs('--days needs a number of days');
  const olderThan = new Date(Date.now() - days * 24 * 60 * 60 * 1000);
  
  const count = await queue.cleanup(olderThan);

  if (isJson) {
    console.log(JSON.stringify({ success: true, cleaned: count }));
  } else {
    console.log(`✓ Cleaned up ${count} jobs older than ${days} days`);
  }
}

function showHelp(isJson: boolean): void {
  const help = {
    command: 'jobs',
    description: 'Background job queue management',
    subcommands: {
      add: 'Add a new job to the queue',
      list: 'List all jobs',
      get: 'Get job details',
      cancel: 'Cancel a job, also one that runs',
      retry: 'Retry a failed job',
      start: 'Work through the queue until Ctrl+C: give each job\'s prompt to an agent, and save the answers',
      process: 'Give the job\'s prompt to an agent now, and save its answer',
      stats: 'Show queue statistics',
      cleanup: 'Clean up old completed/failed jobs',
      remote: 'Manage runs on a Jobs server (see jobs remote --help)'
    },
    flags: {
      '--storage': 'Path to job storage file (default: in the PraisonAI folder)',
      '--priority': 'Job priority (low, normal, high, critical)',
      '--status': 'Filter by status',
      '--once': 'With start: end when no job is left',
      '--concurrency': 'With start: how many jobs run at the same time (default 1)',
      '--model': 'With start and process: the model to use',
      '--days': 'Days for cleanup threshold',
      '--json': 'Output in JSON format'
    },
    examples: [
      'praisonai-ts jobs add report "Write the weekly report"',
      'praisonai-ts jobs add urgent "Check the site" --priority high',
      'praisonai-ts jobs start',
      'praisonai-ts jobs list --status pending',
      'praisonai-ts jobs get <job-id>',
      'praisonai-ts jobs cancel <job-id>',
      'praisonai-ts jobs stats',
      'praisonai-ts jobs cleanup --days 30'
    ]
  };

  printPlainHelp(isJson, help, 'Jobs - Background job queue management', [
    { label: 'Subcommands:', entries: help.subcommands },
    { label: 'Flags:', entries: help.flags },
    { label: 'Examples:', items: help.examples }
  ]);
}
