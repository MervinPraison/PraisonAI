/**
 * CLI command: jobs
 * Background job queue management
 */

import { JobQueue, createJobQueue, createFileJobStorage } from '../features/background-jobs';
import { cliPath } from '../runtime/local-store';
import { createError, ERROR_CODES } from '../output/errors';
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

function invalidRemoteArgs(message: string) {
  return createError(ERROR_CODES.INVALID_ARGS, message, EXIT_CODES.INVALID_ARGUMENTS);
}

function remoteStringOption(options: Record<string, unknown>, name: string): string | undefined {
  const value = options[name];
  if (value === undefined) return undefined;
  if (typeof value !== 'string' || !value.trim()) throw invalidRemoteArgs(`--${name} requires a value`);
  return value;
}

function remotePageOption(options: Record<string, unknown>, name: string, max?: number): number | undefined {
  const given = options[name];
  const value = typeof given === 'number' ? String(given) : remoteStringOption(options, name);
  if (value === undefined) return undefined;
  const number = Number(value);
  if (!/^\d+$/.test(value) || !Number.isSafeInteger(number) || number < 1 || (max !== undefined && number > max)) {
    const range = max === undefined ? 'a positive integer' : `an integer from 1 to ${max}`;
    throw invalidRemoteArgs(`--${name} must be ${range}`);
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

  const jobs = new JobsClient({
    baseUrl: remoteStringOption(options, 'server-url') ?? process.env.PRAISONAI_JOBS_URL,
    apiKey: process.env.PRAISONAI_JOBS_API_KEY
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
    if (!prompt.trim()) throw invalidRemoteArgs('A prompt is required');
    const idempotencyKey = remoteStringOption(options, 'idempotency-key');
    print(await jobs.submit({ prompt }, { idempotencyKey }));
    return;
  }
  if (action !== 'status' && action !== 'result' && action !== 'cancel') {
    throw invalidRemoteArgs(`Unknown remote jobs command: ${action}`);
  }
  const [jobId] = positionals;
  if (!jobId) throw invalidRemoteArgs('A job ID is required');

  if (action === 'status') print(await jobs.getStatus(jobId));
  else if (action === 'result') print(await jobs.getResult(jobId));
  else print(await jobs.cancel(jobId));
}

async function handleAdd(args: string[], options: Record<string, unknown>, isJson: boolean, storagePath?: string): Promise<void> {
  const name = args[0];
  const dataStr = args[1] || '{}';

  if (!name) {
    console.error('Error: Job name is required');
    process.exit(1);
  }

  let data: Record<string, unknown>;
  try {
    data = JSON.parse(dataStr);
  } catch {
    data = { input: dataStr };
  }

  const priority = (options.priority as string) || 'normal';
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
    console.error('Error: Job ID is required');
    process.exit(1);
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
    console.log(`  Created: ${job.createdAt}`);
    if (job.startedAt) console.log(`  Started: ${job.startedAt}`);
    if (job.completedAt) console.log(`  Completed: ${job.completedAt}`);
    if (job.error) console.log(`  Error: ${job.error}`);
    if (job.result) console.log(`  Result: ${JSON.stringify(job.result)}`);
  }
}

async function handleCancel(args: string[], isJson: boolean, storagePath?: string): Promise<void> {
  const id = args[0];
  if (!id) {
    console.error('Error: Job ID is required');
    process.exit(1);
  }

  const queue = getQueue(storagePath);
  const cancelled = await queue.cancel(id);

  if (isJson) {
    console.log(JSON.stringify({ success: cancelled, id }));
  } else {
    console.log(cancelled ? `✓ Job ${id} cancelled` : `Could not cancel job ${id}: only a waiting or failed job can be cancelled`);
  }
  if (!cancelled) process.exit(EXIT_CODES.RUNTIME_ERROR);
}

async function handleRetry(args: string[], isJson: boolean, storagePath?: string): Promise<void> {
  const id = args[0];
  if (!id) {
    console.error('Error: Job ID is required');
    process.exit(1);
  }

  const queue = getQueue(storagePath);
  const retried = await queue.retry(id);

  if (isJson) {
    console.log(JSON.stringify({ success: retried, id }));
  } else {
    console.log(retried ? `✓ Job ${id} queued for retry` : `Could not retry job ${id}: only a failed job can be retried`);
  }
  if (!retried) process.exit(EXIT_CODES.RUNTIME_ERROR);
}

async function handleProcess(args: string[], options: Record<string, unknown>, isJson: boolean, storagePath?: string): Promise<void> {
  const id = args[0];
  if (!id) {
    console.error('Error: Job ID is required');
    process.exit(1);
  }

  const queue = getQueue(storagePath);
  
  try {
    const job = await queue.get(id);
    if (job) {
      queue.register(job.name, async ({ data }) => {
        const prompt = data?.prompt ?? data?.input;
        if (typeof prompt !== 'string' || !prompt.trim()) {
          throw new Error('This job has nothing to do: add it with a prompt, as in: jobs add report "Write the report"');
        }
        return askAgent(prompt, options);
      });
    }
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
  const days = (options.days as number) || 7;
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
      cancel: 'Cancel a pending job',
      retry: 'Retry a failed job',
      process: 'Give the job\'s prompt to an agent now, and save its answer',
      stats: 'Show queue statistics',
      cleanup: 'Clean up old completed/failed jobs',
      remote: 'Manage runs on a Jobs server (see jobs remote --help)'
    },
    flags: {
      '--storage': 'Path to job storage file (default: in the PraisonAI folder)',
      '--priority': 'Job priority (low, normal, high, critical)',
      '--status': 'Filter by status',
      '--days': 'Days for cleanup threshold',
      '--json': 'Output in JSON format'
    },
    examples: [
      'praisonai-ts jobs add report "Write the weekly report"',
      'praisonai-ts jobs add task --priority high',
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
