/**
 * Background Jobs - Persisted job queue with adapter support
 */

import { ranOutOfTime } from '../../agent/features/turn-end';

export type JobStatus = 'pending' | 'running' | 'completed' | 'failed' | 'cancelled';
export type JobPriority = 'low' | 'normal' | 'high' | 'critical';

export interface Job<T = any> {
  id: string;
  name: string;
  data: T;
  status: JobStatus;
  priority: JobPriority;
  attempts: number;
  maxAttempts: number;
  createdAt: Date;
  startedAt?: Date;
  completedAt?: Date;
  result?: any;
  error?: string;
  progress?: number;
  metadata?: Record<string, any>;
  /** A failed job waits until then before its next attempt. */
  runAfter?: Date;
  /** Last sign of life of the program that runs the job. */
  aliveAt?: Date;
}

export interface JobQueueConfig {
  name?: string;
  concurrency?: number;
  maxAttempts?: number;
  retryDelay?: number;
  storage?: JobStorageAdapter;
}

export interface JobStorageAdapter {
  save(job: Job): Promise<void>;
  get(id: string): Promise<Job | null>;
  getAll(): Promise<Job[]>;
  getByStatus(status: JobStatus): Promise<Job[]>;
  update(id: string, updates: Partial<Job>): Promise<void>;
  delete(id: string): Promise<void>;
  clear(): Promise<void>;
  /**
   * Change the job only when `when` accepts it as it is now, in one step. Lets
   * several queues share a storage without running a job twice. Null: not changed.
   */
  updateIf?(id: string, when: (job: Job) => boolean, updates: Partial<Job>): Promise<Job | null>;
}

export type JobHandler<T = any, R = any> = (job: Job<T>, context: JobContext) => Promise<R>;

export interface JobContext {
  /** Aborted when the job is cancelled while it runs. */
  signal: AbortSignal;
  updateProgress: (progress: number) => Promise<void>;
  log: (message: string) => void;
}

/**
 * In-memory job storage adapter
 */
export class MemoryJobStorage implements JobStorageAdapter {
  private jobs: Map<string, Job> = new Map();

  async save(job: Job): Promise<void> {
    this.jobs.set(job.id, { ...job });
  }

  async get(id: string): Promise<Job | null> {
    return this.jobs.get(id) || null;
  }

  async getAll(): Promise<Job[]> {
    return Array.from(this.jobs.values());
  }

  async getByStatus(status: JobStatus): Promise<Job[]> {
    return Array.from(this.jobs.values()).filter(j => j.status === status);
  }

  async update(id: string, updates: Partial<Job>): Promise<void> {
    const job = this.jobs.get(id);
    if (job) {
      this.jobs.set(id, { ...job, ...updates });
    }
  }

  async updateIf(id: string, when: (job: Job) => boolean, updates: Partial<Job>): Promise<Job | null> {
    const job = this.jobs.get(id);
    if (!job || !when(job)) return null;
    const changed = { ...job, ...updates };
    this.jobs.set(id, changed);
    return changed;
  }

  async delete(id: string): Promise<void> {
    this.jobs.delete(id);
  }

  async clear(): Promise<void> {
    this.jobs.clear();
  }
}

const DATES = ['createdAt', 'startedAt', 'completedAt', 'runAfter', 'aliveAt'] as const;

/** A copy of a job from a JSON file, with its times as dates. */
function withDates(job: Job): Job {
  const copy = { ...job };
  for (const key of DATES) if (copy[key]) copy[key] = new Date(copy[key]!);
  return copy;
}

/** How often a queue says that it still runs a job, and looks whether the job was cancelled elsewhere. */
const BEAT_MS = 2_000;
/** Without a sign of life for this long, the program that ran the job is gone. */
const GONE_MS = 30_000;

const isWaiting = ({ status, runAfter }: Job) => status === 'pending' && !(runAfter && runAfter.getTime() > Date.now());
const isLost = ({ status, aliveAt, startedAt }: Job) =>
  status === 'running' && Date.now() - ((aliveAt ?? startedAt)?.getTime() ?? 0) > GONE_MS;

/**
 * File-based job storage adapter. The file is read again for every call and
 * changed under a lock, so several processes can share one queue.
 */
export class FileJobStorage implements JobStorageAdapter {
  constructor(private readonly filePath: string) {}

  private async change<R>(edit: (jobs: Job[]) => R): Promise<R> {
    const { updateJson } = await import('../runtime/json-file');
    return updateJson<Job[], R>(this.filePath, [], edit);
  }

  async save(job: Job): Promise<void> {
    await this.change((jobs) => {
      const index = jobs.findIndex((known) => known.id === job.id);
      jobs.splice(index < 0 ? jobs.length : index, 1, { ...job });
    });
  }

  async get(id: string): Promise<Job | null> {
    return (await this.getAll()).find((job) => job.id === id) ?? null;
  }

  async getAll(): Promise<Job[]> {
    const { readJson } = await import('../runtime/json-file');
    return readJson<Job[]>(this.filePath, []).map(withDates);
  }

  async getByStatus(status: JobStatus): Promise<Job[]> {
    return (await this.getAll()).filter((job) => job.status === status);
  }

  async update(id: string, updates: Partial<Job>): Promise<void> {
    await this.change((jobs) => {
      const job = jobs.find((known) => known.id === id);
      if (job) Object.assign(job, updates);
    });
  }

  async updateIf(id: string, when: (job: Job) => boolean, updates: Partial<Job>): Promise<Job | null> {
    return this.change((jobs) => {
      const job = jobs.find((known) => known.id === id);
      return job && when(withDates(job)) ? withDates(Object.assign(job, updates)) : null;
    });
  }

  async delete(id: string): Promise<void> {
    await this.change((jobs) => {
      const index = jobs.findIndex((job) => job.id === id);
      if (index >= 0) jobs.splice(index, 1);
    });
  }

  async clear(): Promise<void> {
    await this.change((jobs) => { jobs.length = 0; });
  }
}

/**
 * Job Queue class
 */
export class JobQueue {
  private config: JobQueueConfig;
  private storage: JobStorageAdapter;
  private handlers: Map<string, JobHandler> = new Map();
  private running: boolean = false;
  /** The jobs that this queue runs now. */
  private active = new Map<string, AbortController>();
  private looking = false;
  private processInterval?: NodeJS.Timeout;

  constructor(config: JobQueueConfig = {}) {
    this.config = {
      name: 'default',
      concurrency: 1,
      maxAttempts: 3,
      retryDelay: 1000,
      ...config
    };
    this.storage = config.storage || new MemoryJobStorage();
  }

  /**
   * Register a job handler. The name `*` takes every job that has no handler of its own.
   */
  register<T = any, R = any>(name: string, handler: JobHandler<T, R>): void {
    this.handlers.set(name, handler);
  }

  /**
   * Add a job to the queue
   */
  async add<T = any>(name: string, data: T, options: Partial<Job<T>> = {}): Promise<Job<T>> {
    const job: Job<T> = {
      id: `job_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`,
      name,
      data,
      status: 'pending',
      priority: options.priority || 'normal',
      attempts: 0,
      maxAttempts: options.maxAttempts || this.config.maxAttempts || 3,
      createdAt: new Date(),
      metadata: options.metadata
    };

    await this.storage.save(job);
    return job;
  }

  /**
   * Get a job by ID
   */
  async get(id: string): Promise<Job | null> {
    return this.storage.get(id);
  }

  /**
   * Get all jobs
   */
  async getAll(): Promise<Job[]> {
    return this.storage.getAll();
  }

  /**
   * Get jobs by status
   */
  async getByStatus(status: JobStatus): Promise<Job[]> {
    return this.storage.getByStatus(status);
  }

  /** Change a job when `when` still accepts it. Null when it does not. */
  private async updateIf(id: string, when: (job: Job) => boolean, updates: Partial<Job>): Promise<Job | null> {
    if (this.storage.updateIf) return this.storage.updateIf(id, when, updates);
    const job = await this.storage.get(id);
    if (!job || !when(job)) return null;
    await this.storage.update(id, updates);
    return { ...job, ...updates };
  }

  /**
   * Cancel a job. One that runs is told so through `context.signal`, at once in
   * this queue and within seconds in another program; its result is not kept.
   */
  async cancel(id: string): Promise<boolean> {
    const job = await this.updateIf(id, ({ status }) => status !== 'completed', { status: 'cancelled', completedAt: new Date() });
    if (job) this.active.get(id)?.abort(new Error('The job was cancelled'));
    return job !== null;
  }

  /**
   * Retry a failed job, or one whose program ended while it ran
   */
  async retry(id: string): Promise<boolean> {
    const again: Partial<Job> = { status: 'pending', attempts: 0, error: undefined, completedAt: undefined, runAfter: undefined };
    return (await this.updateIf(id, (job) => job.status === 'failed' || isLost(job), again)) !== null;
  }

  /**
   * Start processing jobs
   */
  start(): void {
    if (this.running) return;
    this.running = true;
    this.processInterval = setInterval(() => {
      this.process().catch((error) => console.error(`[JobQueue] ${(error as Error).message}`));
    }, 100);
  }

  /**
   * Stop processing jobs. Jobs that run already end as they would.
   */
  stop(): void {
    this.running = false;
    if (this.processInterval) {
      clearInterval(this.processInterval);
      this.processInterval = undefined;
    }
  }

  /**
   * True when this queue runs nothing and has nothing left to take: no job is
   * waiting, and none belongs to a program that ended before the job did.
   */
  async isIdle(): Promise<boolean> {
    return this.active.size === 0
      && (await this.storage.getByStatus('pending')).length === 0
      && !(await this.storage.getByStatus('running')).some(isLost);
  }

  /**
   * Process pending jobs
   */
  private async process(): Promise<void> {
    const free = () => this.running && this.active.size < (this.config.concurrency || 1);
    if (this.looking || !free()) return;
    this.looking = true;
    try {
      const jobs = [...await this.storage.getByStatus('pending'), ...await this.storage.getByStatus('running')]
        .filter((job) => !this.active.has(job.id) && (isWaiting(job) || isLost(job)));

      // Sort by priority and creation time
      const priorityOrder: Record<JobPriority, number> = { critical: 0, high: 1, normal: 2, low: 3 };
      jobs.sort((a, b) => priorityOrder[a.priority] - priorityOrder[b.priority]
        || a.createdAt.getTime() - b.createdAt.getTime());

      for (const job of jobs) {
        if (!free()) break;
        const handler = this.handlerOf(job);
        const error = !handler ? `No handler registered for job type: ${job.name}`
          : isLost(job) && job.attempts >= job.maxAttempts ? 'The program that ran this job ended before the job did'
          : undefined;
        if (error) {
          await this.updateIf(job.id, (now) => now.status === job.status, { status: 'failed', completedAt: new Date(), error });
          continue;
        }
        const claimed = await this.claim(job, (now) => isWaiting(now) || isLost(now));
        if (claimed) this.runJob(claimed, handler!).catch(() => undefined); // the job keeps its error
      }
    } finally {
      this.looking = false;
    }
  }

  private handlerOf(job: Job): JobHandler | undefined {
    return this.handlers.get(job.name) ?? this.handlers.get('*');
  }

  /** Take a job, so that no other queue on this storage runs it too. */
  private async claim(job: Job, when: (job: Job) => boolean): Promise<Job | null> {
    this.active.set(job.id, new AbortController());
    let claimed: Job | null = null;
    try {
      const now = new Date();
      claimed = await this.updateIf(job.id, (current) => current.attempts === job.attempts && when(current), {
        status: 'running', startedAt: now, aliveAt: now, attempts: job.attempts + 1, completedAt: undefined, error: undefined
      });
    } finally {
      if (!claimed) this.active.delete(job.id);
    }
    return claimed;
  }

  /** Run a claimed job and save how it went. */
  private async runJob(job: Job, handler: JobHandler, retry = true): Promise<any> {
    const controller = this.active.get(job.id)!;
    // A program that slept too long may find that another one has taken the job over.
    const isRunning = ({ status, attempts }: Job) => status === 'running' && attempts === job.attempts;
    const beat = setInterval(() => {
      this.updateIf(job.id, isRunning, { aliveAt: new Date() }).then(
        (alive) => { if (!alive) controller.abort(new Error('The job was cancelled, or is run by another program now')); },
        () => undefined // the next beat tries again
      );
    }, BEAT_MS);

    const context: JobContext = {
      signal: controller.signal,
      updateProgress: async (progress: number) => {
        await this.updateIf(job.id, isRunning, { progress });
      },
      log: (message: string) => {
        console.log(`[Job ${job.id}] ${message}`);
      }
    };

    try {
      const result = await handler(job, context);
      await this.updateIf(job.id, isRunning, { status: 'completed', completedAt: new Date(), result, progress: 100 });
      return result;
    } catch (caught) {
      const error = caught instanceof Error ? caught.message : String(caught);
      // An agent that ran out of its own time would only run, tools and all, as long again.
      await this.updateIf(job.id, isRunning, retry && job.attempts < job.maxAttempts && !ranOutOfTime(caught)
        ? { status: 'pending', error, runAfter: new Date(Date.now() + (this.config.retryDelay ?? 1000)) }
        : { status: 'failed', error, completedAt: new Date() });
      throw caught;
    } finally {
      clearInterval(beat);
      this.active.delete(job.id);
    }
  }

  /**
   * Process a job immediately (bypass queue)
   */
  async processNow(id: string): Promise<any> {
    const job = await this.storage.get(id);
    if (!job) throw new Error(`Job ${id} not found`);

    const handler = this.handlerOf(job);
    if (!handler) throw new Error(`No handler for job type: ${job.name}`);

    const claimed = !this.active.has(id) && await this.claim(job, (now) => now.status !== 'running' || isLost(now));
    if (!claimed) throw new Error(`Job ${id} is running already`);
    return this.runJob(claimed, handler, false);
  }

  /**
   * Get queue stats
   */
  async getStats(): Promise<{
    pending: number;
    running: number;
    completed: number;
    failed: number;
    cancelled: number;
  }> {
    const all = await this.storage.getAll();
    return {
      pending: all.filter(j => j.status === 'pending').length,
      running: all.filter(j => j.status === 'running').length,
      completed: all.filter(j => j.status === 'completed').length,
      failed: all.filter(j => j.status === 'failed').length,
      cancelled: all.filter(j => j.status === 'cancelled').length
    };
  }

  /**
   * Clear completed/failed jobs
   */
  async cleanup(olderThan?: Date): Promise<number> {
    const all = await this.storage.getAll();
    let count = 0;

    for (const job of all) {
      if (job.status === 'completed' || job.status === 'failed' || job.status === 'cancelled') {
        if (!olderThan || (job.completedAt && job.completedAt < olderThan)) {
          await this.storage.delete(job.id);
          count++;
        }
      }
    }

    return count;
  }
}

/**
 * Create a job queue
 */
export function createJobQueue(config?: JobQueueConfig): JobQueue {
  return new JobQueue(config);
}

/**
 * Create a file-based job storage
 */
export function createFileJobStorage(filePath: string): FileJobStorage {
  return new FileJobStorage(filePath);
}
