import { linkAbortSignal } from './utils/abort-link';
import { setHidden } from './utils/hidden';
import { expectAbort, logErrorOnce } from './utils/log-once';
import { Logger } from './utils/logger';
import { warnUnknownFields } from './utils/parity-notice';
import { timerDelay } from './utils/timers';
import { randomUUID } from './utils/uuid';

/** Status values returned by the PraisonAI Jobs API. */
export type JobRunStatus = 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled';

/** JSON request body accepted by POST /api/v1/runs. */
export interface JobSubmitRequest {
  prompt: string;
  agent_file?: string | null;
  agent_yaml?: string | null;
  recipe_name?: string | null;
  recipe_config?: Record<string, unknown> | null;
  framework?: string | null;
  config?: Record<string, unknown> | null;
  webhook_url?: string | null;
  timeout?: number | null;
  session_id?: string | null;
  /** Deduplicates by key across sessions on the same server. */
  idempotency_key?: string | null;
  /** The server does not support configurable idempotency scope. */
  idempotency_scope?: never;
}

export interface JobSubmitOptions {
  /** Sent as Idempotency-Key and takes precedence over the request body's key. */
  idempotencyKey?: string;
}

export interface JobSubmitResponse {
  job_id: string;
  status: JobRunStatus;
  created_at: string;
  poll_url: string;
  stream_url: string;
  /** Location header returned by the server, when present. */
  location?: string;
  /** Raw Retry-After header, when present. */
  retry_after?: string;
}

export interface JobProgress {
  percentage: number;
  current_step: string | null;
  steps_completed: number;
  steps_total: number | null;
}

interface JobRun {
  job_id: string;
  status: JobRunStatus;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  error: string | null;
}

export interface JobStatusResponse extends JobRun {
  progress: JobProgress;
  agent_id: string | null;
  run_id: string | null;
  session_id: string | null;
  retry_after: number | null;
}

export interface JobResultResponse<T = unknown> extends JobRun {
  result: T | null;
  result_url: string | null;
  metrics: Record<string, unknown> | null;
  duration_seconds: number | null;
}

export interface JobListOptions {
  status?: JobRunStatus;
  sessionId?: string;
  page?: number;
  pageSize?: number;
}

export interface JobListResponse {
  jobs: JobStatusResponse[];
  total: number;
  page: number;
  page_size: number;
}

export interface JobsClientOptions {
  /** Jobs server URL, including any reverse proxy path prefix. */
  baseUrl?: string | undefined;
  /** The server's PRAISONAI_JOBS_API_KEY, sent as a Bearer token. */
  apiKey?: string | undefined;
  /** Deadline for the HTTP request and its response body. Defaults to 30 seconds. */
  requestTimeoutMs?: number;
  fetch?: typeof globalThis.fetch;
}

/**
 * A non-success HTTP response from the Jobs API.
 * @example
 * try {
 *   await jobs.getResult(jobId);
 * } catch (error) {
 *   if (!(error instanceof JobsApiError) || error.status !== 409) throw error;
 *   console.log(error.message);
 * }
 */
export class JobsApiError extends Error {
  constructor(
    public readonly status: number,
    public readonly detail: unknown,
    public readonly retryAfter: string | null,
  ) {
    const message = typeof detail === 'string' && detail ? `: ${detail}` : '';
    super(`Jobs API returned HTTP ${status}${message}`);
    this.name = 'JobsApiError';
  }
}

/**
 * Client for the PraisonAI async Jobs server.
 * @example
 * const jobs = new JobsClient({ baseUrl: 'http://127.0.0.1:8005' });
 * const { job_id } = await jobs.submit({ prompt: 'Summarize this report' });
 * const { status } = await jobs.getStatus(job_id);
 * if (status === 'succeeded' || status === 'failed' || status === 'cancelled') {
 *   console.log(await jobs.getResult(job_id));
 * }
 */
export class JobsClient {
  private readonly runsUrl: URL;
  private readonly fetchImpl: typeof globalThis.fetch;
  private readonly apiKey!: string | undefined;
  private readonly requestTimeoutMs: number;

  constructor(options: JobsClientOptions = {}) {
    this.runsUrl = new URL(options.baseUrl ?? 'http://127.0.0.1:8005');
    const { protocol, username, password, search, hash } = this.runsUrl;
    if ((protocol !== 'http:' && protocol !== 'https:') || username || password || search || hash) {
      throw new TypeError('Expected an HTTP(S) Jobs server URL without credentials, query, or fragment');
    }
    this.runsUrl.pathname = `${this.runsUrl.pathname.replace(/\/+$/, '')}/api/v1/runs`;
    this.requestTimeoutMs = options.requestTimeoutMs ?? 30_000;
    if (!Number.isInteger(this.requestTimeoutMs) || this.requestTimeoutMs < 1 || this.requestTimeoutMs > 2_147_483_647) {
      throw new RangeError('Jobs requestTimeoutMs must be an integer between 1 and 2147483647');
    }
    setHidden(this, { apiKey: options.apiKey });
    this.fetchImpl = options.fetch ?? globalThis.fetch.bind(globalThis);
  }

  /**
   * Queues a run. Idempotency keys are shared across sessions on the server.
   * @example
   * const submission = await jobs.submit({ prompt: 'Summarize this report' });
   */
  async submit(body: JobSubmitRequest, options: JobSubmitOptions = {}): Promise<JobSubmitResponse> {
    if (body.idempotency_scope !== undefined) {
      throw new TypeError('The Jobs server does not support idempotency_scope');
    }
    const headers = new Headers({ 'Content-Type': 'application/json' });
    if (options.idempotencyKey !== undefined) headers.set('Idempotency-Key', options.idempotencyKey);
    return this.request(this.runsUrl, { method: 'POST', headers, body: JSON.stringify(body) }, async response => {
      const submission: JobSubmitResponse = await response.json();
      const location = response.headers.get('Location');
      const retryAfter = response.headers.get('Retry-After');
      if (location !== null) submission.location = location;
      if (retryAfter !== null) submission.retry_after = retryAfter;
      return submission;
    });
  }

  /**
   * Lists runs with optional filters and pagination.
   * @example
   * const { jobs: running } = await jobs.list({ status: 'running', pageSize: 10 });
   */
  async list(options: JobListOptions = {}): Promise<JobListResponse> {
    const url = new URL(this.runsUrl);
    const { status, sessionId, page, pageSize } = options;
    if (status !== undefined) url.searchParams.set('status', status);
    if (sessionId !== undefined) url.searchParams.set('session_id', sessionId);
    if (page !== undefined) url.searchParams.set('page', String(page));
    if (pageSize !== undefined) url.searchParams.set('page_size', String(pageSize));
    return this.request(url, { method: 'GET' });
  }

  /**
   * Fetches the current status and progress of a run.
   * @example
   * const { status, progress } = await jobs.getStatus(jobId);
   */
  async getStatus(jobId: string): Promise<JobStatusResponse> {
    return this.request(this.jobUrl(jobId), { method: 'GET' });
  }

  /**
   * Fetches the result or failure details of a terminal run.
   * @example
   * const { result, error } = await jobs.getResult<{ summary: string }>(jobId);
   */
  async getResult<T = unknown>(jobId: string): Promise<JobResultResponse<T>> {
    return this.request(this.jobUrl(jobId, '/result'), { method: 'GET' });
  }

  /**
   * Requests cancellation and returns the updated run status.
   * @example
   * const { status } = await jobs.cancel(jobId);
   */
  async cancel(jobId: string): Promise<JobStatusResponse> {
    return this.request(this.jobUrl(jobId, '/cancel'), { method: 'POST' });
  }

  private jobUrl(jobId: string, suffix = ''): URL {
    if (!jobId || jobId === '.' || jobId === '..') {
      throw new TypeError('Expected a job ID returned by the Jobs API');
    }
    return new URL(`${this.runsUrl}/${encodeURIComponent(jobId)}${suffix}`);
  }

  private async request<T>(
    url: URL,
    init: RequestInit,
    decode: (response: Response) => Promise<T> = response => response.json(),
  ): Promise<T> {
    const headers = new Headers(init.headers);
    headers.set('Accept', 'application/json');
    if (this.apiKey) headers.set('Authorization', `Bearer ${this.apiKey}`);
    const controller = new AbortController();
    const timer = setTimeout(
      () => controller.abort(new DOMException('Jobs API request timed out', 'TimeoutError')),
      this.requestTimeoutMs,
    );
    try {
      const response = await this.fetchImpl(url, { ...init, headers, signal: controller.signal, redirect: 'error' });
      if (response.ok) return await decode(response);

      const body = await response.text();
      let detail: unknown = body;
      try {
        const payload: unknown = JSON.parse(body);
        detail = payload && typeof payload === 'object' && 'detail' in payload ? payload.detail : payload;
      } catch (error) {
        if (!(error instanceof SyntaxError)) throw error;
      }
      throw new JobsApiError(response.status, detail, response.headers.get('Retry-After'));
    } finally {
      clearTimeout(timer);
    }
  }
}

// ---------------------------------------------------------------------------
// Background tasks: work inside this program (Python: praisonaiagents.background)
// ---------------------------------------------------------------------------

/** The states of a {@link BackgroundTask}. */
export const TaskStatus = {
  PENDING: 'pending',
  RUNNING: 'running',
  COMPLETED: 'completed',
  FAILED: 'failed',
  CANCELLED: 'cancelled',
} as const;
export type TaskStatus = (typeof TaskStatus)[keyof typeof TaskStatus];

const CONFIG_FIELDS = ['maxConcurrentTasks', 'defaultTimeout', 'autoCleanup', 'cleanupDelay'];

/** Settings of a {@link BackgroundRunner}. All times are in seconds, as in Python. */
export class BackgroundConfig {
  /** How many tasks run at once; the others wait in line. */
  maxConcurrentTasks = 5;
  /** Time limit of a task that names none. Default: no limit. */
  defaultTimeout?: number;
  /** Forget finished tasks after `cleanupDelay`, when a new one is submitted. */
  autoCleanup = true;
  cleanupDelay = 300;

  constructor(options: Partial<BackgroundConfig> = {}) {
    warnUnknownFields('BackgroundConfig', options, CONFIG_FIELDS);
    Object.assign(this, Object.fromEntries(Object.entries(options).filter(([, value]) => value !== undefined)));
    if (!(this.maxConcurrentTasks >= 1)) throw new RangeError('maxConcurrentTasks must be at least 1');
  }
}

export interface BackgroundTaskOptions<T = unknown> {
  /** Default: the name of the function, or `agent_` and the name of the agent. */
  name?: string;
  /** Seconds until the task fails and its work is told to stop. */
  timeout?: number;
  /** Called when the task has ended, in any way. */
  onComplete?: (task: BackgroundTask<T>) => unknown;
  /** Called at every `task.updateProgress()`. */
  onProgress?: (task: BackgroundTask<T>) => unknown;
}

/** `work`, or a `TimeoutError` after `seconds`. */
async function within(seconds: number | null | undefined, work: Promise<unknown>, what: string): Promise<void> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const late = seconds == null ? [] : [new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new DOMException(`${what} after ${seconds}s`, 'TimeoutError')), timerDelay(seconds * 1000));
  })];
  try {
    await Promise.race([work, ...late]);
  } finally {
    clearTimeout(timer);
  }
}

type Hook = ((task: BackgroundTask<any>) => unknown) | undefined;

/** A task of a {@link BackgroundRunner}. A failure is kept in `status` and `error`; only `wait()` throws it. */
export class BackgroundTask<T = unknown> {
  readonly id = randomUUID();
  status: TaskStatus = TaskStatus.PENDING;
  /** From 0 to 1. */
  progress = 0;
  result?: T;
  error?: string;
  readonly createdAt = new Date();
  startedAt?: Date;
  completedAt?: Date;
  readonly metadata: Record<string, unknown> = {};
  /** Aborts when the task is cancelled or out of time. Give it to `fetch()`, or to an agent. */
  readonly signal!: AbortSignal;

  private readonly controller!: AbortController;
  private readonly ended!: Promise<void>;
  private readonly hooks!: { onEnd: () => void; onProgress: Hook };
  private failure: unknown;

  /** @internal Made by `runner.submit()`. */
  constructor(readonly name: string, onEnd: (task: BackgroundTask<T>) => void, onProgress?: Hook) {
    const controller = new AbortController();
    let resolve!: () => void;
    const ended = new Promise<void>((done) => { resolve = done; });
    setHidden(this, {
      controller, ended, signal: controller.signal, failure: undefined,
      hooks: { onProgress, onEnd: () => { onEnd(this); resolve(); } },
    });
  }

  get isRunning(): boolean { return this.status === TaskStatus.RUNNING; }
  get isSuccessful(): boolean { return this.status === TaskStatus.COMPLETED; }
  /** Whether the task has ended: completed, failed or cancelled. */
  get isCompleted(): boolean { return !this.isRunning && this.status !== TaskStatus.PENDING; }
  get durationSeconds(): number | undefined {
    return this.startedAt && ((this.completedAt ?? new Date()).getTime() - this.startedAt.getTime()) / 1000;
  }

  updateProgress(progress: number, message?: string): void {
    if (this.isCompleted) return;
    this.progress = Math.min(Math.max(progress, 0), 1);
    if (message) this.metadata.lastMessage = message;
    callHook(this.hooks.onProgress, this);
  }

  /** Stop the task, also while it waits in line. False when it had ended already. */
  cancel(): boolean {
    return this.end(TaskStatus.CANCELLED, { stop: new DOMException(`Background task ${this.name} was cancelled`, 'AbortError') });
  }

  /**
   * The result. Throws what the task failed with, an `AbortError` when it was
   * cancelled, or a `TimeoutError` after `timeout` seconds; the task then goes on.
   */
  async wait(timeout?: number | null): Promise<T> {
    await within(timeout, this.ended, `Background task ${this.name} is not done`);
    if (this.isSuccessful) return this.result as T;
    throw this.failure;
  }

  /** The task as a plain object, with Python's keys. */
  toDict(): Record<string, unknown> {
    return {
      id: this.id, name: this.name, status: this.status, progress: this.progress,
      result: this.result ?? null, error: this.error ?? null,
      created_at: this.createdAt.toISOString(),
      started_at: this.startedAt?.toISOString() ?? null,
      completed_at: this.completedAt?.toISOString() ?? null,
      duration_seconds: this.durationSeconds ?? null,
      metadata: { ...this.metadata },
    };
  }

  /** @internal The first end counts; what the work does after it is ignored. */
  end(status: TaskStatus, { result, failure, stop }: { result?: T; failure?: unknown; stop?: DOMException } = {}): boolean {
    if (this.isCompleted) return false;
    this.status = status;
    this.completedAt = new Date();
    if (status === TaskStatus.COMPLETED) {
      this.result = result;
      this.progress = 1;
    } else {
      this.failure = stop ?? failure;
      if (status === TaskStatus.FAILED) this.error = (this.failure as Error | undefined)?.message ?? String(this.failure);
      if (stop) {
        expectAbort(stop); // the work it stops may report it
        this.controller.abort(stop);
      }
    }
    this.hooks.onEnd();
    return true;
  }
}

/** A callback must not disturb the task, whether it throws or rejects. */
function callHook(hook: Hook, task: BackgroundTask<any>): void {
  if (hook) new Promise((done) => done(hook(task))).catch((error) => logErrorOnce(`Callback of background task ${task.name} failed`, error));
}

/** Anything with one of these methods: an Agent, an AgentTeam, an AgentFlow. */
export interface BackgroundAgent {
  name?: string;
  start?(prompt: string, options?: any): unknown;
  chat?(prompt: string): unknown;
  run?(prompt: string): unknown;
}

/**
 * Runs functions and agents without making the caller wait for them.
 * @example
 * const runner = new BackgroundRunner({ maxConcurrentTasks: 3 });
 * const task = runner.submitAgent(agent, 'Research AI trends', { timeout: 300 });
 * console.log(task.status);
 * console.log(await task.wait());
 */
export class BackgroundRunner {
  readonly config: BackgroundConfig;
  private readonly known = new Map<string, BackgroundTask<any>>();
  private readonly line: Array<{ task: BackgroundTask<any>; start: () => void }> = [];
  private active = 0;

  constructor(config: Partial<BackgroundConfig> = {}) {
    this.config = config instanceof BackgroundConfig ? config : new BackgroundConfig(config);
  }

  get tasks(): BackgroundTask<any>[] { return [...this.known.values()]; }
  get runningTasks(): BackgroundTask<any>[] { return this.tasks.filter((task) => task.isRunning); }
  get pendingTasks(): BackgroundTask<any>[] { return this.tasks.filter((task) => task.status === TaskStatus.PENDING); }

  /**
   * Run `fn` in the background. It gets the task, for its `signal` and
   * `updateProgress()`; or `args`, when they are given.
   */
  submit<T, A extends unknown[]>(fn: (...args: A) => T | Promise<T>, options: BackgroundTaskOptions<T> & { args: A }): BackgroundTask<T>;
  submit<T>(fn: (task: BackgroundTask<any>) => T | Promise<T>, options?: BackgroundTaskOptions<T>): BackgroundTask<T>;
  submit<T>(fn: (...args: any[]) => T | Promise<T>, options: BackgroundTaskOptions<T> & { args?: unknown[] } = {}): BackgroundTask<T> {
    if (typeof fn !== 'function') throw new TypeError('BackgroundRunner.submit() takes a function. For an agent, use submitAgent(agent, prompt).');
    const { args, name = fn.name || 'task', onComplete, onProgress } = options;
    const timeout = options.timeout || this.config.defaultTimeout;
    if (timeout !== undefined && !(timeout > 0)) throw new RangeError('timeout must be a number of seconds above 0');
    if (this.config.autoCleanup) this.forget((task) => Date.now() - task.completedAt!.getTime() >= this.config.cleanupDelay * 1000);

    let timer: ReturnType<typeof setTimeout> | undefined;
    const task = new BackgroundTask<T>(name, () => {
      clearTimeout(timer);
      if (task.startedAt) this.active--;
      this.next();
      callHook(onComplete, task);
    }, onProgress);
    task.metadata.timeout = timeout ?? null;
    this.known.set(task.id, task);
    this.line.push({
      task,
      start: () => {
        this.active++;
        task.status = TaskStatus.RUNNING;
        task.startedAt = new Date();
        if (timeout) {
          timer = setTimeout(() => {
            const stop = new DOMException(`Task timed out after ${timeout}s`, 'TimeoutError');
            if (task.end(TaskStatus.FAILED, { stop })) void Logger.warn(`Background task ${name}: ${stop.message}`);
          }, timerDelay(timeout * 1000));
        }
        new Promise<T>((done) => done(args ? fn(...args) : fn(task))).then(
          (result) => { task.end(TaskStatus.COMPLETED, { result }); },
          (error) => {
            if (task.end(TaskStatus.FAILED, { failure: error })) void logErrorOnce(`Background task ${name} failed`, error);
          },
        );
      },
    });
    queueMicrotask(() => this.next());
    return task;
  }

  /** Give `prompt` to an agent or a team. Cancelling the task, or its time limit, stops the request to the model. */
  submitAgent(agent: BackgroundAgent, prompt: string, options: BackgroundTaskOptions<any> = {}): BackgroundTask<any> {
    const method = (['start', 'chat', 'run'] as const).find((name) => typeof agent?.[name] === 'function');
    if (!method) throw new TypeError('The agent must have a start(), chat() or run() method');
    return this.submit(async (task) => {
      if (method !== 'start') return agent[method]!(prompt);
      // A signal of a call takes the place of the agent's own, so follow both.
      const { signal } = agent as { signal?: unknown };
      const link = linkAbortSignal(task.signal, signal instanceof AbortSignal ? signal : undefined);
      try {
        return await agent.start!(prompt, { signal: link.signal });
      } finally {
        link.unlink();
      }
    }, { ...options, name: options.name ?? `agent_${agent.name ?? 'unknown'}` });
  }

  getTask(id: string): BackgroundTask<any> | undefined {
    return this.known.get(id);
  }

  /** The result of a task; see {@link BackgroundTask.wait}. */
  async waitForTask(id: string, timeout?: number | null): Promise<any> {
    const task = this.known.get(id);
    if (!task) throw new Error(`No background task ${id}: it was cleared, or never submitted here.`);
    return task.wait(timeout);
  }

  /** Wait until every task has ended, at most `timeout` seconds. Never throws: look at the `status` of each. */
  async waitAll(timeout?: number | null): Promise<BackgroundTask<any>[]> {
    const all = Promise.allSettled(this.tasks.map((task) => task.wait()));
    await within(timeout, all, 'The background tasks are not done').catch(() => undefined);
    return this.tasks;
  }

  /** Stop a task. False when it is unknown or had ended already. */
  cancelTask(id: string): boolean {
    return this.known.get(id)?.cancel() ?? false;
  }

  /** Stop every task, also those that wait in line. */
  cancelAll(): void {
    for (const task of this.tasks) task.cancel();
  }

  /** Forget the tasks that have ended. */
  clearCompleted(): void {
    this.forget(() => true);
  }

  /** The tasks as plain objects; with `status`, only those in that state. */
  listTasks(status?: TaskStatus): Record<string, unknown>[] {
    return this.tasks.filter((task) => !status || task.status === status).map((task) => task.toDict());
  }

  private forget(which: (task: BackgroundTask) => boolean): void {
    for (const task of this.tasks) if (task.isCompleted && which(task)) this.known.delete(task.id);
  }

  private next(): void {
    while (this.active < this.config.maxConcurrentTasks && this.line.length > 0) {
      const { task, start } = this.line.shift()!;
      if (!task.isCompleted) start();
    }
  }
}

let sharedRunner: BackgroundRunner | undefined;

/** The one runner that a whole program can share. */
export function getBackgroundRunner(): BackgroundRunner {
  return (sharedRunner ??= new BackgroundRunner());
}
