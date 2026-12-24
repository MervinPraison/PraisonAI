import { setHidden } from './utils/hidden';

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
