/**
 * LangSmith Observability Adapter
 *
 * Delivers traces to LangSmith via its REST Runs API. Like the Langfuse
 * adapter, `isEnabled` is derived from a live transport rather than hardcoded:
 * it is true only after initialize() has validated an API key and built an
 * HTTP client. Until then (and if no key is configured) every span is recorded
 * in the in-memory adapter and nowhere else.
 *
 * Transport is the built-in `fetch`, so no dependency and no vendor SDK is
 * required. Runs are sent in the background, one batch at a time, each with all
 * that gathered while the one before was on its way; the hot path never awaits
 * vendor HTTP.
 *
 * Configuration (secrets are read from the environment only, never logged):
 *   - LANGSMITH_API_KEY or LANGCHAIN_API_KEY  (required to deliver)
 *   - LANGSMITH_ENDPOINT or LANGCHAIN_ENDPOINT (optional, must be http(s))
 *   - LANGSMITH_PROJECT or LANGCHAIN_PROJECT   (optional project name)
 */
import type {
  ObservabilityAdapter,
  TraceContext,
  SpanContext,
  SpanKind,
  SpanStatus,
  AttributionContext,
  ProviderMetadata,
  ObservabilityToolConfig
} from '../../types';
import { MemoryObservabilityAdapter } from '../memory';
import { setHidden } from '../../../utils/hidden';

const DEFAULT_ENDPOINT = 'https://api.smith.langchain.com';

/** LangSmith takes up to 100 runs in a request. */
const MAX_BATCH = 100;
/** Batches kept while LangSmith is slower than the program, or cannot be reached. */
const MAX_WAITING = 50;

type HttpClient = {
  post: (url: string, body: unknown) => Promise<unknown>;
};

/** JSON client for the Runs API; an error status or 10 s without an answer rejects. */
function createHttpClient(endpoint: string, apiKey: string): HttpClient {
  const post = async (url: string, body: unknown): Promise<void> => {
    const response = await fetch(endpoint + url, {
      method: 'POST',
      headers: { 'x-api-key': apiKey, 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(10000)
    });
    // The answer is not used; dropping it frees the connection.
    await response.body?.cancel();
    if (!response.ok) throw new Error(`LangSmith answered with status ${response.status}`);
  };
  return { post };
}

/** Minimal shape of a LangSmith run payload we build from spans. */
interface LangSmithRun {
  id: string;
  trace_id: string;
  dotted_order: string;
  parent_run_id?: string;
  name: string;
  run_type: string;
  start_time: string;
  end_time?: string;
  error?: string;
  inputs?: Record<string, unknown>;
  outputs?: Record<string, unknown>;
  extra?: { metadata?: Record<string, unknown>; events?: unknown[] };
  session_name?: string;
}

/** What is only known when a run ends. Sent as a whole: LangSmith replaces a field, it does not merge it. */
type RunPatch = Pick<LangSmithRun, 'id' | 'trace_id' | 'dotted_order' | 'parent_run_id' | 'inputs' | 'outputs' | 'error' | 'extra' | 'end_time'>;

/** Runs that go out in one request. */
interface Batch {
  post: Map<string, LangSmithRun>;
  patch: RunPatch[];
}

/** LangSmith takes inputs and outputs as objects. */
function asFields(value: unknown, key: string): Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, unknown>) : { [key]: value };
}

/** LangSmith run_type values keyed by our SpanKind. */
function toRunType(kind: SpanKind): string {
  switch (kind) {
    case 'llm':
    case 'embedding':
      return 'llm';
    case 'tool':
      return 'tool';
    case 'retrieval':
      return 'retriever';
    case 'agent':
    case 'workflow':
      return 'chain';
    default:
      return 'chain';
  }
}

/** LangSmith reads six digits after the seconds: three of the clock, three of these. */
function pad(n: number): string {
  return (n % 1000).toString().padStart(3, '0');
}

/** True for http://localhost, 127.0.0.0/8 and ::1 — the only safe plaintext hosts. */
function isLoopbackEndpoint(url: string): boolean {
  let host: string;
  try {
    host = new URL(url).hostname.toLowerCase().replace(/^\[|\]$/g, '');
  } catch {
    return false;
  }
  return host === 'localhost' || host === '::1' || /^127\.\d+\.\d+\.\d+$/.test(host);
}

/**
 * LangSmith orders sibling runs by a "dotted_order" string built from the run
 * start time and id. We keep a monotonic sequence per trace so ordering is
 * stable even when spans start within the same millisecond.
 */
function dottedSegment(date: Date, seq: number, id: string): string {
  const iso = date.toISOString().replace(/[-:]/g, '').replace('.', '').replace('Z', '');
  return `${iso}${pad(seq)}Z${id}`;
}

export class LangSmithObservabilityAdapter implements ObservabilityAdapter {
  readonly name = 'langsmith';

  /** This adapter has a real delivery implementation. */
  readonly delivers: boolean = true;

  /**
   * True only when a validated HTTP client exists. A missing API key, or a
   * non-http(s) endpoint, leaves this false so callers are never told their
   * traces are delivered when they are not.
   */
  get isEnabled(): boolean {
    return this.client != null;
  }

  private client: HttpClient | null = null;
  private endpoint: string = DEFAULT_ENDPOINT;
  private project?: string;
  private memory: MemoryObservabilityAdapter;
  private config!: ObservabilityToolConfig;

  /** The runs that have not ended. */
  private runs: Map<string, LangSmithRun> = new Map();
  private seqByTrace: Map<string, number> = new Map();
  private dottedBySpan: Map<string, string> = new Map();
  private spansByTrace: Map<string, string[]> = new Map();
  /** The batch that still takes runs: the last one waiting. */
  private batch?: Batch;
  private waiting = 0;
  private queue: Promise<void> = Promise.resolve();
  private deliveryErrors = 0;

  constructor(config?: ObservabilityToolConfig) {
    setHidden(this, { config: config || { name: 'langsmith' } });
    this.memory = new MemoryObservabilityAdapter({ maxTraces: 100 });
  }

  async initialize(): Promise<void> {
    const apiKey =
      this.config.apiKey || process.env.LANGSMITH_API_KEY || process.env.LANGCHAIN_API_KEY;
    if (!apiKey) {
      // No credentials: stay disabled and record to memory only. This is the
      // honest "configured but not delivering" state the issue calls out.
      this.client = null;
      return;
    }

    const rawEndpoint =
      this.config.baseUrl ||
      process.env.LANGSMITH_ENDPOINT ||
      process.env.LANGCHAIN_ENDPOINT ||
      DEFAULT_ENDPOINT;
    if (!/^https?:\/\//i.test(rawEndpoint)) {
      // SR-003: only http(s) schemes are accepted for self-hosted URLs.
      console.warn(
        `[OBSERVABILITY] Ignoring LangSmith endpoint "${rawEndpoint}": only http(s) URLs are supported. ` +
          'Delivery is disabled; traces are recorded in memory only.'
      );
      this.client = null;
      return;
    }
    // SR-003: the API key travels in an x-api-key header, so a plaintext http://
    // endpoint would leak the credential to any on-path observer. Allow http
    // only for loopback hosts (local self-hosted dev); require https otherwise.
    if (/^http:\/\//i.test(rawEndpoint) && !isLoopbackEndpoint(rawEndpoint)) {
      console.warn(
        `[OBSERVABILITY] Refusing LangSmith endpoint "${rawEndpoint}": the API key must not be sent over ` +
          'plaintext http to a non-local host. Use https (or an http://localhost endpoint). ' +
          'Delivery is disabled; traces are recorded in memory only.'
      );
      this.client = null;
      return;
    }
    this.endpoint = rawEndpoint.replace(/\/$/, '');
    this.project =
      this.config.projectId || process.env.LANGSMITH_PROJECT || process.env.LANGCHAIN_PROJECT;

    this.client = createHttpClient(this.endpoint, apiKey);
  }

  async shutdown(): Promise<void> {
    await this.flush();
    // Dropping the client makes isEnabled report false again, so a cached
    // instance never advertises a torn-down transport as live.
    this.client = null;
    await this.memory.shutdown();
  }

  private nextSeq(traceId: string): number {
    const n = (this.seqByTrace.get(traceId) || 0) + 1;
    this.seqByTrace.set(traceId, n);
    return n;
  }

  /** The batch to add to, or none when too much is waiting already. */
  private openBatch(): Batch | undefined {
    if (this.batch && this.batch.post.size + this.batch.patch.length < MAX_BATCH) return this.batch;
    if (this.waiting >= MAX_WAITING) {
      this.deliveryErrors++;
      return undefined;
    }
    const batch: Batch = (this.batch = { post: new Map(), patch: [] });
    this.waiting++;
    this.queue = this.queue.then(() => this.sendBatch(batch));
    return batch;
  }

  private async sendBatch(batch: Batch): Promise<void> {
    if (this.batch === batch) this.batch = undefined;
    const { patch } = batch;
    const post = [...batch.post.values()];
    try {
      await this.client?.post('/runs/batch', { post, patch });
    } catch {
      // Later batches still try, and flush() reports what was not delivered.
      this.deliveryErrors += post.length + patch.length;
    } finally {
      this.waiting--;
    }
  }

  /** Send what a run gained since it was posted, and drop it so that long processes stay bounded. */
  private endRun(runId: string, status: SpanStatus | undefined, failure: string, attributes?: Record<string, unknown>): void {
    const run = this.runs.get(runId);
    if (!run) return;
    if (attributes) this.addAttributes(run, attributes);
    const { id, trace_id, dotted_order, parent_run_id, inputs, outputs, error, extra } = run;
    const patch: RunPatch = {
      id, trace_id, dotted_order, parent_run_id, inputs, outputs, extra,
      error: error ?? (status === 'failed' ? failure : status === 'cancelled' ? 'cancelled' : undefined),
      end_time: new Date().toISOString()
    };
    const batch = this.openBatch();
    const unsent = batch?.post.get(id);
    if (unsent) batch!.post.set(id, { ...unsent, ...patch });
    else batch?.patch.push(patch);
    this.runs.delete(runId);
  }

  private addAttributes(run: LangSmithRun, attributes: Record<string, unknown>): void {
    const { input, output, ...metadata } = attributes;
    if (input !== undefined) run.inputs = { ...run.inputs, ...asFields(input, 'input') };
    if (output !== undefined) run.outputs = { ...run.outputs, ...asFields(output, 'output') };
    run.extra = { ...run.extra, metadata: { ...run.extra?.metadata, ...metadata } };
  }

  startTrace(
    name: string,
    metadata?: Record<string, unknown>,
    attribution?: AttributionContext
  ): TraceContext {
    const memoryCtx = this.memory.startTrace(name, metadata, attribution);
    const traceId = memoryCtx.traceId;

    if (this.client) {
      const now = new Date();
      const dotted = dottedSegment(now, this.nextSeq(traceId), traceId);
      this.dottedBySpan.set(traceId, dotted);
      const run: LangSmithRun = {
        id: traceId,
        trace_id: traceId,
        dotted_order: dotted,
        name,
        run_type: 'chain',
        start_time: now.toISOString(),
        session_name: this.project,
        extra: {
          metadata: {
            ...(metadata || {}),
            userId: attribution?.userId,
            sessionId: attribution?.sessionId,
            agentId: attribution?.agentId
          }
        }
      };
      this.runs.set(traceId, run);
      this.spansByTrace.set(traceId, []);
      this.post(run);
    }

    return {
      traceId,
      startSpan: (spanName: string, kind: SpanKind, parentId?: string) =>
        this.startSpan(traceId, spanName, kind, parentId),
      end: (status?: SpanStatus) => this.endTrace(traceId, status)
    };
  }

  endTrace(traceId: string, status?: SpanStatus): void {
    this.memory.endTrace(traceId, status);
    this.endRun(traceId, status, 'trace failed');
    for (const id of [traceId, ...(this.spansByTrace.get(traceId) ?? [])]) this.dottedBySpan.delete(id);
    this.spansByTrace.delete(traceId);
    this.seqByTrace.delete(traceId);
  }

  startSpan(traceId: string, name: string, kind: SpanKind, parentId?: string): SpanContext {
    const memoryCtx = this.memory.startSpan(traceId, name, kind, parentId);
    const spanId = memoryCtx.spanId;

    if (this.client) {
      const now = new Date();
      const parentDotted = this.dottedBySpan.get(parentId || traceId) || '';
      const segment = dottedSegment(now, this.nextSeq(traceId), spanId);
      const dotted = parentDotted ? `${parentDotted}.${segment}` : segment;
      this.dottedBySpan.set(spanId, dotted);
      const run: LangSmithRun = {
        id: spanId,
        trace_id: traceId,
        dotted_order: dotted,
        parent_run_id: parentId || traceId,
        name,
        run_type: toRunType(kind),
        start_time: now.toISOString(),
        session_name: this.project
      };
      this.runs.set(spanId, run);
      this.spansByTrace.get(traceId)?.push(spanId);
      this.post(run);
    }

    const self = this;
    return {
      spanId,
      traceId,
      addEvent(eventName: string, attributes?: Record<string, unknown>): void {
        self.addEvent(spanId, eventName, attributes);
      },
      setAttributes(attributes: Record<string, unknown>): void {
        const run = self.runs.get(spanId);
        if (run) self.addAttributes(run, attributes);
      },
      setProviderMetadata(metadata: ProviderMetadata): void {
        const run = self.runs.get(spanId);
        if (!run) return;
        // The `ls_` names and `usage_metadata` are what LangSmith counts tokens and cost by.
        self.addAttributes(run, { ...metadata, ls_provider: metadata.provider, ls_model_name: metadata.model, ls_model_type: 'chat' });
        if (metadata.totalTokens === undefined) return;
        run.outputs = {
          ...run.outputs,
          usage_metadata: {
            input_tokens: metadata.promptTokens ?? 0,
            output_tokens: metadata.completionTokens ?? 0,
            total_tokens: metadata.totalTokens
          }
        };
      },
      recordError(error: Error): void {
        self.recordError(spanId, error);
      },
      end(status?: SpanStatus): void {
        self.endSpan(spanId, status);
      }
    };
  }

  endSpan(spanId: string, status?: SpanStatus, attributes?: Record<string, unknown>): void {
    this.memory.endSpan(spanId, status, attributes);
    this.endRun(spanId, status, 'span failed', attributes);
  }

  addEvent(spanId: string, name: string, attributes?: Record<string, unknown>): void {
    this.memory.addEvent(spanId, name, attributes);
    const run = this.runs.get(spanId);
    if (run) {
      // LangSmith has no first-class "event" on a run, so they are sent in
      // extra.events when the run ends, where they are visible alongside the
      // span. Without this the registry's events:true claim would be dishonest.
      const event = { name, time: new Date().toISOString(), attributes: attributes || {} };
      run.extra = { ...run.extra, events: [...(run.extra?.events ?? []), event] };
    }
  }

  recordError(spanId: string, error: Error): void {
    this.memory.recordError(spanId, error);
    const run = this.runs.get(spanId);
    if (run) run.error = error.message;
  }

  async flush(): Promise<void> {
    if (!this.client) {
      // No client means nothing was ever sent. Resolving quietly would promise
      // a delivery that did not happen.
      console.warn(
        '[OBSERVABILITY] flush() on the "langsmith" adapter delivered nothing: no API key was ' +
          'configured, so no client was created. Set LANGSMITH_API_KEY to enable delivery.'
      );
      return;
    }
    await this.queue;
    if (this.deliveryErrors > 0) {
      // Honest degradation: a configured, "enabled" client still may not have
      // delivered everything (bad key, network, 4xx/5xx). Surface it rather than
      // letting flush() imply a clean delivery.
      const failed = this.deliveryErrors;
      this.deliveryErrors = 0;
      console.warn(
        `[OBSERVABILITY] flush() on the "langsmith" adapter completed with ${failed} failed ` +
          'run update(s): some traces were NOT delivered to LangSmith. Check the API key, endpoint ' +
          'and network connectivity.'
      );
    }
  }

  /** The run as it is now: what is added later goes with its end. */
  private post(run: LangSmithRun): void {
    this.openBatch()?.post.set(run.id, { ...run });
  }
}
