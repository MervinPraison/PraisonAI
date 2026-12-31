/**
 * Langfuse Observability Integration, for spans recorded by hand. Spans go to
 * Langfuse over OpenTelemetry once they have ended, metrics as scores. To trace
 * agents, use `createObservabilityAdapter('langfuse')`.
 */

import { BaseObservabilityProvider, Span, TraceContext, LogEntry, Metric } from './base';
import { flushBeforeExit, type ExitFlush } from '../../utils/exit-flush';
import { timerDelay } from '../../utils/timers';
import { setHidden } from '../../utils/hidden';
import type { OtlpExporter } from '../../observability/otlp/exporter';

/** A server that does not answer must not hold up the end of the program. */
const SEND_TIMEOUT_MS = 10_000;
/** Scores kept while the server cannot be reached; the oldest go first. */
const MAX_SCORES = 1_000;
/** Traces whose name is remembered for the spans below the first. */
const MAX_TRACES = 1_000;

export interface LangfuseConfig {
  publicKey: string;
  secretKey: string;
  baseUrl?: string;
  flushAt?: number;
  flushInterval?: number;
}

/** An id as OpenTelemetry has them: hexadecimal, 32 digits for a trace and 16 for a span. Always the same for the same id. */
function hexId(id: string, digits: 16 | 32): string {
  const plain = id.replace(/-/g, '').toLowerCase();
  // The end of our own ids is random; the start can be the time.
  if (/^[0-9a-f]+$/.test(plain) && plain.length >= digits && /[^0]/.test(plain.slice(-digits))) return plain.slice(-digits);
  let result = '';
  for (let part = 0; result.length < digits; part++) {
    let hash = 0x811c9dc5 ^ part;
    for (let i = 0; i < id.length; i++) hash = Math.imul(hash ^ id.charCodeAt(i), 0x01000193);
    result += (hash >>> 0).toString(16).padStart(8, '0');
  }
  return result;
}

export class LangfuseObservabilityProvider extends BaseObservabilityProvider {
  private readonly config!: Required<LangfuseConfig>;
  private sender?: Promise<{ exporter: OtlpExporter; lib: SendingCode }>;
  private readonly traces = new Map<string, { name: string; metadata?: Record<string, any> }>();
  private scores: Array<{ id: string; type: 'score-create'; timestamp: string; body: Record<string, unknown> }> = [];
  private sendingScores?: Promise<void>;
  private warnedAboutTrace = false;
  private droppedScores = 0;
  private flushTimer?: ReturnType<typeof setInterval>;
  private exitFlush?: ExitFlush;

  constructor(config: LangfuseConfig) {
    super('LangfuseObservability');
    setHidden(this, {
      config: {
        ...config,
        baseUrl: (config.baseUrl || 'https://cloud.langfuse.com').replace(/\/+$/, ''),
        flushAt: config.flushAt || 20,
        flushInterval: config.flushInterval || 10000,
      },
    });
    // Spans have a timer of their own, in the exporter.
    this.flushTimer = setInterval(() => void this.sendScores(), timerDelay(this.config.flushInterval));
    // Telemetry must not keep a finished program running
    (this.flushTimer as { unref?: () => void }).unref?.();
    this.exitFlush = flushBeforeExit(() => this.flush());
  }

  startSpan(name: string, attributes?: Record<string, any>, parentContext?: TraceContext): Span {
    const span = this.createSpan(name, attributes, parentContext);
    if (!parentContext) {
      this.traces.set(span.traceId, { name, metadata: attributes });
      if (this.traces.size > MAX_TRACES) this.traces.delete(this.traces.keys().next().value!);
    }
    return span;
  }

  /** Sends the span. Langfuse cannot change one that it has, so only the first call for a span counts. */
  endSpan(span: Span, status: 'ok' | 'error' = 'ok', error?: Error): void {
    if (span.endTime !== undefined) return;
    span.endTime = Date.now();
    span.status = status;
    this.send(span.name, 'custom', {
      traceId: span.traceId, spanId: span.id, parentId: span.parentId, start: span.startTime, end: span.endTime,
      attributes: span.attributes, failed: status === 'error', message: error?.message,
    });
  }

  addSpanEvent(span: Span, name: string, attributes?: Record<string, any>): void {
    const timestamp = Date.now();
    span.events.push({ name, timestamp, attributes });
    this.send(name, 'event', { traceId: span.traceId, parentId: span.id, start: timestamp, end: timestamp, attributes });
  }

  /** An entry becomes an event of its trace. One without a `traceId` is not sent. */
  log(entry: LogEntry): void {
    if (!entry.traceId) return;
    this.send(`log:${entry.level}`, 'event', {
      traceId: entry.traceId, parentId: entry.spanId, start: entry.timestamp, end: entry.timestamp,
      attributes: { message: entry.message, ...entry.attributes },
    });
  }

  /** A metric becomes a score, which Langfuse keeps only for a trace: give the metric a `traceId`. */
  recordMetric(metric: Metric): void {
    if (!metric.traceId) {
      if (!this.warnedAboutTrace) console.warn(`[OBSERVABILITY] The metric "${metric.name}" is not sent to langfuse: it has no traceId. Langfuse keeps a score only for a trace.`);
      this.warnedAboutTrace = true;
      return;
    }
    const id = this.generateId();
    const timestamp = new Date(metric.timestamp).toISOString();
    this.scores.push({
      id, type: 'score-create', timestamp,
      body: {
        id, timestamp, traceId: hexId(metric.traceId, 32), ...(metric.spanId ? { observationId: hexId(metric.spanId, 16) } : {}),
        name: metric.name, value: metric.value, dataType: 'NUMERIC', ...(metric.tags ? { metadata: { ...metric.tags } } : {}),
      },
    });
    this.trimScores();
    this.exitFlush?.arm();
    if (this.scores.length === this.config.flushAt) void this.sendScores();
  }

  /** Send what has ended. Warns when something did not arrive. */
  async flush(): Promise<void> {
    await Promise.all([this.sender?.then(({ exporter }) => exporter.flush()), this.sendScores()]);
  }

  async shutdown(): Promise<void> {
    clearInterval(this.flushTimer);
    this.exitFlush?.cancel();
    await this.flush();
  }

  /** The code that sends is only loaded by a program that records something. */
  private connect(): Promise<{ exporter: OtlpExporter; lib: SendingCode }> {
    return (this.sender ??= loadSendingCode().then((lib) => {
      const { publicKey, secretKey, baseUrl, flushAt, flushInterval } = this.config;
      if (/^http:\/\/[^/]/i.test(baseUrl) && lib.refusedEndpoint(baseUrl)) {
        console.warn(`[OBSERVABILITY] Keys and traces go to langfuse at "${baseUrl}" without encryption. Use https unless that network is your own.`);
      }
      const exporter = new lib.OtlpExporter({
        name: 'langfuse', url: baseUrl + lib.LANGFUSE_TRACES_PATH, headers: lib.langfuseHeaders(publicKey, secretKey),
        notFound: lib.LANGFUSE_NOT_FOUND, batchSize: flushAt, flushInterval,
      });
      return { exporter, lib };
    }));
  }

  private send(name: string, kind: 'custom' | 'event', of: {
    traceId: string; spanId?: string; parentId?: string; start: number; end: number; attributes?: Record<string, any>; failed?: boolean; message?: string;
  }): void {
    const trace = this.traces.get(of.traceId);
    const attributes = { ...of.attributes };
    void this.connect().then(({ exporter, lib: { langfuseNames, keyValues } }) => {
      exporter.add({
        traceId: hexId(of.traceId, 32),
        spanId: hexId(of.spanId ?? this.generateId(), 16),
        ...(of.parentId ? { parentSpanId: hexId(of.parentId, 16) } : {}),
        name,
        kind: 1,
        startTimeUnixNano: `${Math.round(of.start)}000000`,
        endTimeUnixNano: `${Math.round(of.end)}000000`,
        attributes: keyValues({
          ...langfuseNames.span(kind, trace?.name, trace?.metadata),
          ...langfuseNames.values(attributes),
          ...(of.failed ? langfuseNames.level('ERROR', of.message) : {}),
        }),
        droppedAttributesCount: 0, events: [], droppedEventsCount: 0, links: [], droppedLinksCount: 0,
        status: of.failed ? { code: 2, ...(of.message ? { message: of.message } : {}) } : { code: 0 },
      });
    }).catch((error) => {
      // Tracing must never end the program that it watches.
      console.warn(`[OBSERVABILITY] A span was not sent to langfuse: ${(error as Error)?.message ?? error}`);
    });
  }

  /** The oldest scores go first; how many is said by the next sending. */
  private trimScores(): void {
    const over = this.scores.length - MAX_SCORES;
    if (over <= 0) return;
    this.scores.splice(0, over);
    this.droppedScores += over;
  }

  private reportDropped(): void {
    if (!this.droppedScores) return;
    console.warn(`[OBSERVABILITY] ${this.droppedScores} metric(s) were NOT delivered to langfuse: more than ${MAX_SCORES} were waiting.`);
    this.droppedScores = 0;
  }

  private sendScores(): Promise<void> {
    // A pass with nothing to send is not kept, so that a score recorded next is not left to it
    if (!this.sendingScores && this.scores.length === 0) {
      this.reportDropped();
      return Promise.resolve();
    }
    return (this.sendingScores ??= this.postScores().finally(() => {
      this.sendingScores = undefined;
      this.reportDropped(); // those dropped while this pass was running
    }));
  }

  /** Scores still go to this address, in batches; it is only closed for traces. */
  private async postScores(): Promise<void> {
    this.reportDropped();
    while (this.scores.length > 0) {
      const batch = this.scores.splice(0, 100);
      let problem = '';
      let lost = 0;
      try {
        const { lib } = await this.connect();
        const response = await fetch(`${this.config.baseUrl}/api/public/ingestion`, {
          method: 'POST',
          headers: { ...lib.langfuseHeaders(this.config.publicKey, this.config.secretKey), 'Content-Type': 'application/json' },
          body: JSON.stringify({ batch }),
          redirect: 'error',
          signal: AbortSignal.timeout(SEND_TIMEOUT_MS),
        });
        if (response.status === 429 || response.status >= 500) {
          problem = `the server answered with status ${response.status}`;
        } else if (!response.ok) {
          problem = `the server answered with status ${response.status}`;
          lost = batch.length;
        } else {
          // The status is 207 also when every score was refused.
          const { errors = [] } = (await response.json().catch(() => ({}))) as { errors?: Array<{ status?: number }> };
          lost = errors.length;
          if (lost > 0) problem = `the server refused them (${errors[0].status})`;
        }
      } catch (error) {
        problem = (error as Error).name === 'TimeoutError' ? 'the server did not answer in time' : 'the server could not be reached';
      }
      if (!problem) continue;
      if (lost > 0) {
        console.warn(`[OBSERVABILITY] ${lost} metric(s) were NOT delivered to langfuse: ${problem}.`);
        continue;
      }
      // They have ids, so sending them again is safe. The next flush tries, not the next metric.
      this.scores = [...batch, ...this.scores];
      this.trimScores();
      this.reportDropped();
      console.warn(`[OBSERVABILITY] ${this.scores.length} metric(s) wait for langfuse: ${problem}.`);
      return;
    }
  }
}

async function loadSendingCode() {
  const [exporter, encode, endpoint, langfuse] = await Promise.all([
    import('../../observability/otlp/exporter'), import('../../observability/otlp/encode'),
    import('../../observability/otlp/endpoint'), import('../../observability/otlp/langfuse'),
  ]);
  return { ...exporter, ...encode, ...endpoint, ...langfuse };
}
type SendingCode = Awaited<ReturnType<typeof loadSendingCode>>;

export function createLangfuseObservability(config: LangfuseConfig): LangfuseObservabilityProvider {
  return new LangfuseObservabilityProvider(config);
}
