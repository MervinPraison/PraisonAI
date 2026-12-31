/**
 * An OpenTelemetry-compatible tracer that sends its spans by OTLP over HTTP with
 * the built-in `fetch`: no OpenTelemetry package is needed.
 *
 * Spans are sent in the background, one batch at a time, and never hold up a
 * run. What cannot be delivered is counted, and `flush()` tells.
 */

import type { Span, SpanOptions, Tracer } from '../../ai/telemetry';
import { createAsyncStore } from '../../agent/run-scope';
import { flushBeforeExit, type ExitFlush } from '../../utils/exit-flush';
import { setHidden } from '../../utils/hidden';
import { timerDelay } from '../../utils/timers';
import { randomUUID } from '../../utils/uuid';
import { encodeProtobuf, keyValues, rejectedSpans, traceRequest, type OtlpSpan } from './encode';

export interface OtlpDestination {
  /** What a warning calls it. */
  name: string;
  /** The full address that takes traces, such as `https://api.example.com/v1/traces`. */
  url: string;
  headers?: Record<string, string>;
  /** Attributes of the program that runs, such as `service.name`. */
  resource?: Record<string, string | undefined>;
  /** Default: protobuf, which every OTLP backend takes except where its documentation says JSON. */
  format?: 'protobuf' | 'json';
  /** Said beside a status of 404. */
  notFound?: string;
  /** Most spans in a request. Default 512. */
  batchSize?: number;
  /** Longest wait before spans are sent, in milliseconds. Default 5000. */
  flushInterval?: number;
}

const TIMEOUT_MS = 10_000;
/** Spans kept while the backend is slower than the program, or cannot be reached. */
const MAX_WAITING = 5_000;
/** Prompts can be long; a backend refuses a request that is too large. */
const MAX_BATCH_CHARS = 2_000_000;
const MAX_RETRY_WAIT_MS = 5_000;
/** The answers that OTLP says to retry. */
const RETRY = new Set([429, 502, 503, 504]);
const KINDS = ['', 'internal', 'server', 'client', 'producer', 'consumer'];

/** What our own target passes besides the options of OpenTelemetry. */
interface StartOptions extends SpanOptions {
  parent?: unknown;
  /** Spans without a parent that belong together share this. */
  trace?: object;
}
type Context = { traceId: string; spanId: string };

const hex = () => randomUUID().replace(/-/g, '');
const nanos = () => `${Date.now()}000000`;

export class OtlpExporter implements Tracer {
  private readonly destination!: OtlpDestination;
  private readonly active = createAsyncStore<OtlpSpanRecorder>();
  private readonly traces = new WeakMap<object, string>();
  private waiting: Array<{ span: OtlpSpan; chars: number }> = [];
  private sending = false;
  /** Spans taken in, and spans that were sent or lost since. */
  private added = 0;
  private handled = 0;
  private flushes: Array<{ upTo: number; done: () => void }> = [];
  private timer?: ReturnType<typeof setTimeout>;
  private exit?: ExitFlush;
  private lost = 0;
  private reported = 0;
  private lastProblem = '';

  constructor(destination: OtlpDestination) {
    setHidden(this, { destination });
  }

  startSpan(name: string, options: StartOptions = {}): Span {
    const parent = (options.parent as OtlpSpanRecorder | undefined) ?? this.active?.getStore();
    return new OtlpSpanRecorder(name, options, this.contextFor(parent?.spanContext?.(), options.trace), parent?.spanContext?.().spanId, (span) => this.add(span));
  }

  startActiveSpan<T>(name: string, ...rest: any[]): T {
    const run = rest[rest.length - 1] as (span: Span) => T;
    const span = this.startSpan(name, rest.length > 1 ? rest[0] : undefined) as OtlpSpanRecorder;
    return this.active ? (this.active.run(span, () => run(span) as any) as T) : run(span);
  }

  /** Spans that did not arrive, so far. */
  get failedDeliveries(): number {
    return this.lost;
  }

  /** Send every span that has ended, and say so when some did not arrive. */
  async flush(): Promise<void> {
    const upTo = this.added;
    if (this.handled < upTo) {
      await new Promise<void>((done) => {
        this.flushes.push({ upTo, done });
        void this.send();
      });
    }
    const failed = this.lost - this.reported;
    this.reported = this.lost;
    if (failed > 0) {
      console.warn(`[OBSERVABILITY] ${failed} span(s) were NOT delivered to ${this.destination.name}: ${this.lastProblem}.`);
    }
  }

  async shutdown(): Promise<void> {
    await this.flush();
    this.exit?.cancel();
  }

  private contextFor(parent: Context | undefined, trace: object | undefined): Context {
    // The end of a UUID is random; the start can be the time.
    const spanId = hex().slice(16);
    if (parent) return { traceId: parent.traceId, spanId };
    const traceId = (trace && this.traces.get(trace)) ?? hex();
    if (trace) this.traces.set(trace, traceId);
    return { traceId, spanId };
  }

  /** Take in a span that has ended. */
  add(span: OtlpSpan): void {
    if (this.waiting.length >= MAX_WAITING) return this.fail(1, 'too many spans were waiting to be sent');
    this.waiting.push({ span, chars: JSON.stringify(span).length });
    this.added++;
    if (this.waiting.length >= this.batchSize) return void this.send();
    this.exit ??= flushBeforeExit(() => this.flush());
    this.exit.arm();
    if (this.timer) return;
    this.timer = setTimeout(() => void this.send(), timerDelay(this.destination.flushInterval ?? 5_000));
    // Tracing must not keep a finished program running.
    (this.timer as { unref?: () => void }).unref?.();
  }

  private get batchSize(): number {
    return Math.max(1, this.destination.batchSize ?? 512);
  }

  /** Send what waits, one batch after the other. */
  private async send(): Promise<void> {
    clearTimeout(this.timer);
    this.timer = undefined;
    if (this.sending) return;
    this.sending = true;
    while (this.waiting.length > 0) {
      let count = 0;
      for (let chars = 0; count < this.waiting.length && count < this.batchSize; count++) {
        chars += this.waiting[count].chars;
        if (count > 0 && chars > MAX_BATCH_CHARS) break;
      }
      await this.deliver(this.waiting.splice(0, count).map(({ span }) => span));
      this.handled += count;
      this.flushes = this.flushes.filter(({ upTo, done }) => upTo > this.handled || done());
    }
    this.sending = false;
  }

  private async deliver(spans: OtlpSpan[]): Promise<void> {
    const { url, headers, resource, format, notFound } = this.destination;
    try {
      const request = traceRequest({ ...resource, 'service.name': resource?.['service.name'] ?? 'praisonai' }, { name: 'praisonai' }, spans);
      const json = format === 'json';
      const init = {
        method: 'POST',
        headers: { ...headers, 'Content-Type': json ? 'application/json' : 'application/x-protobuf' },
        body: json ? JSON.stringify(request) : (encodeProtobuf(request) as BodyInit),
        // A redirect would take the key headers to another host.
        redirect: 'error' as const,
      };
      let response = await fetch(url, { ...init, signal: AbortSignal.timeout(TIMEOUT_MS) });
      if (RETRY.has(response.status)) {
        await response.body?.cancel();
        const seconds = Number(response.headers.get('retry-after') ?? 1);
        await new Promise((resolve) => setTimeout(resolve, Math.min(seconds >= 0 ? seconds * 1000 : 1000, MAX_RETRY_WAIT_MS)));
        response = await fetch(url, { ...init, signal: AbortSignal.timeout(TIMEOUT_MS) });
      }
      if (!response.ok) {
        await response.body?.cancel();
        return this.fail(spans.length, `the server answered with status ${response.status}${response.status === 404 && notFound ? `; ${notFound}` : ''}`);
      }
      const rejected = rejectedSpans(new Uint8Array(await response.arrayBuffer()), response.headers.get('content-type') ?? '');
      if (rejected > 0) this.fail(rejected, 'the server refused some spans');
    } catch (error) {
      const { name, cause } = error as { name?: string; cause?: { code?: string } };
      this.fail(spans.length, name === 'TimeoutError' ? 'the server did not answer in time' : `the server could not be reached${cause?.code ? ` (${cause.code})` : ''}`);
    }
  }

  private fail(count: number, reason: string): void {
    this.lost += count;
    this.lastProblem = reason;
  }
}

class OtlpSpanRecorder implements Span {
  private readonly attributes: Record<string, unknown>;
  private readonly startTime = nanos();
  private readonly events: OtlpSpan['events'] = [];
  private status: OtlpSpan['status'] = { code: 0 };
  private ended = false;

  constructor(
    private name: string,
    private readonly options: StartOptions,
    private readonly context: Context,
    private readonly parentSpanId: string | undefined,
    private readonly done: (span: OtlpSpan) => void,
  ) {
    this.attributes = { ...options.attributes };
  }

  spanContext(): Context & { traceFlags: number } {
    return { ...this.context, traceFlags: 1 };
  }

  updateName(name: string): this {
    this.name = name;
    return this;
  }

  setAttribute(key: string, value: unknown): this {
    this.attributes[key] = value;
    return this;
  }

  setAttributes(attributes: Record<string, unknown>): this {
    Object.assign(this.attributes, attributes);
    return this;
  }

  addEvent(name: string, attributes?: Record<string, unknown>): this {
    this.events.push({ timeUnixNano: nanos(), name, attributes: keyValues(attributes), droppedAttributesCount: 0 });
    return this;
  }

  recordException(error: Error): void {
    this.addEvent('exception', { 'exception.type': error.name, 'exception.message': error.message, 'exception.stacktrace': error.stack });
  }

  /** `code` is a word here, and a number in OpenTelemetry's own API. */
  setStatus(status: { code: unknown; message?: string }): this {
    const code = typeof status.code === 'number' ? status.code : ['unset', 'ok', 'error'].indexOf(String(status.code));
    this.status = { code: Math.max(0, code), ...(status.message ? { message: status.message } : {}) };
    return this;
  }

  isRecording(): boolean {
    return !this.ended;
  }

  end(): void {
    if (this.ended) return;
    this.ended = true;
    const { kind } = this.options as { kind?: unknown };
    this.done({
      ...this.context,
      ...(this.parentSpanId ? { parentSpanId: this.parentSpanId } : {}),
      name: this.name,
      // OpenTelemetry's API counts from 0 (internal), OTLP from 1.
      kind: typeof kind === 'number' ? kind + 1 : Math.max(1, KINDS.indexOf(String(kind))),
      startTimeUnixNano: this.startTime,
      endTimeUnixNano: nanos(),
      attributes: keyValues(this.attributes),
      droppedAttributesCount: 0,
      events: this.events,
      droppedEventsCount: 0,
      links: [],
      droppedLinksCount: 0,
      status: this.status,
    });
  }
}
