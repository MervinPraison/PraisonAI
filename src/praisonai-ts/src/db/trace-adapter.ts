/**
 * Keeps traces in the database of `db("...")`:
 *
 *   const database = db('sqlite:./data.db');
 *   setObservabilityAdapter(createDbTraceAdapter(database));
 *
 * From then on every agent, team and workflow run is a row in `traces`, and each
 * model call, tool call and handoff in it a row in `spans`. Like every tracing
 * target it gets names, times and token counts; prompts and answers only on
 * request (`setObservabilityAdapter(adapter, { recordInputs: true })`).
 */
import { MemoryObservabilityAdapter } from '../observability/adapters/memory';
import type { AttributionContext, ObservabilityAdapter, SpanStatus, TraceContext } from '../observability/types';
import { Logger } from '../utils/logger';
import type { DbAdapter, DbSpan } from './types';

const statusOf = (status: SpanStatus): DbSpan['status'] => (status === 'cancelled' ? 'failed' : status);

class DbTraceAdapter extends MemoryObservabilityAdapter implements ObservabilityAdapter {
  override readonly name = 'db';
  readonly delivers = true;
  private queue: Promise<void> = Promise.resolve();
  private reported = false;

  constructor(private readonly db: DbAdapter) {
    super({ maxTraces: 100 });
  }

  override startTrace(name: string, metadata: Record<string, unknown> = {}, attribution?: AttributionContext): TraceContext {
    const trace = super.startTrace(name, metadata, attribution);
    const { sessionId = '', runId, agentId } = attribution ?? {};
    const startedAt = Date.now();
    this.write(() => this.db.createTrace({
      id: trace.traceId, sessionId, runId, agentName: agentId, startedAt, status: 'running', metadata: { name, ...metadata },
    }));
    return trace;
  }

  override endSpan(spanId: string, status: SpanStatus = 'completed', attributes?: Record<string, unknown>): void {
    super.endSpan(spanId, status, attributes);
    const span = this.getSpan(spanId);
    if (!span) return;
    const { id, traceId, parentId, name, kind, startTime, endTime } = span;
    const extra = { ...span.providerMetadata, ...(status === 'cancelled' ? { cancelled: true } : {}), ...(span.error ? { error: span.error.message } : {}) };
    this.write(() => this.db.createSpan({
      id, traceId, parentId, name, startedAt: startTime, completedAt: endTime, status: statusOf(status),
      attributes: { kind, ...span.attributes, ...extra },
    }));
  }

  override endTrace(traceId: string, status: SpanStatus = 'completed'): void {
    super.endTrace(traceId, status);
    const completedAt = Date.now();
    this.write(() => this.db.updateTrace(traceId, { status: statusOf(status), completedAt }));
  }

  /** Resolves once everything so far is written. */
  override async flush(): Promise<void> {
    await this.queue;
  }

  override async shutdown(): Promise<void> {
    await this.flush();
    await super.shutdown();
  }

  private write(work: () => Promise<void>): void {
    this.queue = this.queue.then(work).catch(async (error) => {
      if (this.reported) return;
      this.reported = true;
      await Logger.warnAlways('A trace could not be saved in the database:', error);
    });
  }
}

/** A tracing target for `setObservabilityAdapter` that writes to `database`. */
export function createDbTraceAdapter(database: DbAdapter): ObservabilityAdapter {
  return new DbTraceAdapter(database);
}
