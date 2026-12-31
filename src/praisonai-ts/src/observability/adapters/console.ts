/**
 * Console Observability Adapter
 * Logs traces and spans to console for debugging
 */

import type { 
  TraceContext, 
  SpanContext, 
  SpanKind, 
  SpanStatus,
  AttributionContext
} from '../types';
import { MemoryObservabilityAdapter } from './memory';

/**
 * Console Observability Adapter
 * The memory adapter, with every operation logged to the console
 */
export class ConsoleObservabilityAdapter extends MemoryObservabilityAdapter {
  override readonly name = 'console';
  
  private verbose: boolean;
  
  constructor(options: { verbose?: boolean } = {}) {
    super();
    this.verbose = options.verbose ?? false;
  }
  
  override async initialize(): Promise<void> {
    console.log('[OBSERVABILITY] Console adapter initialized');
  }
  
  override async shutdown(): Promise<void> {
    console.log('[OBSERVABILITY] Console adapter shutdown');
    await super.shutdown();
  }
  
  override startTrace(
    name: string, 
    metadata?: Record<string, unknown>,
    attribution?: AttributionContext
  ): TraceContext {
    const ctx = super.startTrace(name, metadata, attribution);
    console.log(`[TRACE START] ${name}`, this.verbose ? { traceId: ctx.traceId, metadata, attribution } : '');
    return {
      traceId: ctx.traceId,
      startSpan: (spanName, kind, parentId) => this.startSpan(ctx.traceId, spanName, kind, parentId),
      end: (status) => this.endTrace(ctx.traceId, status),
    };
  }
  
  override endTrace(traceId: string, status?: SpanStatus): void {
    console.log(`[TRACE END] ${this.getTrace(traceId)?.name ?? traceId} - ${status || 'completed'}`);
    super.endTrace(traceId, status);
  }
  
  override startSpan(
    traceId: string, 
    name: string, 
    kind: SpanKind, 
    parentId?: string
  ): SpanContext {
    const ctx = super.startSpan(traceId, name, kind, parentId);
    console.log(`  [SPAN START] ${name} (${kind})`, this.verbose ? { spanId: ctx.spanId, parentId } : '');
    return {
      spanId: ctx.spanId,
      traceId,
      addEvent: (event, attributes) => this.addEvent(ctx.spanId, event, attributes),
      setAttributes: (attributes) => ctx.setAttributes(attributes),
      setProviderMetadata: (metadata) => ctx.setProviderMetadata(metadata),
      recordError: (error) => this.recordError(ctx.spanId, error),
      end: (status) => this.endSpan(ctx.spanId, status),
    };
  }
  
  override endSpan(
    spanId: string, 
    status?: SpanStatus, 
    attributes?: Record<string, unknown>
  ): void {
    super.endSpan(spanId, status, attributes);
    const span = this.getSpan(spanId);
    const took = span ? ` (${span.endTime! - span.startTime}ms)` : '';
    const details = span && { ...span.attributes, ...(span.providerMetadata && { model: span.providerMetadata }) };
    console.log(`  [SPAN END] ${span?.name ?? spanId} - ${status || 'completed'}${took}`, (this.verbose && (details ?? attributes)) || '');
  }
  
  override addEvent(spanId: string, name: string, attributes?: Record<string, unknown>): void {
    console.log(`    [EVENT] ${name}`, this.verbose && attributes ? attributes : '');
    super.addEvent(spanId, name, attributes);
  }
  
  override recordError(spanId: string, error: Error): void {
    console.error(`    [ERROR] ${error.message}`, this.verbose ? error.stack : '');
    super.recordError(spanId, error);
  }
}

export function createConsoleAdapter(options?: { verbose?: boolean }): ConsoleObservabilityAdapter {
  return new ConsoleObservabilityAdapter(options);
}
