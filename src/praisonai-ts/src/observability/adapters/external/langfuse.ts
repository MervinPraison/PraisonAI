/**
 * Langfuse Observability Adapter
 * Integrates with Langfuse for production observability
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
import { optionalImport } from '../../../utils/optional-import';
import { setHidden } from '../../../utils/hidden';

// Type stub for langfuse (optional dependency)
type LangfuseClient = {
  trace: (opts: any) => any;
  shutdownAsync: () => Promise<void>;
  flushAsync: () => Promise<void>;
};

/**
 * Langfuse Observability Adapter
 * Wraps Langfuse SDK for trace/span management
 */
export class LangfuseObservabilityAdapter implements ObservabilityAdapter {
  readonly name = 'langfuse';

  /**
   * Langfuse is the one external adapter with real delivery, but delivery only
   * happens once initialize() has successfully constructed a client from the
   * optional `langfuse` SDK. Until then (and forever, if the SDK is not
   * installed) every span goes to the in-memory adapter and nowhere else, so
   * `isEnabled` is derived from the live client rather than hardcoded true.
   */
  get isEnabled(): boolean {
    return this.client != null;
  }

  /** This adapter can deliver, unlike the adapters in ./undelivered.ts. */
  readonly delivers: boolean = true;

  
  /** Batches that Langfuse did not take, so far. */
  failedDeliveries = 0;
  private reported = 0;

  private client: any;
  /** What has to be done before anything is sent. */
  private missing = 'install the SDK with: npm install langfuse';
  private memory: MemoryObservabilityAdapter;
  private config!: ObservabilityToolConfig;
  private traces: Map<string, any> = new Map();
  private spans: Map<string, any> = new Map();
  
  constructor(config?: ObservabilityToolConfig) {
    setHidden(this, { config: config || { name: 'langfuse' } });
    this.memory = new MemoryObservabilityAdapter({ maxTraces: 100 });
  }
  
  async initialize(): Promise<void> {
    const secretKey = this.config.apiKey || process.env.LANGFUSE_SECRET_KEY;
    const publicKey = process.env.LANGFUSE_PUBLIC_KEY;
    if (!secretKey || !publicKey) {
      // The SDK makes a client without keys too, which then sends nothing.
      const missing = [!publicKey && 'LANGFUSE_PUBLIC_KEY', !secretKey && 'LANGFUSE_SECRET_KEY'].filter(Boolean).join(' and ');
      this.missing = `set ${missing}`;
      console.warn(`[OBSERVABILITY] The "langfuse" adapter sends nothing yet: ${this.missing}. Traces are held in memory only.`);
      return;
    }
    try {
      // Dynamic import for optional dependency
      const langfuseModule = await optionalImport<any>('langfuse', () => import('langfuse' as string));
      const Langfuse = langfuseModule.Langfuse || langfuseModule.default;
      this.client = new Langfuse({
        secretKey,
        publicKey,
        baseUrl: this.config.baseUrl || process.env.LANGFUSE_HOST || process.env.LANGFUSE_BASE_URL,
      });
      // A batch that failed comes as an error object, other warnings as text.
      this.client.on?.('warning', (warning: unknown) => { if (warning instanceof Error) this.failedDeliveries++; });
    } catch (error) {
      console.warn('Langfuse SDK not available, falling back to memory adapter');
      this.client = null;
    }
  }
  
  async shutdown(): Promise<void> {
    if (this.client) {
      await this.client.shutdownAsync();
      // Clearing the client is what makes isEnabled report false again: a shut
      // adapter has no live transport, so it must not keep claiming delivery.
      // The factory caches adapters, so a stale non-null client here would let
      // a reused instance advertise a terminated connection as enabled.
      this.client = null;
    }
  }
  
  startTrace(
    name: string, 
    metadata?: Record<string, unknown>,
    attribution?: AttributionContext
  ): TraceContext {
    const memoryCtx = this.memory.startTrace(name, metadata, attribution);
    
    if (this.client) {
      const trace = this.client.trace({
        name,
        metadata,
        userId: attribution?.userId,
        sessionId: attribution?.sessionId,
        tags: attribution?.agentId ? [`agent:${attribution.agentId}`] : undefined,
      });
      this.traces.set(memoryCtx.traceId, trace);
    }
    
    return {
      traceId: memoryCtx.traceId,
      startSpan: (spanName: string, kind: SpanKind, parentId?: string) => {
        return this.startSpan(memoryCtx.traceId, spanName, kind, parentId);
      },
      end: (status?: SpanStatus) => {
        this.endTrace(memoryCtx.traceId, status);
      }
    };
  }
  
  endTrace(traceId: string, status?: SpanStatus): void {
    this.memory.endTrace(traceId, status);
    // Langfuse traces auto-complete
    this.traces.delete(traceId);
  }
  
  startSpan(
    traceId: string, 
    name: string, 
    kind: SpanKind, 
    parentId?: string
  ): SpanContext {
    const memoryCtx = this.memory.startSpan(traceId, name, kind, parentId);
    
    if (this.client) {
      const trace = this.traces.get(traceId);
      if (trace) {
        const parentSpan = parentId ? this.spans.get(parentId) : null;
        const span = kind === 'llm' 
          ? (parentSpan || trace).generation({ name })
          : (parentSpan || trace).span({ name });
        this.spans.set(memoryCtx.spanId, span);
      }
    }
    
    const self = this;
    return {
      spanId: memoryCtx.spanId,
      traceId,
      addEvent(eventName: string, attributes?: Record<string, unknown>): void {
        self.addEvent(memoryCtx.spanId, eventName, attributes);
      },
      setAttributes(attributes: Record<string, unknown>): void {
        const span = self.spans.get(memoryCtx.spanId);
        if (span) {
          const { input, output, ...metadata } = attributes;
          span.update({
            ...(input !== undefined ? { input } : {}),
            ...(output !== undefined ? { output } : {}),
            ...(Object.keys(metadata).length > 0 ? { metadata } : {}),
          });
        }
      },
      setProviderMetadata(metadata: ProviderMetadata): void {
        const span = self.spans.get(memoryCtx.spanId);
        if (span && span.update) {
          span.update({
            model: metadata.model,
            usage: metadata.totalTokens ? {
              promptTokens: metadata.promptTokens,
              completionTokens: metadata.completionTokens,
              totalTokens: metadata.totalTokens,
            } : undefined,
            metadata: {
              provider: metadata.provider,
              latencyMs: metadata.latencyMs,
              finishReason: metadata.finishReason,
              retryCount: metadata.retryCount,
            }
          });
        }
      },
      recordError(error: Error): void {
        self.recordError(memoryCtx.spanId, error);
      },
      end(status?: SpanStatus): void {
        self.endSpan(memoryCtx.spanId, status);
      }
    };
  }
  
  endSpan(
    spanId: string, 
    status?: SpanStatus, 
    attributes?: Record<string, unknown>
  ): void {
    this.memory.endSpan(spanId, status, attributes);
    
    const span = this.spans.get(spanId);
    if (span) {
      span.end({
        level: status === 'failed' ? 'ERROR' : status === 'cancelled' ? 'WARNING' : undefined,
        metadata: attributes,
      });
      this.spans.delete(spanId);
    }
  }
  
  addEvent(spanId: string, name: string, attributes?: Record<string, unknown>): void {
    this.memory.addEvent(spanId, name, attributes);
    
    const span = this.spans.get(spanId);
    if (span) {
      span.event({ name, metadata: attributes });
    }
  }
  
  recordError(spanId: string, error: Error): void {
    this.memory.recordError(spanId, error);
    
    const span = this.spans.get(spanId);
    if (span) {
      span.update({
        level: 'ERROR',
        statusMessage: error.message,
      });
    }
  }
  
  async flush(): Promise<void> {
    if (this.client) {
      await this.client.flushAsync();
      // The client sends a full batch by itself, and `flushAsync()` does not wait for one that is under way.
      await Promise.all(Object.values(this.client.pendingIngestionPromises ?? {}));
      const failed = this.failedDeliveries - this.reported;
      this.reported = this.failedDeliveries;
      if (failed > 0) {
        console.warn(`[OBSERVABILITY] ${failed} batch(es) of traces were NOT delivered to langfuse. Check the keys, LANGFUSE_HOST and the network.`);
      }
      return;
    }
    // No client means nothing was ever sent. Resolving quietly here would
    // promise a delivery that did not happen.
    console.warn(
      `[OBSERVABILITY] flush() on the "langfuse" adapter delivered nothing: no client was created; ${this.missing}.`
    );
  }
}
