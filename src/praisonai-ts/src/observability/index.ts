/**
 * Observability Module - Unified tracing, logging, and metrics
 * 
 * Delivery status, as of this version:
 *
 * - Langfuse   - delivers, via the optional `langfuse` SDK. `isEnabled` is true
 *                only once initialize() has built a client from that SDK.
 * - LangSmith  - delivers over HTTP, once an API key is set.
 * - console    - prints traces locally (built-in).
 * - memory     - keeps traces in process (built-in).
 * - noop       - discards everything, and says so (`isEnabled === false`).
 *
 * LangWatch, Arize, Axiom, Braintrust, Helicone, Laminar, Maxim,
 * Patronus, Scorecard, SigNoz, Traceloop and Weave have adapter shells but NO
 * delivery: they record spans in memory and send nothing to the vendor. They
 * report `isEnabled === false`, warn on construction, and warn again on
 * flush(). Do not rely on them to get traces off the machine. See
 * `adapters/external/undelivered.ts`.
 * 
 * @example Basic usage
 * ```typescript
 * import { createObservabilityAdapter, setObservabilityAdapter } from 'praisonai';
 * 
 * // Enable observability. Always check isEnabled: an adapter with no delivery
 * // implementation reports false and will not send your traces anywhere.
 * const adapter = await createObservabilityAdapter('langfuse');
 * if (!adapter.isEnabled) {
 *   console.warn('traces will stay in memory only');
 * }
 * setObservabilityAdapter(adapter);
 * 
 * // From here on every agent run is a trace, with spans for its model calls,
 * // tool calls and handoffs, and for the tasks and steps of teams and workflows.
 * const agent = new Agent({ 
 *   instructions: "You are helpful"
 * });
 * await agent.chat('Hello');
 * await adapter.flush();
 * ```
 */

// Re-export types from types.ts
export type {
  SpanKind,
  SpanStatus,
  SpanData,
  SpanEvent,
  TraceData,
  TraceContext,
  SpanContext,
  ObservabilityAdapter,
  AttributionContext,
  ProviderMetadata,
  ObservabilityToolConfig,
  ObservabilityToolName,
  ObservabilityToolInfo
} from './types';

export {
  OBSERVABILITY_TOOLS,
  getObservabilityToolInfo,
  listObservabilityTools,
  hasObservabilityToolEnvVar
} from './types';

// Re-export adapters
export {
  NoopObservabilityAdapter,
  noopAdapter,
  MemoryObservabilityAdapter,
  createMemoryAdapter,
  ConsoleObservabilityAdapter,
  createConsoleAdapter,
  createObservabilityAdapter,
  clearAdapterCache
} from './adapters';

// Import types for global adapter
import type { ObservabilityAdapter } from './types';
import { MemoryObservabilityAdapter as MemoryAdapter, NoopObservabilityAdapter as NoopAdapter } from './adapters';
import { setTraceTarget, type TraceOptions } from './tracer';

export type { TraceOptions } from './tracer';

// Global observability instance
let globalAdapter: ObservabilityAdapter | null = null;

/**
 * Set the global observability adapter, and record every agent, team and
 * workflow run on it from now on. `noopAdapter` switches recording off.
 *
 * Prompts, answers, tool data and error texts are left out unless you ask for
 * them; credentials found in them are replaced by `[REDACTED]`.
 *
 * @example
 * ```typescript
 * setObservabilityAdapter(adapter, { recordInputs: true, recordOutputs: true });
 * ```
 */
export function setObservabilityAdapter(adapter: ObservabilityAdapter, options?: TraceOptions): void {
  globalAdapter = adapter;
  setTraceTarget('adapter', adapter instanceof NoopAdapter ? null : adapter, options);
}

/**
 * Get the global observability adapter (creates memory adapter if not set)
 */
export function getObservabilityAdapter(): ObservabilityAdapter {
  if (!globalAdapter) {
    globalAdapter = new MemoryAdapter();
  }
  return globalAdapter;
}

/**
 * Reset the global observability adapter (for testing)
 */
export function resetObservabilityAdapter(): void {
  globalAdapter = null;
  setTraceTarget('adapter', null);
}

/**
 * Create a trace helper function for easy integration
 */
export function trace(toolName: string = 'memory') {
  return {
    tool: toolName,
    async getAdapter() {
      const { createObservabilityAdapter } = await import('./adapters');
      return createObservabilityAdapter(toolName as any);
    }
  };
}
