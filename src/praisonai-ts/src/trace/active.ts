/**
 * The hook between a run and tracing.
 *
 * Agents, model calls, tools, handoffs, teams and workflows go through
 * {@link traced}. It costs one check while no tracing is switched on, and the
 * tracer itself is only loaded by the module that switches it on
 * (`setObservabilityAdapter`, `initOpenTelemetry`).
 */

import type { LLMProvider } from '../llm/providers/types';
import type { AgentEventSink, SpanInfo, TracedAgent, Tracer } from '../observability/tracer';
import type { SpanKind } from '../observability/types';

let tracer: Tracer | null = null;

/** The tracer in use; `null` while tracing is off. */
export function activeTracer(): Tracer | null {
  return tracer;
}

export function setActiveTracer(next: Tracer | null): void {
  tracer = next;
}

/** Run `run` inside a span. `info` is only asked for while tracing is on. */
export function traced<T>(kind: SpanKind, name: string, info: () => SpanInfo<T>, run: () => Promise<T>): Promise<T> {
  return tracer ? tracer.span(kind, name, info(), run) : run();
}

/** One turn of an agent; `run` gets the event sink to use in place of `onEvent`. */
export function tracedTurn<T>(
  agent: TracedAgent,
  input: unknown,
  onEvent: AgentEventSink | undefined,
  signal: AbortSignal | undefined,
  run: (onEvent?: AgentEventSink) => Promise<T>,
): Promise<T> {
  return tracer ? tracer.agent(agent, input, onEvent, signal, run) : run(onEvent);
}

/** `provider` itself while tracing is off, else one that records each request. */
export function tracedProvider<P extends LLMProvider>(provider: P): P {
  return tracer ? tracer.provider(provider) : provider;
}
