/**
 * Records runs on an OpenTelemetry tracer, for `initOpenTelemetry()`.
 *
 * Names and attributes follow OpenTelemetry's conventions for generative AI
 * (`gen_ai.*`); what those have no name for is under `praisonai.*`.
 * `@opentelemetry/api` is optional and only handed in: without it, a tracer of
 * your own gets the parent as the second argument's `parent`.
 */

import type { Span, Tracer } from '../../ai/telemetry';
import type { TraceTarget } from '../tracer';
import type { ProviderMetadata, SpanContext, SpanKind } from '../types';

type Primitive = string | number | boolean;

/** What is used of `@opentelemetry/api`. */
export interface OtelApi {
  context: { active(): unknown };
  trace: { setSpan(context: any, span: any): unknown };
  SpanKind: { INTERNAL: number; CLIENT: number };
  SpanStatusCode: { OK: number; ERROR: number };
}

const OPERATION: Partial<Record<SpanKind, string>> = {
  agent: 'invoke_agent', llm: 'chat', tool: 'execute_tool', workflow: 'invoke_workflow',
};

/** Attributes may only be text, numbers and booleans. */
function flat(attributes: Record<string, unknown>): Record<string, Primitive> {
  const result: Record<string, Primitive> = {};
  for (const [key, value] of Object.entries(attributes)) {
    if (value === undefined || value === null) continue;
    const name = key === 'agentName' ? 'gen_ai.agent.name' : `praisonai.${key}`;
    result[name] = ['string', 'number', 'boolean'].includes(typeof value) ? (value as Primitive) : JSON.stringify(value);
  }
  return result;
}

function modelAttributes(metadata: ProviderMetadata): Record<string, Primitive> {
  const all: Record<string, Primitive | undefined> = {
    'gen_ai.provider.name': metadata.provider,
    'gen_ai.request.model': metadata.model,
    'gen_ai.usage.input_tokens': metadata.promptTokens,
    'gen_ai.usage.output_tokens': metadata.completionTokens,
    'praisonai.finishReason': metadata.finishReason,
  };
  return Object.fromEntries(Object.entries(all).filter(([, value]) => value !== undefined)) as Record<string, Primitive>;
}

/** The first span of a trace has the caller's active span as its parent, so runs join the trace of a request. */
export function openTelemetryTarget(tracer: Tracer, api: OtelApi | undefined): TraceTarget {
  return {
    startTrace(_name, metadata, attribution) {
      const spans = new Map<string, Span>();
      let count = 0;
      return {
        traceId: '',
        startSpan(name, kind, parentId): SpanContext {
          const parent = parentId === undefined ? undefined : spans.get(parentId);
          const attributes: Record<string, Primitive> = {
            'praisonai.kind': kind,
            ...(OPERATION[kind] ? { 'gen_ai.operation.name': OPERATION[kind] } : {}),
            ...(kind === 'tool' ? { 'gen_ai.tool.name': name } : {}),
            ...(kind === 'workflow' ? { 'gen_ai.workflow.name': name } : {}),
            ...(parent ? {} : flat({ ...metadata, runId: attribution?.runId })),
            ...(!parent && attribution?.sessionId ? { 'gen_ai.conversation.id': attribution.sessionId } : {}),
          };
          const start = tracer.startSpan as (...args: unknown[]) => Span;
          const spanKind = kind === 'llm' ? 'CLIENT' : 'INTERNAL';
          const span = api
            ? start.call(tracer, name, { attributes, kind: api.SpanKind[spanKind] }, parent ? api.trace.setSpan(api.context.active(), parent) : api.context.active())
            : start.call(tracer, name, { attributes, kind: spanKind.toLowerCase(), parent });
          const spanId = String(++count);
          spans.set(spanId, span);
          let error: Error | undefined;
          return {
            spanId,
            traceId: '',
            addEvent: (event, values) => { span.addEvent(event, values && flat(values)); },
            setAttributes: (values) => { span.setAttributes(flat(values)); },
            setProviderMetadata: (values) => { span.setAttributes(modelAttributes(values)); },
            recordError: (thrown) => { error = thrown; span.recordException(thrown); },
            end: (status) => {
              if (error) span.setAttribute('error.type', error.name);
              if (status === 'failed') {
                span.setStatus({ code: api?.SpanStatusCode.ERROR ?? 'error', message: error?.message } as any);
              } else if (status === 'cancelled') {
                span.setAttribute('praisonai.cancelled', true);
              }
              span.end();
            },
          };
        },
        end: () => spans.clear(),
      };
    },
  };
}
