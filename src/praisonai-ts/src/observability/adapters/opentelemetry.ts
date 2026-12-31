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
import type { AttributionContext, ProviderMetadata, SpanContext, SpanKind } from '../types';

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

/** As JSON, or as text for what JSON cannot hold, such as a bigint or an object that contains itself. */
function asText(value: unknown): string {
  if (typeof value === 'string' || typeof value === 'bigint') return String(value);
  try {
    // A bigint inside a list of messages must not cost the whole list.
    return JSON.stringify(value, (_, part) => (typeof part === 'bigint' ? String(part) : part)) ?? String(value);
  } catch {
    return String(value);
  }
}

/** Attributes may only be text, numbers and booleans. */
function flat(attributes: Record<string, unknown>): Record<string, Primitive> {
  const result: Record<string, Primitive> = {};
  for (const [key, value] of Object.entries(attributes)) {
    if (value === undefined || value === null) continue;
    const name = key === 'agentName' ? 'gen_ai.agent.name' : `praisonai.${key}`;
    result[name] = ['string', 'number', 'boolean'].includes(typeof value) ? (value as Primitive) : asText(value);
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
    'praisonai.latencyMs': metadata.latencyMs,
    'praisonai.retryCount': metadata.retryCount,
  };
  return Object.fromEntries(Object.entries(all).filter(([, value]) => value !== undefined)) as Record<string, Primitive>;
}

const OPENINFERENCE_KIND: Partial<Record<SpanKind, string>> = {
  agent: 'AGENT', llm: 'LLM', tool: 'TOOL', embedding: 'EMBEDDING', retrieval: 'RETRIEVER',
};

/** Chat messages in the shape of OpenTelemetry's `gen_ai.input.messages`. */
function genAiMessages(value: unknown, role: string): string {
  const messages = Array.isArray(value) ? value : [value];
  return asText(messages.map((message: any) => {
    if (message === null || typeof message !== 'object') return { role, parts: [{ type: 'text', content: String(message) }] };
    const parts: unknown[] = [];
    if (message.role === 'tool') {
      parts.push({ type: 'tool_call_response', id: message.tool_call_id, response: message.content });
    } else if (Array.isArray(message.content)) {
      for (const part of message.content) parts.push(part?.type === 'text' ? { type: 'text', content: part.text } : part);
    } else if (message.content) {
      parts.push({ type: 'text', content: asText(message.content) });
    }
    for (const call of message.tool_calls ?? []) {
      parts.push({ type: 'tool_call', id: call.id, name: call.function?.name ?? call.name, arguments: call.function?.arguments ?? call.arguments });
    }
    return { role: message.role ?? role, parts };
  }));
}

/**
 * What a run was asked and answered, under the names that trace vendors show:
 * those of OpenInference, and OpenTelemetry's own for generative AI.
 */
function contentAttributes(kind: SpanKind, input: unknown, output: unknown): Record<string, Primitive> {
  const result: Record<string, Primitive> = {};
  if (input !== undefined) {
    result['input.value'] = asText(input);
    if (kind === 'llm' || kind === 'agent') result['gen_ai.input.messages'] = genAiMessages(input, 'user');
    if (kind === 'tool') result['gen_ai.tool.call.arguments'] = asText(input);
  }
  if (output !== undefined) {
    result['output.value'] = asText(output);
    if (kind === 'llm' || kind === 'agent') result['gen_ai.output.messages'] = genAiMessages(output, 'assistant');
    if (kind === 'tool') result['gen_ai.tool.call.result'] = asText(output);
  }
  return result;
}

function vendorModelAttributes({ model, promptTokens, completionTokens, totalTokens }: ProviderMetadata): Record<string, Primitive> {
  return {
    'llm.model_name': model,
    ...(totalTokens !== undefined ? {
      'llm.token_count.prompt': promptTokens ?? 0, 'llm.token_count.completion': completionTokens ?? 0, 'llm.token_count.total': totalTokens,
    } : {}),
  };
}

/** The attribute names of one vendor, for what the shared names do not tell it. */
export interface OwnNames {
  /** What a span starts with. An `event` is a span that takes no time. */
  span(kind: SpanKind | 'event', traceName: string, metadata?: Record<string, unknown>, attribution?: AttributionContext): Record<string, Primitive>;
  values(values?: Record<string, unknown>): Record<string, Primitive>;
  level(level: 'WARNING' | 'ERROR', message?: string): Record<string, Primitive>;
}

/** The first span of a trace has the caller's active span as its parent, so runs join the trace of a request. */
export function openTelemetryTarget(
  tracer: Tracer,
  api: OtelApi | undefined,
  /** Also use the attribute names that trace vendors read. */
  { forVendors = false, names }: { forVendors?: boolean; names?: OwnNames } = {},
): TraceTarget {
  return {
    startTrace(traceName, metadata, attribution) {
      const trace = {};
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
            ...(forVendors ? { 'openinference.span.kind': OPENINFERENCE_KIND[kind] ?? 'CHAIN' } : {}),
            ...(kind === 'workflow' ? { 'gen_ai.workflow.name': name } : {}),
            ...(parent ? {} : flat({ ...metadata, runId: attribution?.runId })),
            ...(!parent && attribution?.sessionId ? { 'gen_ai.conversation.id': attribution.sessionId } : {}),
            ...(forVendors && !parent && attribution?.sessionId ? { 'session.id': attribution.sessionId } : {}),
            ...(forVendors && !parent && attribution?.userId ? { 'user.id': attribution.userId } : {}),
            ...names?.span(kind, traceName, metadata, attribution),
          };
          const start = tracer.startSpan as (...args: unknown[]) => Span;
          const spanKind = kind === 'llm' ? 'CLIENT' : 'INTERNAL';
          const span = api
            ? start.call(tracer, name, { attributes, kind: api.SpanKind[spanKind] }, parent ? api.trace.setSpan(api.context.active(), parent) : api.context.active())
            : start.call(tracer, name, { attributes, kind: spanKind.toLowerCase(), parent, trace });
          const spanId = String(++count);
          spans.set(spanId, span);
          let error: Error | undefined;
          return {
            spanId,
            traceId: '',
            addEvent: (event, values) => {
              if (!names) return void span.addEvent(event, values && flat(values));
              const about = { ...names.span('event', traceName, metadata, attribution), ...names.values(values) };
              start.call(tracer, event, { attributes: about, kind: 'internal', parent: span, trace }).end();
            },
            setAttributes: ({ input, output, ...values }) => {
              span.setAttributes(forVendors
                ? { ...flat(values), ...names?.values(values), ...contentAttributes(kind, input, output) }
                : flat({ ...values, input, output }));
            },
            setProviderMetadata: (values) => {
              span.setAttributes({
                ...modelAttributes(values),
                ...(forVendors ? vendorModelAttributes(values) : {}),
                ...names?.values({ latencyMs: values.latencyMs, retryCount: values.retryCount }),
              });
            },
            recordError: (thrown) => {
              error = thrown;
              span.recordException(thrown);
              if (names) span.setAttributes(names.level('ERROR', thrown.message));
            },
            end: (status) => {
              if (error) span.setAttribute('error.type', error.name);
              if (status === 'failed') {
                span.setStatus({ code: api?.SpanStatusCode.ERROR ?? 'error', message: error?.message } as any);
                if (!error && names) span.setAttributes(names.level('ERROR'));
              } else if (status === 'cancelled') {
                span.setAttributes({ 'praisonai.cancelled': true, ...names?.level('WARNING') });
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
