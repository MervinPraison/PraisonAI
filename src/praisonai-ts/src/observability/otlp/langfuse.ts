/**
 * What Langfuse reads from OpenTelemetry spans, under its own names. From
 * https://langfuse.com/integrations/native/opentelemetry (December 2026).
 *
 * Langfuse keeps no record of a trace: it searches single observations, so each
 * span carries the name, session, user, tags and metadata of its trace.
 */

import type { AttributionContext, SpanKind } from '../types';

export const LANGFUSE_BASE = 'https://cloud.langfuse.com';
export const LANGFUSE_TRACES_PATH = '/api/public/otel/v1/traces';
/** Added to the warning when the server answers with 404. */
export const LANGFUSE_NOT_FOUND = 'a Langfuse server of your own needs version 3.22.0 or later';

const OBSERVATION: Partial<Record<SpanKind | 'event', string>> = {
  agent: 'agent', llm: 'generation', tool: 'tool', embedding: 'embedding', retrieval: 'retriever', event: 'event',
};

/** Signs in as Langfuse's own SDKs do. Without the version, new data can take 15 minutes to show. */
export function langfuseHeaders(publicKey: string, secretKey: string): Record<string, string> {
  const bytes = new TextEncoder().encode(`${publicKey}:${secretKey}`);
  return { Authorization: `Basic ${btoa(String.fromCharCode(...bytes))}`, 'x-langfuse-ingestion-version': '4' };
}

type Attributes = Record<string, string | number | boolean>;

/** As JSON, or as text for what JSON cannot hold, such as a bigint or an object that contains itself. */
function asText(value: unknown): string {
  try {
    return JSON.stringify(value) ?? String(value);
  } catch {
    return String(value);
  }
}

/** Attributes may only be text, numbers and booleans. */
function clean(values: Record<string, unknown>, prefix = ''): Attributes {
  const result: Attributes = {};
  for (const [key, value] of Object.entries(values)) {
    if (value === undefined || value === null) continue;
    result[prefix + key] = ['string', 'number', 'boolean'].includes(typeof value) ? (value as string) : asText(value);
  }
  return result;
}

export const langfuseNames = {
  /** The attributes a span starts with. An `event` is a span that takes no time. */
  span: (kind: SpanKind | 'event', traceName: string | undefined, metadata: Record<string, unknown> = {}, attribution?: AttributionContext): Attributes => ({
    // A `traceName` that only repeats the name of the trace is not metadata of the caller
    ...clean({ ...metadata, traceName: metadata.traceName === traceName ? undefined : metadata.traceName }, 'langfuse.trace.metadata.'),
    ...clean({
      'langfuse.observation.type': OBSERVATION[kind] ?? 'span',
      'langfuse.trace.name': traceName,
      'langfuse.session.id': attribution?.sessionId,
      'langfuse.user.id': attribution?.userId,
      'langfuse.trace.tags': attribution?.agentId ? [`agent:${attribution.agentId}`] : undefined,
    }),
  }),
  /** What a span says about itself, so that it can be searched. */
  values: (values: Record<string, unknown> = {}): Attributes => clean(values, 'langfuse.observation.metadata.'),
  level: (level: 'WARNING' | 'ERROR', message?: string): Attributes => clean({ 'langfuse.observation.level': level, 'langfuse.observation.status_message': message }),
};
