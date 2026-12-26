/**
 * The ids of an agent as request headers, so that a gateway or proxy can tell
 * whose call it is. Sent only when the caller asks for it.
 */
import type { AttributionContext } from './providers/ai-sdk/types';

const HEADERS: Record<keyof AttributionContext, string> = {
  agentId: 'X-Agent-Id',
  runId: 'X-Run-Id',
  traceId: 'X-Trace-Id',
  sessionId: 'X-Session-Id',
  parentSpanId: 'X-Parent-Span-Id',
};

export function attributionHeaders(ids: AttributionContext): Record<string, string> {
  const headers: Record<string, string> = {};
  for (const [id, header] of Object.entries(HEADERS)) {
    const value = ids[id as keyof AttributionContext];
    // A header holds ASCII only, and an agent's name may be in any language.
    if (value) headers[header] = /^[\x20-\x7e]*$/.test(value) ? value : encodeURIComponent(value);
  }
  return headers;
}

/** `base` that adds the headers. `ids` is read for each request, as a run id changes. */
export function fetchWithAttribution(base: typeof fetch | undefined, ids: () => AttributionContext): typeof fetch {
  return (input, init) => {
    const headers = new Headers(init?.headers);
    for (const [name, value] of Object.entries(attributionHeaders(ids()))) headers.set(name, value);
    return (base ?? fetch)(input, { ...init, headers });
  };
}
