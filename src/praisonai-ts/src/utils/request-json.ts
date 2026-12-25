/**
 * One JSON request to a vendor's documented HTTP API, for features that need no
 * vendor package. Failures that may pass are tried again; a timeout is not.
 */
import { isTransientError, withRetries } from '../llm/retry';
import { fetchText } from './fetch-json';

export interface JsonRequest {
  /** Who is asked, for error messages: "Mistral OCR". */
  service: string;
  method?: 'GET' | 'POST';
  headers?: Record<string, string>;
  body?: unknown;
  /** Milliseconds for one try, the answer's body included. */
  timeoutMs?: number;
  /** Tries after the first one (default 2). */
  maxRetries?: number;
  /** The request starts work that costs money each time: not sent again when its answer got lost. */
  startsWork?: boolean;
}

/** The parsed answer. A refusal throws an Error with the HTTP `status` and the vendor's own message. */
export function requestJson(url: string, request: JsonRequest): Promise<any> {
  const { service, method = 'POST', headers, body, timeoutMs = 600_000, maxRetries, startsWork } = request;
  return withRetries(async () => {
    const { status, statusText, headers: answered, text } = await fetchText(service, url, {
      method,
      headers: { accept: 'application/json', ...(body === undefined ? {} : { 'content-type': 'application/json' }), ...headers },
      body: body === undefined ? undefined : JSON.stringify(body),
      timeoutMs,
      redirect: 'follow',
    }).catch((error) => {
      if (!startsWork || !isTransientError(error)) throw error;
      throw new Error(`The connection to ${service} was lost (${error.cause?.message ?? error.message}). It was not asked again, because the work may have begun and be charged for.`);
    });
    const answer = parse(text);
    if (status < 200 || status >= 300) {
      throw Object.assign(new Error(`${service} answered ${status}: ${messageOf(answer) ?? (text.slice(0, 500) || statusText)}`), {
        status, headers: answered, error: answer?.error,
      });
    }
    if (answer === undefined) throw new Error(`${service} did not answer with JSON: ${text.slice(0, 200)}`);
    return answer;
  }, { maxRetries });
}

function parse(text: string): any {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}

/** OpenAI and Google say `error.message`; Mistral says `message` or, like FastAPI, `detail`. */
function messageOf(answer: any): string | undefined {
  const said = answer?.error?.message ?? answer?.message ?? answer?.detail;
  return said === undefined ? undefined : typeof said === 'string' ? said : JSON.stringify(said);
}
