/**
 * One family of errors for every provider: whatever a client, a runtime or the
 * AI SDK throws when a model call fails becomes an `LLMError` that names the
 * provider and the model, says whether trying again can help, and what to do.
 *
 * The error keeps the class and the fields it had, so code that catches
 * `OpenAI.RateLimitError` or reads `error.status` goes on working.
 */
import { COUNTS_AS, LLMError, modelErrorIn, PraisonAIError, type AgentErrorKind } from '../errors-base';
import { withoutKeys } from '../utils/hidden';
import { isDroppedConnection, ModelAnswerError, type ModelAnswerErrorCode } from './answer-outcome';
import { isOpenAIHost } from './openaiClientOptions';
import { isOutOfCredit, isTransientError } from './retry';

/** Python parity: `LLM.classify_error_kind`. */
export type LLMErrorKind =
  | 'auth_permanent'
  | 'auth'
  | 'billing'
  | 'rate_limit'
  | 'model_not_found'
  | 'context_overflow'
  | 'format_error'
  | 'overloaded'
  | 'connection_error'
  | 'unknown';

/** The model that was asked, and where. */
export interface AskedModel {
  provider: string;
  model: string;
  url?: string;
  /** Headers of the request: the keys in them are taken out of the error. */
  headers?: Record<string, unknown>;
}

/** How each provider says that a request is too long. */
const TOO_LONG = /context.?length|maximum.?context|context.?(window|limit)|too many tokens|token.?limit|(input|sequence|prompt)( is)?.?too.?long|input token count/i;

/** Map a provider/network error onto Python's error kinds. */
export function classifyLLMError(error: unknown): LLMErrorKind {
  const err = error as { status?: number; code?: string; message?: string; name?: string } | undefined;
  const status = typeof err?.status === 'number' ? err.status : undefined;
  const code = err?.code ?? '';
  const msg = String(err?.message ?? error ?? '').toLowerCase();

  if (
    ['invalid api key', 'api key not found', 'invalid_api_key', 'incorrect api key', 'authentication_error',
      'token has been revoked', 'oauth session expired', 'could not be refreshed'].some(s => msg.includes(s))
  ) {
    return 'auth_permanent';
  }
  if (status === 401 || status === 403 || ['unauthorized', 'api key', 'authentication failed'].some(s => msg.includes(s))) {
    return 'auth';
  }
  if (
    status === 402 ||
    ['insufficient quota', 'quota exceeded', 'billing', 'payment required', 'subscription required', 'plan limit'].some(s => msg.includes(s))
  ) {
    return 'billing';
  }
  if (status === 429 || /rate.?limit|too many requests/.test(msg)) return 'rate_limit';
  if (status === 404 || /model.*(not found|does not exist)|not_found_error/.test(msg)) return 'model_not_found';
  if (status === 413 || code === 'context_length_exceeded' || TOO_LONG.test(msg)) return 'context_overflow';
  if (status === 400 || status === 422) return 'format_error';
  if ((status !== undefined && status >= 500) || /overloaded|service unavailable|server error/.test(msg)) return 'overloaded';
  if (
    err?.name === 'APIConnectionError' || err?.name === 'APIConnectionTimeoutError' ||
    /^E(CONN|NOTFOUND|AI_AGAIN|PIPE|HOSTUNREACH|TIMEDOUT)/.test(code) ||
    /network|fetch failed|cannot connect|connection|timed? ?out/.test(msg)
  ) {
    return 'connection_error';
  }
  return 'unknown';
}

/** The status that says what went wrong: an answer with status 200 can still be unreadable. */
const statusOf = (error: any): number | undefined =>
  [error?.status, error?.statusCode, error?.response?.status].find((status) => typeof status === 'number' && status >= 400);

/** The kind of a failure; the status counts before the words, as in Python. */
export function kindOf(error: any, message = error?.message): { kind: LLMErrorKind; category: AgentErrorKind } {
  const status = statusOf(error);
  // Gemini mentions billing with every rate limit.
  const kind = isOutOfCredit(error) ? 'billing' : status === 429 ? 'rate_limit' : status! >= 500 ? 'overloaded'
    : classifyLLMError({ status, code: error?.code ?? error?.type, message, name: error?.name });
  if (kind === 'unknown' && isDroppedConnection(error)) return { kind: 'connection_error', category: 'unknown' };
  if (kind !== 'connection_error') return { kind, category: kind };
  return { kind, category: /timed? ?out/i.test(String(message)) ? 'idle_timeout' : 'unknown' };
}

/** An address without the user name, password and query that may be in it. */
function place(url: string | undefined): string {
  try {
    const { origin, pathname } = new URL(url!);
    return `the address ${origin}${pathname.replace(/\/$/, '')}`;
  } catch {
    return '';
  }
}

const check = (...what: string[]): string => `Check ${what.filter(Boolean).join(' and ')}.`;

/**
 * `text` without the address that {@link explain} wrote into it, for an error that only quotes
 * a failed model call. Whole sentences of ours, or a tool's own words would go too.
 */
const withoutPlace = (text: string): string => text
  .replace(/\b(connection error|fetch failed): [^\n]*?(\)?\. Check the network) and the address https?:\/\/\S+(?=\.(?:\s|$))/gi, '$1$2')
  .replace(/( Check the model name "[^"\n]*") and the address https?:\/\/\S+(?=\.(?:\s|$))/g, '$1')
  .replace(/( Check the network) and the address https?:\/\/\S+(?=\.(?:\s|$))/g, '$1')
  .replace(/(The server did not send an answer of a model) but .*?\. Check the (?:address https?:\/\/\S+|base URL)(?=\.(?:\s|$))/gs, '$1');

const ENDED: Record<ModelAnswerErrorCode, string> = {
  CANCELLED: 'The request was cancelled.',
  TIME_LIMIT: 'The agent reached its time limit.',
  INCOMPLETE: 'The model stream ended before the answer was complete.',
  TOKEN_LIMIT: 'The model reached its token limit before the answer was complete.',
  INVALID_OUTPUT: 'The answer does not fit the output schema.',
  REFUSED: 'The model, or the safety filter of its provider, refused to answer.',
};

/** What went wrong with a model call, in words that say nothing of the server, its answer or the settings. */
function publicMessage(error: any): string {
  if (error instanceof ModelAnswerError) return ENDED[error.code];
  const last = error.lastError ?? error; // the AI SDK, after several tries
  const { kind, category } = kindOf(last);
  const known = error.errorCategory ?? category;
  const what = (known === 'unknown' ? kind : known).replace('_permanent', '').replace(/_/g, ' ');
  const status = statusOf(last);
  return `The model call failed${what === 'unknown' ? '' : `: ${what}`}${status ? ` (status ${status})` : ''}.`;
}

/**
 * What the visitors of a server may read of `error`, or of `text` that quotes it. A failed model
 * call is only named: what the provider said and what to do about it are for the log. All else stays whole.
 */
export function visitorText(error: any, text = String(error?.message || error)): string {
  const failed = modelErrorIn(error);
  if (!failed) return withoutPlace(text);
  const said = publicMessage(failed);
  return withoutPlace(failed.message ? text.split(failed.message).join(said) : said);
}

const KEY_NAMES: Record<string, string> = {
  openai: 'OPENAI_API_KEY',
  // An own address keeps the key of OpenAI; the other two ways to such a server never send that one.
  'openai-compatible': 'OPENAI_API_KEY (OPENAI_COMPATIBLE_API_KEY for openaiCompatible() and openai-compatible/ models)',
  anthropic: 'ANTHROPIC_API_KEY',
  google: 'GOOGLE_API_KEY',
};

/** What to write instead of a name that OpenAI does not have because it is a model of an open family, which several providers offer. */
function otherVendor({ provider, model, url }: AskedModel): string | undefined {
  if (provider !== 'openai' || (url && !isOpenAIHost(url))) return undefined;
  const say = `OpenAI has no "${model}". Name the provider too, such as`;
  if (/^kimi/i.test(model)) return `${say} "openrouter/moonshotai/${model}", or set baseURL to the address of Moonshot.`;
  return /^(llama|qwen|phi|gemma|gpt-oss)/i.test(model) ? `${say} "ollama/${model}" or "groq/${model}".` : undefined;
}

/** What to do about it. A request that the provider calls wrong gets none: the provider says what is. */
function advice(kind: LLMErrorKind, category: AgentErrorKind, status: number | undefined, { provider, model, url }: AskedModel): string {
  if (category === 'idle_timeout') return 'Try again, raise the timeout, or use a faster model.';
  switch (kind) {
    case 'auth':
    case 'auth_permanent':
      if (status === 403) return `Check that your ${provider} key may use ${model}.`;
      return `Check your ${provider} API key${KEY_NAMES[provider] ? `: the apiKey option, or ${KEY_NAMES[provider]}` : ''}.`;
    case 'billing': return `Add credit to your ${provider} account, or raise its limit.`;
    case 'rate_limit': return 'Wait and try again, send fewer requests at a time, or set fallbackModels.';
    case 'model_not_found': return otherVendor({ provider, model, url }) ?? check(`the model name "${model}"`, place(url));
    case 'context_overflow': return `Send less text, or use a model with a larger context window than ${model}.`;
    case 'overloaded': return 'Try again later, or set fallbackModels.';
    case 'connection_error': return check('the network', place(url));
    default: return '';
  }
}

/** What API keys look like, for a client that does not show us the key it sent. */
const KEYS = /\b(?:sk|pk|rk|gsk|xai|nvapi|hf|r8|pplx|csk|fw|tgp)[-_][\w-]{20,}|\bAIza[\w-]{30,}/g;
/** What follows `Bearer` and is no word, the login in an address, and a key in its query. */
const BY_PLACE = /(\bBearer )(?=\S*[\d=])[^\s"',}]{8,}|(\/\/)[^\s/?#]+(?=@)|([?&](?:[\w-]*key|token|sig|signature)=)[^&\s"'#]+/gi;

export const withoutSecrets = (text: string, headers: Record<string, unknown> = {}): string =>
  withoutKeys(text, headers).replace(KEYS, '[REDACTED]').replace(BY_PLACE, '$1$2$3[REDACTED]');

/** Throws when a header cannot be sent. The runtime's own message quotes it, and with it the key. */
export function checkHeaders(headers: Record<string, unknown> | undefined): void {
  for (const [name, value] of Object.entries(headers ?? {})) {
    try {
      new Headers({ [name]: value as string });
    } catch {
      throw new TypeError(`What goes into "${name}" is an invalid header value${/auth|key/i.test(name) ? ': the API key has a line break in it, or a letter that no key has' : ''}.`);
    }
  }
}

/** What the AI SDK keeps of a request and its answer: the whole conversation is in there. Read by name, not printed. */
const NOT_PRINTED = ['requestBodyValues', 'requestBody', 'responseBody', 'responseHeaders'];

type Clean = (text: string) => string;

/** `value` with each text in it cleaned, or `value` itself when that changes nothing. Undefined: it cannot be written as JSON. */
function cleanField(value: unknown, clean: Clean): unknown {
  if (typeof value === 'string') return clean(value);
  const headers = value instanceof Headers;
  try {
    const json = JSON.stringify(headers ? Object.fromEntries(value as any) : value);
    if (clean(json) === json) return value;
    // Text by text: a key taken out of the JSON itself can take its quotes along.
    const copy = JSON.parse(json, (_name, part) => (typeof part === 'string' ? clean(part) : part));
    return headers ? new Headers(copy) : copy;
  } catch {
    return undefined;
  }
}

/** The original stays reachable as `cause`, so the key goes from there too. */
function cleanOriginal(error: any, clean: Clean, seen = new Set<unknown>()): void {
  if (seen.has(error) || seen.size > 20) return;
  seen.add(error);
  for (const name of new Set(['message', 'stack', 'cause', ...Object.keys(error)])) {
    const value = error[name];
    if (typeof value !== 'string' && (typeof value !== 'object' || value === null)) continue;
    if (typeof value === 'object' && (name === 'cause' || name === 'errors' || name === 'lastError')) {
      for (const inner of [value].flat()) if (inner && typeof inner === 'object') cleanOriginal(inner, clean, seen);
      continue;
    }
    const cleaned = cleanField(value, clean);
    // A whole request, as axios adds it to its errors: still there, but not printed.
    if (cleaned === undefined) Reflect.defineProperty(error, name, { value, enumerable: false, configurable: true, writable: true });
    else if (cleaned !== value) Reflect.set(error, name, cleaned);
  }
  for (const name of NOT_PRINTED) if (name in error) Reflect.defineProperty(error, name, { enumerable: false });
}

/** Name the provider and the model on an `LLMError` that was made where they are not known. */
export function nameModel<T>(error: T, { provider, model }: AskedModel): T {
  if (error instanceof LLMError) {
    const known = error as { provider?: string; modelName: string };
    // The client only knows that the server is not OpenAI's own.
    if (!known.provider || known.provider === 'openai-compatible') {
      known.provider = provider;
      if ('provider' in error.context) error.context.provider = provider;
    }
    if (known.modelName === 'unknown') {
      known.modelName = model;
      error.context.model_name = model;
    }
  }
  return error;
}

/** What came in place of an answer: often a page, from a wrong address or a proxy. */
export function noAnswer(text = '', url?: string, headers?: Record<string, unknown>): string {
  // Cleaned before it is cut: half a key does not look like one.
  const seen = text.trim() ? `"${withoutSecrets(text.trim(), headers).slice(0, 200)}"` : 'nothing';
  return `The server did not send an answer of a model but ${seen}. ${check(place(url) || 'the base URL')}`;
}

/** The body of an answer that has to be JSON. */
export async function readJson(response: Response, url?: string, headers?: Record<string, unknown>): Promise<any> {
  const text = await response.text();
  try {
    return JSON.parse(text);
  } catch (error: any) {
    throw Object.assign(new SyntaxError(`${error.message}. ${noAnswer(text, response.url || url, headers)}`), { cause: error });
  }
}

/** The status in the error of an answer that itself has status 200, as gateways send it: a number, or a word for a passing failure. */
export function statusIn({ code, status, type }: { code?: unknown; status?: unknown; type?: unknown }): number | undefined {
  const number = [code, status].map(Number).find((each) => each >= 400 && each < 600);
  if (number) return number;
  const words = `${code} ${type}`;
  return /rate_?limit/i.test(words) ? 429 : /overloaded|unavailable/i.test(words) ? 503 : /server_?error/i.test(words) ? 500 : undefined;
}

/** `text` as JSON, or as it is. */
export function jsonOrText(text: string): any {
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

/** The words of the first cause: a runtime only says that the connection failed. */
function innermost(cause: any): string {
  const next = cause?.cause ?? cause?.errors?.[0];
  if (next && next !== cause) return innermost(next);
  return cause?.message ? `: ${cause.message}` : '';
}

/** Longest text of a provider that goes into a message. The whole of it is in the `cause`. */
const LONGEST = 1000;

/** What `error`, thrown by a call to a model, means and what to do about it. Takes the keys out of it as well. */
export function explain(error: any, asked: AskedModel): { message: string; status?: number; errorCategory: AgentErrorKind; isRetryable: boolean } {
  // Also from an address that cannot be read as one.
  const login = /\/\/(.+)@/.exec(asked.url ?? '')?.[1];
  const clean: Clean = (text) => withoutSecrets(login ? text.split(login).join('[REDACTED]') : text, asked.headers);
  const isObject = error !== null && typeof error === 'object';
  if (isObject) cleanOriginal(error, clean);
  let said = clean(String((isObject ? error.message ?? error.error?.message ?? JSON.stringify(error) : error) || 'The model call failed'));
  // The AI SDK is silent about an answer that has another form than it expects.
  const body = isObject && error.data === undefined && typeof error.responseBody === 'string' ? error.responseBody.trim() : '';
  if (body) said += `: ${body}`;
  if (said.length > LONGEST) said = `${said.slice(0, LONGEST)}...`;
  const status = statusOf(error);
  const { kind, category: errorCategory } = kindOf(error, said);
  const todo = advice(kind, errorCategory, status, asked);
  if (/^(connection error|fetch failed)\.?$/i.test(said)) said = `${said.replace('.', '')}${clean(innermost(error.cause))}`;
  // Claude refuses some keys with the message "Error".
  if (status !== undefined && /^error\.?$/i.test(said)) said = `${asked.provider} answered ${status} and gave no reason.`;
  if (status === undefined && isDroppedConnection(error)) said = `The connection to the model was lost (${said.replace(/\.$/, '')}).`;
  const message = todo ? `${/[.!?]\s*$/.test(said) ? said.trimEnd() : `${said}.`} ${todo}` : said;
  return { message, status, errorCategory, isRetryable: isTransientError(error) };
}

/** `error`, thrown by a call to a model, as an `LLMError`. */
export function toModelError(error: any, asked: AskedModel): LLMError {
  if (error instanceof LLMError) return nameModel(error, asked);
  const { message, ...known } = explain(error, asked);
  const isObject = error !== null && typeof error === 'object';
  const made = new LLMError(message, {
    ...known,
    modelName: asked.model,
    provider: asked.provider,
    cause: isObject ? error.cause || error : typeof error === 'string' ? message : error,
    context: { provider: asked.provider, status_code: known.status ?? null },
  });
  if (!isObject) return made;

  const { message: _message, stack: _stack, cause: _cause, name, ...fields } = Object.getOwnPropertyDescriptors(error) as Record<string, PropertyDescriptor>;
  for (const field of Reflect.ownKeys(fields)) {
    if (Object.prototype.hasOwnProperty.call(made, field)) delete fields[field as string];
  }
  Object.defineProperties(made, fields);
  // It has them all now, so its cause need not print them a second time.
  if (made.cause === error) for (const field of Object.keys(fields)) Reflect.defineProperty(error, field, { enumerable: false });
  // By its name: a `fetch` may come from another realm, with an `Error` of its own.
  if (Object.prototype.toString.call(error) !== '[object Error]' || error.constructor.name === 'Error') return made;
  // Of the class it had. What its new prototype does not have goes on the error itself.
  Object.setPrototypeOf(made, Object.getPrototypeOf(error));
  Object.defineProperties(made, {
    name: { ...(name ?? { value: error.name }), enumerable: false },
    [COUNTS_AS]: { value: [PraisonAIError, LLMError] },
    toDict: { value: PraisonAIError.prototype.toDict },
  });
  return made;
}
