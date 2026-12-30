/**
 * Requests to OpenAI and compatible servers over `fetch`: what the `openai`
 * package does for `client.chat.completions.create(...)`, for much less work and
 * without loading the package. Errors are an `LLMError` and of the package's own
 * classes too, so `instanceof OpenAI.APIError` and `status`, `code`, `headers`, ... keep working.
 *
 * A request is sent once; callers decide with `withRetries` whether to send it again.
 */

import { APIConnectionError, APIConnectionTimeoutError, APIError, APIUserAbortError, OpenAIError } from 'openai/core/error';
import { linkAbortSignal, type AbortLink } from '../utils/abort-link';
import { timerDelay } from '../utils/timers';
import { setHidden } from '../utils/hidden';
import { getEnv, isBrowserLikeRuntime, isOpenAIHost } from './openaiClientOptions';
import type { LLMError } from '../errors-base';
import { checkHeaders, jsonOrText, noAnswer, readJson, statusIn, toModelError, type AskedModel } from './model-error';
import { addOtherText, readLines } from './sse';

/**
 * How to ask for an answer: `/chat/completions`, which every compatible server
 * has, or OpenAI's newer `/responses`. Unset: `chat`, except for the OpenAI
 * models that take tools only through `responses`.
 */
export type OpenAIApi = 'chat' | 'responses';

/** What `createChat` needs of a client. A client of the `openai` package fits too. */
export interface ChatClient {
  baseURL: string;
  api?: OpenAIApi;
  responses?: { create(params: any, options?: any): PromiseLike<any> };
  chat: { completions: { create(params: any, options?: any): PromiseLike<any> } };
}

/** The options of the `openai` package's client that apply here. */
export interface OpenAIFetchOptions {
  /** A key, or a function that is asked for one before each request. */
  apiKey?: string | (() => string | Promise<string>);
  baseURL?: string | null;
  api?: OpenAIApi;
  /** Milliseconds to wait for an answer to start (default 10 minutes). */
  timeout?: number;
  fetch?: typeof fetch;
  /** `null` takes a default header away. */
  defaultHeaders?: HeaderValues;
  defaultQuery?: Record<string, string | undefined>;
  dangerouslyAllowBrowser?: boolean;
}

interface RequestOptions {
  signal?: AbortSignal;
  timeout?: number;
  headers?: HeaderValues;
}

type HeaderValues = Record<string, string | null | undefined>;

const DEFAULT_TIMEOUT_MS = 600_000;

export class OpenAIFetchClient implements ChatClient {
  readonly baseURL!: string;
  readonly api?: OpenAIApi;
  readonly responses = {
    create: (params: any, options?: RequestOptions): Promise<any> => this.post('/responses', params, options),
  };
  readonly chat = {
    completions: { create: (params: any, options?: RequestOptions): Promise<any> => this.post('/chat/completions', params, options) },
  };
  private readonly defaults: HeaderValues;
  private readonly options!: OpenAIFetchOptions;

  constructor(options: OpenAIFetchOptions) {
    setHidden(this, { options });
    if (options.apiKey == null) {
      throw new OpenAIError('Missing credentials. Please pass an `apiKey`, or set the `OPENAI_API_KEY` environment variable.');
    }
    const inBrowser = typeof (globalThis as any).window?.document !== 'undefined';
    if (inBrowser && !options.dangerouslyAllowBrowser) {
      throw new OpenAIError('A browser would show your API key to its user. If you accept that, set `dangerouslyAllowBrowser: true`.');
    }
    const { baseURL = getEnv('OPENAI_BASE_URL')?.trim() } = options;
    setHidden(this, { baseURL: baseURL || 'https://api.openai.com/v1' });
    this.api = options.api;
    this.defaults = {
      accept: 'application/json',
      // Some hosts refuse a request that does not name its client. In a browser it would only add a CORS check.
      'user-agent': isBrowserLikeRuntime() ? undefined : 'praisonai-js',
      'openai-organization': getEnv('OPENAI_ORG_ID')?.trim() || undefined,
      'openai-project': getEnv('OPENAI_PROJECT_ID')?.trim() || undefined,
    };
  }

  /** The answer, or a {@link ChatStream} when `params.stream` is set. */
  post(path: string, params: any, options: RequestOptions = {}): Promise<any> {
    const asked = askedOf(this.baseURL, params.model);
    const answer = this.ask(path, params, options, asked);
    askedFor.set(answer, asked);
    return answer;
  }

  private async ask(path: string, params: any, options: RequestOptions, asked: AskedModel): Promise<any> {
    const { apiKey } = this.options;
    const headers = joinHeaders(
      this.defaults,
      { authorization: `Bearer ${typeof apiKey === 'function' ? await keyFrom(apiKey) : apiKey}` },
      this.options.defaultHeaders,
      { 'content-type': 'application/json' },
      options.headers
    );
    const body = JSON.stringify(params);
    if (options.signal?.aborted) throw new APIUserAbortError();

    asked.headers = headers;
    const link = linkAbortSignal(options.signal);
    let streaming = false;
    try {
      const url = requestURL(this.baseURL, path, this.options.defaultQuery);
      const response = await this.send(url, { method: 'POST', headers, body, signal: link.signal }, link, options);
      if (!response.ok) throw await statusError(response);
      const answer = params.stream ? new ChatStream(response, link, asked) : await readAnswer(response, this.baseURL, asked.headers);
      streaming = Boolean(params.stream);
      return answer;
    } catch (error) {
      throw options.signal?.aborted ? error : toModelError(error, asked);
    } finally {
      if (!streaming) link.unlink();
    }
  }

  private async send(url: string, request: RequestInit, link: AbortLink, { signal, timeout }: RequestOptions): Promise<Response> {
    const timer = setTimeout(() => link.abort(), timerDelay(timeout ?? this.options.timeout ?? DEFAULT_TIMEOUT_MS));
    try {
      // Called without a `this`: a browser's own fetch refuses any other.
      const send = this.options.fetch ?? fetch;
      return await send(url, request);
    } catch (error: any) {
      if (signal?.aborted) throw new APIUserAbortError();
      // A header that cannot be sent (a line break in a key) is not the network's fault: this throws again.
      checkHeaders(request.headers as Record<string, string>);
      // Runtimes also give up by themselves, each with its own words.
      const timedOut = link.signal.aborted || /timed? ?out|^AbortError/i.test(`${error} ${error?.cause ?? ''}`);
      // The code tells a server that was never reached from one that did not answer.
      const cause = typeof error !== 'object' ? new Error(String(error ?? ''))
        // An abort reads as a cancel by the caller.
        : link.signal.aborted ? Object.assign(new Error('No answer came in time.'), { code: 'TIMEOUT' }) : error;
      throw timedOut
        ? Object.assign(new APIConnectionTimeoutError(), { code: error?.cause?.code, cause }) : new APIConnectionError({ cause });
    } finally {
      clearTimeout(timer);
    }
  }
}

async function keyFrom(ask: () => unknown): Promise<string> {
  let key: unknown;
  try {
    key = await ask();
  } catch (error: any) {
    if (error instanceof OpenAIError) throw error;
    throw Object.assign(new OpenAIError(`Failed to get token from 'apiKey' function: ${error?.message}`), { cause: error });
  }
  if (typeof key === 'string' && key) return key;
  throw new OpenAIError(`Expected 'apiKey' function argument to return a string but it returned ${key}`);
}

/** The chunks of a streamed answer. Leaving early closes the connection. */
export class ChatStream implements AsyncIterable<any> {
  /** Whether the server closed the stream with `[DONE]`. */
  endedWithDone = false;

  constructor(private readonly response: Response, private readonly link: AbortLink, private readonly asked: AskedModel) {}

  async *[Symbol.asyncIterator](): AsyncGenerator<any, void, undefined> {
    let complete = false;
    // The `data:` lines of the event being read; an empty line ends it.
    let data = '';
    let started = false;
    /** What came before the first event and is none. */
    let other = '';
    try {
      for await (const lines of readLines(this.response)) {
        for (const line of lines) {
          if (line.startsWith('data:')) {
            const value = line.slice(line[5] === ' ' ? 6 : 5);
            data = data ? `${data}\n${value}` : value;
            started = true;
          } else if (!line && data) {
            // After [DONE], read on to the end: the connection can then be used again.
            if (data.startsWith('[DONE]')) this.endedWithDone = true;
            if (!this.endedWithDone) yield this.parse(data);
            data = '';
          } else if (!started) other = addOtherText(other, line);
        }
      }
      // [DONE] may come without its empty line. Any other event was cut off.
      if (data.startsWith('[DONE]')) this.endedWithDone = true;
      complete = true;
      if (!started && other) throw notAnAnswer(jsonOrText(other), this.asked, this.response.headers);
    } catch (error) {
      // The reader of the chunks knows its own signal.
      if (!this.link.signal.aborted) throw toModelError(error, this.asked);
    } finally {
      if (!complete) this.link.abort();
      this.link.unlink();
    }
  }

  private parse(data: string): any {
    const chunk = JSON.parse(data);
    if (chunk?.error) throw notAnAnswer(chunk, this.asked, this.response.headers);
    return chunk;
  }
}

/** Whom a request to `baseURL` asks. Of a server that is not OpenAI's we know only the protocol. */
export const askedOf = (baseURL: string, model: string): AskedModel =>
  ({ provider: isOpenAIHost(baseURL) ? 'openai' : 'openai-compatible', model, url: baseURL });

/** Whom each request asks, by its promise, with its headers: they say which keys to keep out of an error that is found in the answer. */
const askedFor = new WeakMap<object, AskedModel>();

/** Whom `request`, a promise of `client`, asks. */
export const askedBy = (request: any, { baseURL }: ChatClient, model: string): AskedModel =>
  askedFor.get(request) ?? askedOf(baseURL, model);

function requestURL(baseURL: string, path: string, query: Record<string, string | undefined> = {}): string {
  const url = new URL(baseURL.replace(/\/$/, '') + path);
  for (const [name, value] of Object.entries(query)) if (value !== undefined) url.searchParams.set(name, value);
  return url.toString();
}

/** Later headers win, whatever the case of their names. */
function joinHeaders(...sources: Array<HeaderValues | undefined>): Record<string, string> {
  const joined: Record<string, string> = {};
  for (const source of sources) {
    for (const name in source) {
      const value = source[name];
      if (value === null) delete joined[name.toLowerCase()];
      else if (value !== undefined) joined[name.toLowerCase()] = value;
    }
  }
  return joined;
}

async function statusError(response: Response): Promise<APIError> {
  const text = await response.text().catch((error) => String(error?.message ?? error));
  let body: any;
  try {
    body = JSON.parse(text);
  } catch {
    // Not JSON: the text is the message.
  }
  // Some servers answer without an `error` field: then the whole text says what was wrong.
  return APIError.generate(response.status, body, body?.error ? undefined : text, response.headers);
}

async function readAnswer(response: Response, baseURL: string, headers?: Record<string, unknown>): Promise<any> {
  const isJson = /^[^;]*(?:application\/json|\+json)/i.test(response.headers.get('content-type') ?? '');
  const answer = await (isJson ? readJson(response, baseURL, headers) : response.text());
  if (!answer || typeof answer !== 'object') return answer;
  // As in the `openai` package; `raw` hands the answer to callers.
  return Object.defineProperty(answer, '_request_id', { value: response.headers.get('x-request-id'), enumerable: false });
}

/**
 * The error for what came with status 200, whole or in a stream, and is no answer: a page of
 * another server, or a failure that a gateway passes on. `headers` may say how long to wait.
 */
export function notAnAnswer(answer: any, asked: AskedModel, headers = new Headers()): LLMError {
  const error = answer?.error;
  const status = error && statusIn(error);
  if (status) return toModelError(APIError.generate(status, { error }, undefined, headers), asked);
  const message = error ? undefined
    : answer?.choices || answer?.output ? 'The server sent its answer in one piece instead of as a stream. Set stream: false.'
    : noAnswer(typeof answer === 'string' ? answer : JSON.stringify(answer), asked.url, asked.headers);
  return toModelError(new APIError(undefined, error, message, headers), asked);
}
