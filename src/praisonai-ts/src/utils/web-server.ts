/**
 * What the HTTP endpoints of this package share: web-standard requests and
 * responses, with an adapter for Node servers (`http`, Express, Next.js pages).
 */
import type { IncomingMessage, ServerResponse } from 'http';
import { MODEL_FAILURE } from '../errors-base';
import { visitorText } from '../llm/model-error';
import { redactError, redactText } from '../observability/redact';

/** Longest accepted request body. */
export const MAX_BODY_BYTES = 10 * 1024 * 1024;

/** Answered with `status` and `{ "error": message }`. */
export class HttpError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
    this.name = 'HttpError';
  }
}

export const SSE_HEADERS = {
  'Content-Type': 'text/event-stream',
  // `no-transform` and `X-Accel-Buffering`: compression or a proxy would hold the answer back.
  'Cache-Control': 'no-cache, no-transform',
  'Connection': 'keep-alive',
  'X-Accel-Buffering': 'no',
};

/** One server-sent event. */
export const sseEvent = (data: unknown): string => `data: ${JSON.stringify(data)}\n\n`;

export function jsonResponse(body: unknown, status = 200, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json', ...headers } });
}

/**
 * `text`, which tells of `error`, for a caller: see {@link visitorText}. Credentials go from
 * any text, as Node names the header or the URL that it cannot send.
 */
export const publicText = (error: unknown, text: string): string => redactText(visitorText(error, text));

/** What a caller is told about a failure. */
export const errorText = (error: unknown, otherwise = 'Internal server error'): string =>
  publicText(error, String((error as Error | undefined)?.message || otherwise));

/** What a caller is told about a tool that failed. */
export const toolErrorText = (event: { output: string }): string =>
  publicText((event as { [MODEL_FAILURE]?: unknown })[MODEL_FAILURE], String(event.output));

/** The answer to a request that failed. A 413 leaves the body unread, so that connection cannot be used again. */
export function errorResponse(error: unknown): Response {
  const status = error instanceof HttpError ? error.status : 500;
  if (status === 500) console.error('Request failed:', redactError(error));
  return jsonResponse({ error: errorText(error) }, status, status === 413 ? { Connection: 'close' } : {});
}

/**
 * The JSON body of a request. The content type is required because a browser
 * sends any other one to a server of another site without asking first.
 */
export async function readJsonBody(request: Request, maxBytes = MAX_BODY_BYTES): Promise<any> {
  if (!/^application\/([\w.-]+\+)?json\b/i.test(request.headers.get('content-type') ?? '')) {
    throw new HttpError(415, 'Send the request body as Content-Type: application/json.');
  }
  return readAnyJsonBody(request, maxBytes);
}

/** {@link readJsonBody} for a server that has checked who sends the request: any content type will do. */
export async function readAnyJsonBody(request: Request, maxBytes = MAX_BODY_BYTES): Promise<any> {
  const tooLong = () => new HttpError(413, `Request body exceeds ${maxBytes} bytes`);
  if (Number(request.headers.get('content-length')) > maxBytes) throw tooLong();
  const decoder = new TextDecoder();
  let text = '';
  let size = 0;
  const reader = request.body?.getReader();
  for (let part = await reader?.read(); part && !part.done; part = await reader!.read()) {
    size += part.value.byteLength;
    if (size > maxBytes) throw tooLong();
    text += decoder.decode(part.value, { stream: true });
  }
  try {
    return JSON.parse(text + decoder.decode());
  } catch {
    throw new HttpError(400, 'The request body is not valid JSON.');
  }
}

/** A response that sends `events` as they come. `signal` aborts when nobody reads them any more. */
export function streamResponse(
  events: (signal: AbortSignal) => AsyncGenerator<string, void>,
  headers: Record<string, string> = {},
): Response {
  const reader = new AbortController();
  const source = events(reader.signal);
  const encoder = new TextEncoder();
  return new Response(new ReadableStream({
    async pull(controller) {
      try {
        const { done, value } = await source.next();
        if (done) controller.close();
        else controller.enqueue(encoder.encode(value));
      } catch (error) {
        controller.error(error);
      }
    },
    cancel() {
      reader.abort();
      // Not awaited: it settles only once the source has reacted to the signal.
      source.return().catch(() => {});
    },
  }), { headers: { ...SSE_HEADERS, ...headers } });
}

/** A text stream as events: `{"text"}` for each piece, then `[DONE]`; `{"error"}` when it fails. */
export async function* textEvents(textStream: AsyncIterable<string>, signal: AbortSignal): AsyncGenerator<string, void> {
  const pieces = textStream[Symbol.asyncIterator]();
  // The answer of `streamText()` lets go of its model at once, not at the next piece.
  signal.addEventListener('abort', () => { pieces.return?.().catch(() => {}); }, { once: true });
  try {
    for await (const text of { [Symbol.asyncIterator]: () => pieces }) yield sseEvent({ text });
    yield 'data: [DONE]\n\n';
  } catch (error: any) {
    if (signal.aborted) return;
    console.error('Error while streaming an answer:', redactError(error));
    yield sseEvent({ error: errorText(error) });
  }
}

/** The live result of `streamText()`. Reading its `text` makes a promise that rejects when the answer fails, and keeps the model working. */
const isStreamText = (result: any): boolean =>
  typeof result?.toTextStreamResponse === 'function' && ('fullStream' in result || 'stream' in result);

/** Whether a handler's result holds its whole text already. */
export const hasText = (result: any): boolean => !isStreamText(result) && typeof result?.text === 'string';

/** The text of a handler's result that comes in pieces: an iterable such as `agent.stream()`, or a result with a `textStream`. */
export function textPieces(result: any): AsyncIterable<string> | undefined {
  if (typeof result?.[Symbol.asyncIterator] === 'function') return result;
  if (isStreamText(result)) return { [Symbol.asyncIterator]: () => textOfParts(result.fullStream ?? result.stream) };
  if (!result?.textStream) return undefined;
  // Such as `{ textStream, text, usage }` taken from streamText(): the stream reports the failure, these must not end the process.
  for (const value of Object.values(result)) Promise.resolve(value).catch(() => {});
  return result.textStream;
}

/** The text in the full stream of `streamText()`. Its `textStream` just ends when the answer fails; this throws. */
function textOfParts(parts: AsyncIterable<any>): AsyncIterator<string> {
  const source = parts[Symbol.asyncIterator]();
  let failure: { error: unknown } | undefined;
  return {
    async next() {
      for (let { done, value: part } = await source.next(); !done; { done, value: part } = await source.next()) {
        const text = part.textDelta ?? part.text; // ai 4 and later versions
        if (part.type === 'text-delta' && text) return { done: false, value: text };
        // Text may still follow, so what failed is told at the end.
        if (part.type === 'error') failure ??= { error: typeof part.error === 'string' ? new Error(part.error) : part.error };
        if (part.type === 'abort') failure ??= { error: new Error('The answer was stopped before its end') };
      }
      if (failure) throw failure.error;
      return { done: true, value: undefined };
    },
    // Not a generator: that would let go of the model only at its next piece.
    async return() {
      await source.return?.();
      return { done: true, value: undefined };
    },
  };
}

/** A result that comes in pieces, as one object once it has ended. */
export async function wholeAnswer(result: any, pieces: AsyncIterable<string>): Promise<{ text: string; usage: unknown }> {
  let text = '';
  for await (const piece of pieces) text += piece;
  return { text: (await result.text) ?? text, usage: await result.usage };
}

/** `(req, res, next)`, as Node's `http.createServer` and Express call it. */
export type NodeHandler = (req: any, res: any, next?: (error?: unknown) => void) => Promise<void>;

/** Serve a web-standard handler from Node. `undefined` means "not mine": `next()`, or a 404. */
export function toNodeHandler(handle: (request: Request) => Promise<Response | undefined>): NodeHandler {
  return async (req: IncomingMessage & { body?: unknown }, res: ServerResponse, next) => {
    let response: Response | undefined;
    try {
      response = await handle(toWebRequest(req));
    } catch (error) {
      if (next) return next(error);
      response = errorResponse(error);
    }
    if (response) return sendResponse(response, res);
    if (next) next();
    else await sendResponse(jsonResponse({ error: 'Not found' }, 404), res);
  };
}

/**
 * The address a Node request asks for, on a host of no meaning. Never throws:
 * `req.url` is what the client wrote, such as `//` or `http://[`.
 */
export function requestUrl(target: string = '/'): URL {
  const local = 'http://localhost';
  try {
    return new URL(target.startsWith('/') ? local + target : target, local);
  } catch {
    return new URL(local);
  }
}

function toWebRequest(req: IncomingMessage & { body?: unknown }): Request {
  const headers = new Headers();
  for (const [name, value] of Object.entries(req.headers)) {
    if (value !== undefined) headers.set(name, Array.isArray(value) ? value.join(', ') : value);
  }
  const init: RequestInit & { duplex?: 'half' } = { method: req.method, headers };
  if (req.method !== 'GET' && req.method !== 'HEAD') {
    // A body parser such as express.json() has read the stream already.
    if (req.body !== undefined) {
      init.body = typeof req.body === 'string' ? req.body : JSON.stringify(req.body);
      headers.delete('content-length');
    } else {
      const pieces = req[Symbol.asyncIterator]();
      init.body = new ReadableStream({
        async pull(controller) {
          const { done, value } = await pieces.next();
          if (done) controller.close();
          else controller.enqueue(new Uint8Array(value));
        },
        // Nothing is read ahead: a route that is not ours leaves the body to `next()`.
      }, { highWaterMark: 0 });
      init.duplex = 'half';
    }
  }
  return new Request(requestUrl(req.url), init);
}

/** Write a web response to a Node one. When the client leaves, the response's stream is cancelled at once. */
export async function sendResponse(response: Response, res: ServerResponse): Promise<void> {
  response.headers.forEach((value, name) => res.setHeader(name, value));
  res.statusCode = response.status;
  const reader = response.body?.getReader();
  if (!reader) {
    res.end();
    return;
  }
  const leave = () => { reader.cancel().catch(() => {}); };
  if (res.destroyed) return leave();
  res.on('close', leave);
  res.flushHeaders();
  try {
    for (let piece = await reader.read(); !piece.done; piece = await reader.read()) {
      if (!res.write(piece.value) && !res.destroyed) {
        await new Promise<void>((resolve) => {
          const go = () => { res.off('drain', go); res.off('close', go); resolve(); };
          res.on('drain', go);
          res.on('close', go);
        });
      }
    }
    res.end();
  } catch {
    // The headers are gone, so all that is left is to break off.
    res.destroy();
  }
}

/** CORS settings, as an endpoint's options name them. */
export interface CorsRules {
  origin?: string | string[];
  methods?: string[];
  headers?: string[];
  credentials?: boolean;
}

/**
 * The CORS headers for a request from `origin`. A browser accepts one origin or
 * `*`, never a list, so of several the one that asks is named. `credentials` is
 * never combined with `*`: every site could then act with a visitor's cookies.
 */
export function corsHeaders(
  cors: boolean | string | string[] | CorsRules | undefined,
  origin?: string | null,
  headers = ['Content-Type'],
): Record<string, string> {
  if (!cors) return {};
  const rules: CorsRules = cors === true ? {} : typeof cors === 'string' || Array.isArray(cors) ? { origin: cors } : cors;
  const allowed = rules.origin === undefined ? ['*'] : [rules.origin].flat();
  const any = allowed.includes('*');
  // Without an Origin header there is no browser to tell; the only allowed origin is named all the same.
  const named = any ? '*' : allowed.find((entry) => entry === origin) ?? (allowed.length === 1 ? allowed[0] : undefined);
  return {
    ...(named !== undefined && { 'Access-Control-Allow-Origin': named }),
    ...(allowed.length > 1 && !any && { 'Vary': 'Origin' }),
    'Access-Control-Allow-Methods': (rules.methods ?? ['GET', 'POST', 'OPTIONS']).join(', '),
    'Access-Control-Allow-Headers': (rules.headers ?? headers).join(', '),
    ...(rules.credentials && named !== undefined && !any && { 'Access-Control-Allow-Credentials': 'true' }),
  };
}
