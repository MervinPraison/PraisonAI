/** Reading `text/event-stream` responses. */
import { Logger } from '../utils/logger';

/** The bytes of a response body; leaving early closes the connection. */
function readBytes(body: any): AsyncIterable<Uint8Array> {
  // Node streams, and web streams in runtimes that can iterate them.
  const iterate = body[Symbol.asyncIterator];
  return typeof iterate === 'function'
    ? { [Symbol.asyncIterator]: () => iterate.call(body) }
    : readWithReader(body);
}

async function* readWithReader(body: any): AsyncGenerator<Uint8Array, void, undefined> {
  const reader = body.getReader();
  let reading = false;
  try {
    for (;;) {
      reading = true;
      const { done, value } = await reader.read();
      if (done) return;
      reading = false;
      yield value;
    }
  } finally {
    // Still reading means that the stream ended or failed by itself.
    if (!reading) await reader.cancel?.();
    reader.releaseLock?.();
  }
}

/**
 * Cuts text that arrives in pieces into lines. Only the new piece is searched:
 * a picture can be one line of megabytes, in thousands of pieces.
 */
class LineReader {
  /** The line that has no end yet. */
  rest = '';

  /** The lines that `text` completes, without their `\n`. */
  add(text: string): string[] {
    const lines = text.split('\n');
    lines[0] = this.rest + lines[0];
    this.rest = lines.pop()!;
    return lines;
  }
}

let toldAboutFetch = false;

/** React Native's own `fetch` gives an answer as a whole, without a body to read from. */
async function wholeText(response: Response): Promise<string> {
  const text = await response.text?.();
  if (!text) throw new Error('No response body. In React Native, pass `fetch` from "expo/fetch" to stream.');
  if (!toldAboutFetch) {
    toldAboutFetch = true;
    await Logger.warn('This `fetch` cannot stream, so answers arrive in one piece. In React Native, pass `fetch` from "expo/fetch" to stream.');
  }
  return text;
}

/** The lines of a response, as many at a time as arrive together. They end with `\n`, `\r\n` or `\r`. */
export async function* readLines(response: Response): AsyncGenerator<string[], void, undefined> {
  if (!response.body) return yield (await wholeText(response)).split(/\r\n?|\n/);
  const decoder = new TextDecoder();
  const reader = new LineReader();
  let held = '';
  for await (const bytes of readBytes(response.body)) {
    let text = decoder.decode(bytes, { stream: true });
    if (held || text.includes('\r')) {
      text = held + text;
      // The `\n` that belongs to it may come next.
      held = text.endsWith('\r') ? '\r' : '';
      text = text.slice(0, text.length - held.length).replace(/\r\n?/g, '\n');
    }
    const lines = reader.add(text);
    if (lines.length > 0) yield lines;
  }
  // The last line may come without a line end.
  const last = reader.rest + decoder.decode();
  yield held ? [last, ''] : [last];
}

/** A line of an event stream: a field, a comment, or the empty line after an event. */
const EVENT_LINE = /^(?:\s*$|:|(?:data|event|id|retry)(?::|$))/;
/** Enough for the longest error; of a page only the beginning is shown. */
const LONGEST_OTHER_TEXT = 100_000;

/** `text`, which came in place of events, with the next line of the response, if that is no part of an event either. */
export const addOtherText = (text: string, line: string): string =>
  (EVENT_LINE.test(line) || text.length > LONGEST_OTHER_TEXT ? text : `${text}${line}\n`);

/** The value of each `data:` line of a response. `noEvents` makes the error for a response that has other text and no such line. */
export async function* readEventData(response: Response, noEvents?: (text: string) => Error): AsyncGenerator<string, void, undefined> {
  let started = false;
  let other = '';
  for await (const lines of readLines(response)) {
    for (const line of lines) {
      if (line.startsWith('data:')) {
        started = true;
        yield line.replace(/^data: ?/, '');
      } else if (!started) other = addOtherText(other, line);
    }
  }
  if (noEvents && !started && other) throw noEvents(other);
}

/** Enough bytes to hold the closing `data: [DONE]` and a comment after it. */
const TAIL_BYTES = 256;

/**
 * Let a client read `response` as usual, and tell afterwards whether the server
 * closed the stream with `[DONE]`. The OpenAI client drops that line, and it is
 * the only end marker of servers that leave out `finish_reason`.
 */
export function watchForDone(response: { body?: any }): () => boolean {
  const body = response.body;
  if (!body) return () => false;
  const source = readBytes(body);
  const tail: Uint8Array[] = [];
  let size = 0;
  async function* watched() {
    for await (const chunk of source) {
      const bytes = typeof chunk === 'string' ? new TextEncoder().encode(chunk) : chunk;
      tail.push(bytes);
      size += bytes.length;
      while (size - tail[0].length >= TAIL_BYTES) size -= tail.shift()!.length;
      yield chunk;
    }
  }
  // Only the way to iterate changes: node-fetch needs its own body to cancel a request.
  Object.defineProperty(body, Symbol.asyncIterator, { configurable: true, value: watched });
  return () => {
    const decoder = new TextDecoder();
    const text = tail.map((bytes) => decoder.decode(bytes, { stream: true })).join('');
    // Model text cannot match: inside JSON a line break is always escaped.
    return /(?:^|[\r\n])data: ?\[DONE\]/.test(text);
  };
}

/** Stop words of OpenAI-compatible servers (Together, TGI) that the AI SDK does not know. */
const OTHER_STOP_REASONS = /("finish_reason"\s*:\s*)"(?:eos|eos_token|stop_sequence)"/g;

/**
 * A `fetch` for the AI SDK's OpenAI-compatible packages. They take a stream
 * without a finish reason for a broken one, also when the server closed it with
 * `[DONE]`; this adds the missing reason in front of that line.
 */
export function withFinishReasons(fetchImpl?: typeof fetch): typeof fetch {
  return async (input, init) => {
    const response = await (fetchImpl ?? globalThis.fetch)(input, init);
    const url = String((input as Request)?.url ?? input);
    if (!response.body || typeof TransformStream === 'undefined' ||
        !/\/chat\/completions(?:\?|$)/.test(url) ||
        !/text\/event-stream/i.test(response.headers.get('content-type') ?? '')) {
      return response;
    }
    const decoder = new TextDecoder();
    const encoder = new TextEncoder();
    const reader = new LineReader();
    let finished = false;
    let calledTools = false;
    const fix = (line: string): string => {
      if (/^data: ?\[DONE\]/.test(line)) {
        if (finished) return line;
        const reason = calledTools ? 'tool_calls' : 'stop';
        return `data: ${JSON.stringify({ choices: [{ index: 0, delta: {}, finish_reason: reason }] })}\n\n${line}`;
      }
      finished ||= /"finish_reason"\s*:\s*"[^"]/.test(line);
      calledTools ||= /"tool_calls"\s*:\s*\[\s*\{/.test(line);
      return line.replace(OTHER_STOP_REASONS, '$1"stop"');
    };
    const body = response.body.pipeThrough(new TransformStream<Uint8Array, Uint8Array>({
      transform(bytes, controller) {
        const lines = reader.add(decoder.decode(bytes, { stream: true }));
        if (lines.length > 0) controller.enqueue(encoder.encode(`${lines.map(fix).join('\n')}\n`));
      },
      flush(controller) {
        const rest = reader.rest + decoder.decode();
        if (rest) controller.enqueue(encoder.encode(fix(rest)));
      },
    }));
    return new Response(body, { status: response.status, statusText: response.statusText, headers: response.headers });
  };
}
