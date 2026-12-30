/** Answers for `useChat` that go on while the page reloads: see {@link ResumableStreams}. */
import { randomUUID } from '../utils/uuid';
import {
  defaultErrorText, tasksFor, toUIMessageStreamResponse, UI_MESSAGE_STREAM_HEADERS,
  type UIMessageStreamErrorOptions, type UIMessageStreamSource, type UIMessageStreamTaskOptions,
} from './ui-message';

export interface ResumableStreamsOptions {
  /** How long a finished answer can still be read. Seconds. Default: 60. */
  keepSeconds?: number;
  /**
   * Bytes kept for each answer. Past it a new reader gets 204. A reader that falls this far
   * behind, and at least 1 MiB, is cut off. Default: 4 MiB.
   */
  maxBytes?: number;
  /** Bytes kept for all answers together. Past it the oldest are no longer kept, finished ones first. Default: 256 MiB. */
  maxTotalBytes?: number;
  /** Seconds an answer goes on without any reader. Default: 120. */
  abandonedSeconds?: number;
}

export interface ResumableStreamStartOptions extends UIMessageStreamErrorOptions, UIMessageStreamTaskOptions {
  /**
   * Id of the message that the page gets. Store the answer under the same id, so that a page
   * which has it already replaces it instead of showing it twice. An answer that continues
   * the last message of the assistant needs the id of that one. Default: a new id.
   */
  messageId?: string;
}

/** Always a copy: whoever reads a piece may take its memory away. */
function join(pieces: readonly Uint8Array[]): Uint8Array {
  const whole = new Uint8Array(pieces.reduce((size, { byteLength }) => size + byteLength, 0));
  let at = 0;
  for (const piece of pieces) {
    whole.set(piece, at);
    at += piece.byteLength;
  }
  return whole;
}

const lastWords = (chunks: object[]) => new TextEncoder().encode(`${chunks.map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`).join('')}data: [DONE]\n\n`);

/** A timer that does not keep a server from ending. `Infinity`, and what is too long for a timer, never comes. */
function later(ms: number, action: () => void): ReturnType<typeof setTimeout> | undefined {
  if (ms >= 2 ** 31) return undefined;
  const timer = setTimeout(action, ms);
  (timer as { unref?: () => void }).unref?.();
  return timer;
}

/** One page that reads an answer. */
interface Reader {
  /** What it has not taken yet. The pieces are shared, so a slow reader costs little. */
  waiting: Uint8Array[];
  bytes: number;
  /** It has begun to read: a response that nobody sends is no reader. */
  reads: boolean;
  /** Why it was cut off. */
  lost?: string;
  wake?: () => void;
}

/** Small pieces that are kept become one after this many: each has a cost of its own, larger than a word of text. */
const PIECES = 256;

/** A page may always be this many bytes behind, however little is kept. */
const MIN_BACKLOG = 1024 ** 2;

/** What a page gets at once, about. The copy is its own, so a page that stops reading holds no more than this. */
const PORTION = 64 * 1024;

/** Pages that read one answer. A phone that lost its connection may count for minutes, so the oldest makes room. */
const MAX_READERS = 100;

/** One answer, from its start until it is forgotten. */
class Answer {
  /** A new reader can still get it from its beginning. */
  whole = true;
  ended = false;
  /** Forgets the ended answer. */
  timer?: ReturnType<typeof setTimeout>;
  private readonly stopper = new AbortController();
  private readonly readers = new Set<Reader>();
  private kept: Uint8Array[] = [];
  private keptBytes = 0;
  /** So many of the last `kept` are still small pieces. */
  private small = 0;
  private body?: ReadableStreamDefaultReader<Uint8Array>;
  /** What is at work, to say that it was stopped with the answer. */
  private tasks?: ReturnType<typeof tasksFor>;
  private abandoned?: ReturnType<typeof setTimeout>;

  constructor(
    private readonly limits: { maxBytes: number; abandonedSeconds: number },
    /** Hears of every change of the bytes that are kept. */
    private readonly onKept: (change: number) => void,
    private readonly onEnd: () => void,
  ) {}

  async run(source: (signal: AbortSignal) => UIMessageStreamSource | Promise<UIMessageStreamSource>, options: ResumableStreamStartOptions): Promise<void> {
    try {
      let stream = await source(this.stopper.signal);
      // ai 4 would answer in its own format.
      if (!(Symbol.asyncIterator in stream) && !stream.toUIMessageStreamResponse) stream = stream.textStream;
      const { messageId = randomUUID() } = options;
      if (options.showTasks) this.tasks = tasksFor(options.messageId);
      // `keepId`: chunks that come with an id keep it, unless the caller gave one.
      const settings = { ...options, messageId, showTasks: this.tasks as unknown as boolean, keepId: !options.messageId };
      const body = toUIMessageStreamResponse(stream, settings).body!.getReader();
      if (this.ended) return void body.cancel().catch(() => {});
      this.body = body;
      for (let piece = await body.read(); !piece.done; piece = await body.read()) this.add(piece.value);
      this.end();
    } catch (error) {
      if (this.ended) return;
      let errorText = 'An error occurred.';
      try {
        errorText = (options.onError ?? defaultErrorText)(error);
      } catch { /* the page is told all the same */ }
      this.end({ type: 'error', errorText });
    }
  }

  /** Everything from the beginning, and then what comes. */
  read(): Response {
    this.pack();
    const reader: Reader = { waiting: [...this.kept], bytes: this.keptBytes, reads: false };
    if (!this.ended) {
      if (this.readers.size >= MAX_READERS) this.lose([...this.readers][0], 'Too many pages read this answer.');
      this.readers.add(reader);
      // A page that comes back has the whole time to begin.
      clearTimeout(this.abandoned);
      this.abandoned = undefined;
      this.watch();
    }
    return new Response(new ReadableStream<Uint8Array>({
      pull: async (controller) => {
        if (!reader.reads) {
          reader.reads = true;
          this.watch();
        }
        while (reader.waiting.length === 0 && !this.ended && !reader.lost) {
          await new Promise<void>((resolve) => { reader.wake = resolve; });
        }
        if (reader.lost) return controller.error(new Error(reader.lost));
        if (reader.waiting.length === 0) return controller.close();
        let count = 0;
        let bytes = 0;
        while (count < reader.waiting.length && bytes < PORTION) bytes += reader.waiting[count++].byteLength;
        controller.enqueue(join(reader.waiting.splice(0, count)));
        reader.bytes -= bytes;
      },
      cancel: () => {
        reader.waiting = [];
        this.readers.delete(reader);
        this.watch();
      },
      // Nothing is taken before somebody reads.
    }, { highWaterMark: 0 }), { headers: UI_MESSAGE_STREAM_HEADERS });
  }

  /** False when it had ended. Does not wait for the source, which may not listen. */
  stop(): boolean {
    if (this.ended) return false;
    this.end(...this.tasks?.end() ?? [], { type: 'abort' });
    this.stopper.abort();
    this.body?.cancel().catch(() => {});
    return true;
  }

  /** Readers of now go on. New ones get nothing. */
  forget(): void {
    clearTimeout(this.timer);
    this.whole = false;
    this.kept = [];
    this.small = 0;
    this.onKept(-this.keptBytes);
    this.keptBytes = 0;
  }

  private add(piece: Uint8Array): void {
    if (this.ended) return;
    for (const reader of this.readers) {
      if (reader.bytes > Math.max(this.limits.maxBytes, MIN_BACKLOG)) {
        this.lose(reader, 'This reader was too slow for the answer.');
      } else {
        reader.waiting.push(piece);
        reader.bytes += piece.byteLength;
        reader.wake?.();
      }
    }
    if (!this.whole) return;
    if (this.keptBytes + piece.byteLength > this.limits.maxBytes) return this.forget();
    this.kept.push(piece);
    this.keptBytes += piece.byteLength;
    if (++this.small >= PIECES) this.pack();
    this.onKept(piece.byteLength);
  }

  private lose(reader: Reader, why: string): void {
    reader.lost = why;
    reader.waiting = [];
    this.readers.delete(reader);
    this.watch();
    reader.wake?.();
  }

  private end(...chunks: object[]): void {
    if (this.ended) return;
    if (chunks.length) this.add(lastWords(chunks));
    this.ended = true;
    clearTimeout(this.abandoned);
    this.pack();
    for (const reader of this.readers) reader.wake?.();
    this.readers.clear();
    this.onEnd();
  }

  private pack(): void {
    if (this.small > 1) this.kept.push(join(this.kept.splice(-this.small)));
    this.small = 0;
  }

  /** Stops an answer that nobody reads any more, or that nobody began to read. */
  private watch(): void {
    if (this.ended) return;
    if ([...this.readers].some(({ reads }) => reads)) {
      clearTimeout(this.abandoned);
      this.abandoned = undefined;
      return;
    }
    // The first reader needs a moment to come, whatever the limit.
    const seconds = this.readers.size > 0 ? Math.max(this.limits.abandonedSeconds, 10) : this.limits.abandonedSeconds;
    this.abandoned ??= later(seconds * 1000, () => this.stop());
  }
}

/**
 * Lets a page pick up a running answer after a reload or a lost connection: `useChat({ resume: true })`
 * of the AI SDK (ai 5 and later). The answer runs once, on the server. Each page that reads it
 * gets it from the beginning and then live, and it goes on while no page reads, for `abandonedSeconds`.
 * At most 100 pages read one answer: the next one ends the oldest.
 *
 * Answers are kept in the memory of this process. Several servers need one address for each chat
 * (sticky sessions), or a store of their own. The process has to go on when a response has
 * ended, which a serverless function may not do.
 *
 * `chatId` comes from the browser: check that the visitor may read this chat before you call
 * `resume()`, `start()` or `stop()`.
 *
 * Only `stop()` stops an answer: for the server, `stop()` of `useChat` looks like a page that left.
 * So a stop button calls both.
 *
 * @example Next.js
 * ```typescript
 * // lib/streams.ts. Routes may be loaded more than once, so there is one for the process.
 * const shared = globalThis as { streams?: ResumableStreams };
 * export const streams = (shared.streams ??= new ResumableStreams());
 *
 * // app/api/chat/route.ts
 * export async function POST(req: Request) {
 *   const { id, messages } = await req.json();
 *   if (!(await mayRead(req, id))) return new Response(null, { status: 403 });
 *   const agent = new Agent({ instructions: 'You are helpful' });
 *   // Not `req.signal`: it aborts when the page reloads.
 *   return streams.start(id, (signal) => agent.streamEvents(textOf(messages.at(-1)), { signal }));
 * }
 *
 * // app/api/chat/[id]/stream/route.ts
 * export async function GET(req: Request, { params }: { params: Promise<{ id: string }> }) {
 *   const { id } = await params;
 *   if (!(await mayRead(req, id))) return new Response(null, { status: 403 });
 *   return streams.resume(id);
 * }
 *
 * // In the page: useChat({ id, messages: storedMessages, resume: true })
 * ```
 */
export class ResumableStreams {
  private readonly limits: Required<ResumableStreamsOptions>;
  /** The last answer of each chat, the oldest first. */
  private readonly answers = new Map<string, Answer>();
  /** Bytes kept for all of them. */
  private total = 0;

  constructor(options: ResumableStreamsOptions = {}) {
    const { keepSeconds = 60, maxBytes = 4 * 1024 ** 2, maxTotalBytes = 256 * 1024 ** 2, abandonedSeconds = 120 } = options;
    this.limits = { keepSeconds, maxBytes, maxTotalBytes, abandonedSeconds };
    for (const [name, value] of Object.entries(this.limits)) {
      if (!(typeof value === 'number' && value >= 0)) throw new RangeError(`ResumableStreams: ${name} must be a number from 0 on, not ${value}`);
    }
  }

  /**
   * Start an answer. The page that asked reads it, and it goes on when that page leaves. An
   * answer that still runs in this chat is cancelled.
   *
   * @param source - makes the answer: a stream of an agent, a team or a flow, or the result of
   *   `streamText()`. Hand on its `signal`, or a stop does not reach the model.
   */
  start(
    chatId: string,
    source: (signal: AbortSignal) => UIMessageStreamSource | Promise<UIMessageStreamSource>,
    options: ResumableStreamStartOptions = {},
  ): Response {
    // Without one, strangers would share a chat.
    if (typeof chatId !== 'string' || !chatId) throw new TypeError(`ResumableStreams.start(): chatId must be a text, not ${JSON.stringify(chatId)}`);
    const before = this.answers.get(chatId);
    before?.stop();
    before?.forget();
    this.answers.delete(chatId);
    const answer: Answer = new Answer(this.limits, (change) => this.count(change), () => {
      answer.timer = later(this.limits.keepSeconds * 1000, () => this.drop(chatId, answer));
    });
    this.answers.set(chatId, answer);
    const response = answer.read();
    void answer.run(source, options);
    return response;
  }

  /** For `GET <api>/<chat id>/stream`: everything from the beginning and then live, or 204 when there is nothing to read. */
  resume(chatId: string): Response {
    const answer = this.answers.get(chatId);
    return answer?.whole ? answer.read() : new Response(null, { status: 204, headers: { 'Cache-Control': 'no-store' } });
  }

  /** The stop button: ends the answer for every page that reads it. False when nothing runs. */
  stop(chatId: string): boolean {
    return this.answers.get(chatId)?.stop() ?? false;
  }

  private drop(chatId: string, answer: Answer): void {
    answer.forget();
    if (this.answers.get(chatId) === answer) this.answers.delete(chatId);
  }

  private count(change: number): void {
    this.total += change;
    if (change <= 0 || this.total <= this.limits.maxTotalBytes) return;
    for (const ended of [true, false]) {
      for (const [chatId, answer] of this.answers) {
        if (this.total <= this.limits.maxTotalBytes) return;
        if (answer.ended !== ended) continue;
        if (ended) this.drop(chatId, answer);
        else answer.forget();
      }
    }
  }
}
