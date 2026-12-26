/**
 * How a model answer ended, reported the same way on every provider path.
 *
 * | What happened                       | What the caller sees                                   |
 * |-------------------------------------|--------------------------------------------------------|
 * | The model finished                  | The answer, finish reason `stop` or `tool_calls`       |
 * | The token limit cut the answer      | The partial answer, finish reason `length`             |
 * | The stream ended before the answer  | `ModelAnswerError` with code `INCOMPLETE`              |
 * | The caller aborted the request      | An error with code `CANCELLED`                         |
 * | The agent's time limit was reached  | `ModelAnswerError` with code `TIME_LIMIT`              |
 * | The model or a filter refused       | The model's words; without any, code `REFUSED`         |
 * | The provider reported an error      | That error, with the provider's own message            |
 *
 * A stream that an OpenAI-compatible server closes with `[DONE]` is finished, also
 * without a finish reason: it is reported as `stop` or `tool_calls`.
 *
 * Every error raised after text had arrived carries it as `partialText`.
 */

import { LLMError } from '../errors-base';
import { jsonIn } from '../schema/json-in-text';

export type ModelAnswerErrorCode = 'CANCELLED' | 'TIME_LIMIT' | 'INCOMPLETE' | 'TOKEN_LIMIT' | 'INVALID_OUTPUT' | 'REFUSED';

/**
 * Another try can give a whole or a fitting answer. No client makes it by itself: the first one was paid for.
 * An agent with `retry` asks again after `INCOMPLETE`, unless the caller has seen a part of the answer.
 */
const WORTH_ANOTHER_TRY = new Set<ModelAnswerErrorCode>(['INCOMPLETE', 'INVALID_OUTPUT']);

/** A model answer that did not finish, or that does not fit the schema it was asked for (`INVALID_OUTPUT`). */
export class ModelAnswerError extends LLMError {
  readonly code: ModelAnswerErrorCode;
  /** The text received before the answer stopped ('' when there was none). */
  readonly partialText: string;

  constructor(code: ModelAnswerErrorCode, message: string, partialText = '', cause?: unknown) {
    super(message, { cause, isRetryable: WORTH_ANOTHER_TRY.has(code), errorCategory: code === 'INVALID_OUTPUT' ? 'format_error' : 'unknown' });
    // Callers recognise a cancelled request by this name, as with fetch.
    // A time limit has Python's name: called a timeout, it would be tried again as a passing one.
    this.name = code === 'CANCELLED' ? 'AbortError' : code === 'TIME_LIMIT' ? 'InterruptedError' : 'ModelAnswerError';
    this.code = code;
    this.partialText = partialText;
  }

  toString(): string {
    return `${this.name}: ${this.message}`;
  }
}

export function incompleteAnswerError(partialText = '', cause?: unknown): ModelAnswerError {
  return new ModelAnswerError(
    'INCOMPLETE',
    'The model stream ended before the answer was complete.',
    partialText,
    cause
  );
}

/** For calls that return only text, where an empty string would hide the reason. */
export function tokenLimitError(): ModelAnswerError {
  return new ModelAnswerError(
    'TOKEN_LIMIT',
    'The model reached its token limit before writing an answer. Raise maxTokens, or lower the reasoning effort.'
  );
}

/** For an answer that a safety filter withheld, or that the model refused without a word. */
export function refusedError(partialText = ''): ModelAnswerError {
  return new ModelAnswerError(
    'REFUSED',
    'The model, or the safety filter of its provider, refused to answer. Word the request differently, or use another model.',
    partialText
  );
}

/** What the model said. OpenAI puts a refusal in a field of its own, and leaves `content` empty. */
export const spokenText = (message?: { content?: unknown; refusal?: string | null }): string =>
  (message?.content || message?.refusal || '') as string;

/** For structured output, which is unusable once it is cut. */
export function cutObjectError(partialText: string): ModelAnswerError {
  return new ModelAnswerError(
    'TOKEN_LIMIT',
    'The model reached its token limit before the structured answer was complete. Raise maxTokens.',
    partialText
  );
}

/** The model answered, but not in the form that was asked for. `partialText` is the whole answer. */
export function invalidOutputError(problem: string, answer: string): ModelAnswerError {
  return new ModelAnswerError('INVALID_OUTPUT', `The answer does not fit the output schema: ${problem}.`, answer);
}

/** The value of a structured answer. `cut`: the length limit ended the answer. */
export function readObject<T>(text: string, cut: boolean): T {
  const found = jsonIn(text);
  if (found) return found.value;
  throw cut ? cutObjectError(text) : invalidOutputError(text.trim() ? 'it is not valid JSON' : 'it is empty', text);
}

/** `error`, or a `CANCELLED` error in its place when the caller had aborted. */
export function cancelledOr(error: unknown, signal?: AbortSignal, partialText = ''): unknown {
  if (!signal?.aborted || error instanceof ModelAnswerError) return error;
  return new ModelAnswerError('CANCELLED', 'The request was cancelled.', partialText, signal.reason ?? error);
}

const DROPPED_CODES = new Set(['UND_ERR_SOCKET', 'ECONNRESET', 'EPIPE', 'ERR_STREAM_PREMATURE_CLOSE']);

/** Whether the connection itself broke, as opposed to the provider sending an error. */
export function isDroppedConnection(error: unknown): boolean {
  const seen = new Set<unknown>();
  let current = error as { code?: unknown; cause?: unknown; message?: unknown } | undefined;
  while (current && typeof current === 'object' && !seen.has(current)) {
    seen.add(current);
    if (DROPPED_CODES.has(String(current.code))) return true;
    if ((current as object) instanceof TypeError && /^(terminated|network error)$/i.test(String(current.message))) return true;
    current = current.cause as typeof current;
  }
  return false;
}

/** Keep the text that had already arrived on a provider's own error. */
export function withPartialText<T>(error: T, partialText: string): T {
  if (partialText && error instanceof Error && Object.isExtensible(error) && !('partialText' in error)) {
    Object.assign(error, { partialText });
  }
  return error;
}

/** Keep what an answer cost on the error that takes its place, so that a budget can count it. Not printed. */
export function withUsage<T>(error: T, usage: unknown): T {
  if (usage && error instanceof Error && Object.isExtensible(error)) Object.defineProperty(error, 'usage', { value: usage, configurable: true });
  return error;
}

/** The text of a chunk, and whether it marks the end of the answer. */
interface AnswerPart {
  text?: string | null;
  finished?: unknown;
}

/** What has arrived of a streamed answer, and the error to throw when it is not whole. */
class StreamedAnswer {
  private text = '';
  private started = false;
  private finished = false;

  constructor(private readonly signal?: AbortSignal) {}

  add(part: AnswerPart): void {
    this.started = true;
    if (part.text) this.text += part.text;
    if (part.finished) this.finished = true;
  }

  failure(error: unknown): unknown {
    if (this.signal?.aborted) return cancelledOr(error, this.signal, this.text);
    if (this.started && isDroppedConnection(error)) return incompleteAnswerError(this.text, error);
    return withPartialText(error, this.text);
  }

  throwUnlessFinished(): void {
    if (!this.finished) throw cancelledOr(undefined, this.signal, this.text) ?? incompleteAnswerError(this.text);
  }
}

/**
 * Pass a provider stream through unchanged, and reject when it stops without
 * the provider having said that the answer is finished.
 *
 * @param onEnd - Called once when the stream is over, however it ended.
 */
export async function* untilFinished<T>(
  stream: AsyncIterable<T>,
  read: (chunk: T) => AnswerPart,
  signal?: AbortSignal,
  onEnd?: () => void
): AsyncGenerator<T, void, undefined> {
  const answer = new StreamedAnswer(signal);
  try {
    for await (const chunk of stream) {
      answer.add(read(chunk));
      yield chunk;
    }
  } catch (error) {
    throw answer.failure(error);
  } finally {
    onEnd?.();
  }
  answer.throwUnlessFinished();
}

/**
 * {@link untilFinished} for a caller that does all its work in `read`: one step
 * less for every token. What `read` throws is the caller's own error and stays as it is.
 */
export async function readUntilFinished<T>(
  stream: AsyncIterable<T>,
  read: (chunk: T) => AnswerPart,
  signal?: AbortSignal,
  onEnd?: () => void
): Promise<void> {
  const answer = new StreamedAnswer(signal);
  let reading = false;
  try {
    for await (const chunk of stream) {
      reading = true;
      answer.add(read(chunk));
      reading = false;
    }
  } catch (error) {
    throw reading ? error : answer.failure(error);
  } finally {
    onEnd?.();
  }
  answer.throwUnlessFinished();
}

/** `untilFinished` for the shared `StreamChunk` shape of the providers. */
export function readStreamChunk(chunk: { text?: string; finishReason?: string }): {
  text?: string;
  finished?: unknown;
} {
  return { text: chunk.text, finished: chunk.finishReason };
}
