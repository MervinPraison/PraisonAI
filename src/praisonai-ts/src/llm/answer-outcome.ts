/**
 * How a model answer ended, reported the same way on every provider path.
 *
 * | What happened                       | What the caller sees                                   |
 * |-------------------------------------|--------------------------------------------------------|
 * | The model finished                  | The answer, finish reason `stop` or `tool_calls`       |
 * | The token limit cut the answer      | The partial answer, finish reason `length`             |
 * | The stream ended before the answer  | `ModelAnswerError` with code `INCOMPLETE`              |
 * | The caller aborted the request      | An error with code `CANCELLED`                         |
 * | The provider reported an error      | That error, with the provider's own message            |
 *
 * A stream that an OpenAI-compatible server closes with `[DONE]` is finished, also
 * without a finish reason: it is reported as `stop` or `tool_calls`.
 *
 * Every error raised after text had arrived carries it as `partialText`.
 */

export type ModelAnswerErrorCode = 'CANCELLED' | 'INCOMPLETE' | 'TOKEN_LIMIT';

/** A model answer that did not finish. */
export class ModelAnswerError extends Error {
  readonly code: ModelAnswerErrorCode;
  /** The text received before the answer stopped ('' when there was none). */
  readonly partialText: string;
  readonly cause?: unknown;

  constructor(code: ModelAnswerErrorCode, message: string, partialText = '', cause?: unknown) {
    super(message);
    // Callers recognise a cancelled request by this name, as with fetch.
    this.name = code === 'CANCELLED' ? 'AbortError' : 'ModelAnswerError';
    this.code = code;
    this.partialText = partialText;
    if (cause !== undefined) this.cause = cause;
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

/** For structured output, which is unusable once it is cut. */
export function cutObjectError(partialText: string): ModelAnswerError {
  return new ModelAnswerError(
    'TOKEN_LIMIT',
    'The model reached its token limit before the structured answer was complete. Raise maxTokens.',
    partialText
  );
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

/**
 * Pass a provider stream through unchanged, and reject when it stops without
 * the provider having said that the answer is finished.
 *
 * @param read - The text of a chunk, and whether it marks the end of the answer.
 */
export async function* untilFinished<T>(
  stream: AsyncIterable<T>,
  read: (chunk: T) => { text?: string | null; finished?: unknown },
  signal?: AbortSignal
): AsyncGenerator<T, void, undefined> {
  let text = '';
  let started = false;
  let finished = false;
  try {
    for await (const chunk of stream) {
      started = true;
      const part = read(chunk);
      if (part.text) text += part.text;
      if (part.finished) finished = true;
      yield chunk;
    }
  } catch (error) {
    if (signal?.aborted) throw cancelledOr(error, signal, text);
    if (started && isDroppedConnection(error)) throw incompleteAnswerError(text, error);
    throw withPartialText(error, text);
  }
  if (!finished) throw cancelledOr(undefined, signal, text) ?? incompleteAnswerError(text);
}

/** `untilFinished` for the shared `StreamChunk` shape of the providers. */
export function readStreamChunk(chunk: { text?: string; finishReason?: string }): {
  text?: string;
  finished?: unknown;
} {
  return { text: chunk.text, finished: chunk.finishReason };
}
