/** Reading `text/event-stream` responses. */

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

/** The value of each `data:` line of a response. */
export async function* readEventData(response: Response): AsyncGenerator<string, void, undefined> {
  if (!response.body) throw new Error('No response body');
  const decoder = new TextDecoder();
  let buffer = '';
  const data = (line: string) => line.replace(/^data: ?/, '');
  for await (const bytes of readBytes(response.body)) {
    buffer += decoder.decode(bytes, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() ?? '';
    for (const line of lines) if (line.startsWith('data:')) yield data(line);
  }
  // The last line may come without a line end.
  buffer += decoder.decode();
  if (buffer.startsWith('data:')) yield data(buffer);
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
    let buffer = '';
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
        buffer += decoder.decode(bytes, { stream: true });
        const end = buffer.lastIndexOf('\n') + 1;
        if (end === 0) return;
        const lines = buffer.slice(0, end - 1).split('\n').map(fix).join('\n');
        buffer = buffer.slice(end);
        controller.enqueue(encoder.encode(`${lines}\n`));
      },
      flush(controller) {
        const rest = buffer + decoder.decode();
        if (rest) controller.enqueue(encoder.encode(fix(rest)));
      },
    }));
    return new Response(body, { status: response.status, statusText: response.statusText, headers: response.headers });
  };
}
