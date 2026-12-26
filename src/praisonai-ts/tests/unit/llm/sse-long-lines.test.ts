/**
 * One line of an event stream can be megabytes long (a picture as base64) and
 * arrives in small pieces. Reading it must stay cheap and must not change it.
 */
import { readEventData, withFinishReasons } from '../../../src/llm/sse';
import { processorTime } from '../../helpers/wait';

/** A response whose body arrives `size` bytes at a time. */
function inPieces(text: string, size: number): Response {
  const bytes = new TextEncoder().encode(text);
  let at = 0;
  const body = new ReadableStream<Uint8Array>({
    pull(controller) {
      if (at >= bytes.length) return controller.close();
      controller.enqueue(bytes.slice(at, at += size));
    },
  });
  return new Response(body, { headers: { 'content-type': 'text/event-stream' } });
}

const fixed = async (text: string, size: number): Promise<string> =>
  (await withFinishReasons(async () => inPieces(text, size))('http://localhost/v1/chat/completions')).text();

async function data(text: string, size: number): Promise<string[]> {
  const values: string[] = [];
  for await (const value of readEventData(inPieces(text, size))) values.push(value);
  return values;
}

describe('event streams that arrive in pieces', () => {
  const text = 'data: {"a":"é"}\n\n: note\ndata: {"finish_reason":"eos"}\r\n\ndata: last';

  it.each([1, 2, 7, 1000])('are the same in pieces of %s bytes', async (size) => {
    expect(await data(text, size)).toEqual(['{"a":"é"}', '{"finish_reason":"eos"}', 'last']);
    expect(await fixed(text, size)).toBe(text.replace('"eos"', '"stop"'));
  });

  it('take time in proportion to the length of a line', async () => {
    // Searching the whole pending line for every piece took several seconds.
    const line = `data: {"x":"${'a'.repeat(4 * 1024 * 1024)}"}`;
    expect(await processorTime(async () => {
      expect((await data(`${line}\n\n`, 1400))[0]).toHaveLength(line.length - 6);
      expect(await fixed(`${line}\n\n`, 1400)).toHaveLength(line.length + 2);
    })).toBeLessThan(5000);
  });
});
