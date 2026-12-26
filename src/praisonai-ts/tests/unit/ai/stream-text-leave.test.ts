/** Leaving a `streamText()` answer early stops the model, unless something else still needs the answer. */
import { getEventListeners } from 'node:events';
import { createOpenAI } from '@ai-sdk/openai';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { streamText } from '../../../src/ai/generate-text';

describe('a streamText() answer', () => {
  let server: ModelServer;
  let signal: AbortSignal;
  beforeAll(async () => { server = await startModelServer(() => ({ text: 'one two three four five six', gapMs: 10 })); });
  afterAll(() => server.close());
  beforeEach(() => { signal = new AbortController().signal; });

  const ask = () => streamText({
    model: createOpenAI({ apiKey: 'dummy', baseURL: server.url }).chat('gpt-4o-mini') as any,
    prompt: 'x', maxRetries: 0, abortSignal: signal,
  });
  const read = async (stream: AsyncIterable<any>) => {
    let text = '';
    for await (const piece of stream) text += typeof piece === 'string' ? piece : piece.textDelta ?? '';
    return text;
  };

  it.each<[string, (result: any) => Promise<unknown>]>([
    ['textStream loop', async ({ textStream }) => { for await (const _piece of textStream) break; }],
    ['fullStream loop', async ({ fullStream }) => { for await (const part of fullStream) if (part.type === 'text-delta') break; }],
    ['web response', async (result) => {
      const reader = result.toDataStreamResponse().body.getReader();
      await reader.read();
      await reader.cancel();
    }],
    ['response made of textStream', async ({ textStream }) => {
      const reader = new Response(textStream.pipeThrough(new TextEncoderStream())).body!.getReader();
      await reader.read();
      await reader.cancel();
    }],
  ])('stops when its %s is left', async (_name, leave) => {
    const before = server.aborted;
    await leave(await ask());
    await server.waitForAborts(before + 1);
    expect(getEventListeners(signal, 'abort')).toHaveLength(0);
  });

  it.each<[string, (result: any) => Promise<unknown>]>([
    ['the loop reads to the end', ({ textStream }) => read(textStream)],
    ['the text is asked for after the loop is left', async (result) => {
      for await (const _piece of result.textStream) break;
      return result.text;
    }],
    ['a second loop still reads', async ({ textStream, fullStream }) => {
      const all = read(fullStream);
      for await (const _piece of textStream) break;
      return all;
    }],
  ])('goes on while %s', async (_name, use) => {
    const before = server.aborted;
    expect(await use(await ask())).toBe('one two three four five six');
    expect(server.aborted).toBe(before);
    expect(getEventListeners(signal, 'abort')).toHaveLength(0);
  });
});
