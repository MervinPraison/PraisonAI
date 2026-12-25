/** `onPartialObject` of streamObject(), with the real `ai` package. */
import { MockLanguageModelV3, simulateReadableStream } from 'ai/test';
import { z } from 'zod';
jest.mock('../../../src/ai/load-ai-sdk', () => ({
  ...jest.requireActual('../../../src/ai/load-ai-sdk'),
  loadOpenAIProvider: async () => Object.assign(() => model(), { chat: () => model(), createOpenAI: () => () => model() }),
}));
import { streamObject } from '../../../src/ai/generate-object';

const usage = { inputTokens: { total: 1 }, outputTokens: { total: 1 } } as any;
const model = () => new MockLanguageModelV3({
  doStream: async () => ({
    stream: simulateReadableStream({
      chunks: [
        { type: 'text-start', id: '1' },
        { type: 'text-delta', id: '1', delta: '{"story":"Once' },
        { type: 'text-delta', id: '1', delta: ' upon"}' },
        { type: 'text-end', id: '1' },
        { type: 'finish', finishReason: { unified: 'stop', raw: 'stop' }, usage },
      ] as any[],
    }),
  }),
}) as any;
const schema = z.object({ story: z.string() });

it('calls onPartialObject and answers without the stream being read', async () => {
  const seen: any[] = [];
  const result = await streamObject<{ story: string }>({ model: 'gpt-4o-mini', schema: schema as any, prompt: 'hi', onPartialObject: (partial) => { seen.push(partial); } });
  expect(await result.object).toEqual({ story: 'Once upon' });
  expect(seen).toEqual([{ story: 'Once' }, { story: 'Once upon' }]);
  const read: any[] = [];
  for await (const partial of result.partialObjectStream) read.push(partial);
  expect(read).toEqual(seen);
}, 5000);
