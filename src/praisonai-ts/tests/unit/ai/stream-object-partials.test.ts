/** generateObject() and streamObject(), with the real `ai` package. */
import { MockLanguageModelV3, simulateReadableStream } from 'ai/test';
import { z } from 'zod';
jest.mock('../../../src/ai/load-ai-sdk', () => ({
  ...jest.requireActual('../../../src/ai/load-ai-sdk'),
  loadOpenAIProvider: async () => Object.assign(() => model(), { chat: () => model(), createOpenAI: () => () => model() }),
}));
import { generateObject, streamObject } from '../../../src/ai/generate-object';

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

const messages = [{ role: 'system', content: 'Be brief.' }, { role: 'user', content: 'hi' }] as any[];
const counts = { promptTokens: 1, completionTokens: 1, totalTokens: 2 };

it('generateObject() takes a model object and system messages, counts tokens and calls onFinish', async () => {
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
  const ready = new MockLanguageModelV3({
    doGenerate: async () => ({ content: [{ type: 'text', text: '{"story":"x"}' }], finishReason: { unified: 'stop', raw: 'stop' }, usage, warnings: [] }),
  });
  const onFinish = jest.fn();
  const result = await generateObject({ model: ready as any, schema: schema as any, messages, onFinish });
  expect(result).toMatchObject({ object: { story: 'x' }, usage: counts });
  expect(onFinish.mock.calls).toEqual([[result]]);
  expect(ready.doGenerateCalls[0].prompt.map(({ role }) => role)).toEqual(['system', 'user']);
  expect(warn).not.toHaveBeenCalled();
  warn.mockRestore();
});

it('streamObject() counts tokens under the documented names', async () => {
  const onFinish = jest.fn();
  const result = await streamObject({ model: model(), schema: schema as any, messages, onFinish, onPartialObject: () => {} });
  expect(await result.usage).toMatchObject(counts);
  for await (const _ of result.partialObjectStream); // to its end, where onFinish is called
  expect(onFinish).toHaveBeenCalledWith(expect.objectContaining({ usage: expect.objectContaining(counts) }));
});
