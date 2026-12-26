/** @chonkiejs/core has no public constructors: its chunkers are made with `create()`. */
import { ChonkieAdapter } from '../../../src/knowledge/chonkie-adapter';

const created: Array<Record<string, unknown>> = [];
jest.mock('@chonkiejs/core', () => {
  class SentenceChunker {
    constructor(private readonly size: number) {
      if (typeof size !== 'number') throw new Error('private constructor');
    }
    static async create(options: { chunkSize: number }) {
      created.push(options);
      return new SentenceChunker(options.chunkSize);
    }
    chunk = async (text: string) => [{ text, startIndex: 0, endIndex: text.length, tokenCount: this.size }];
  }
  return { SentenceChunker };
}, { virtual: true });

it('uses the installed package', async () => {
  const adapter = new ChonkieAdapter({ strategy: 'sentence', chunkSize: 100 });
  expect(await adapter.chunk('One. Two.')).toMatchObject([{ content: 'One. Two.', endOffset: 9, tokens: 100 }]);
  expect(adapter.isUsingChonkie()).toBe(true);
  expect(created).toMatchObject([{ chunkSize: 100, chunkOverlap: 50 }]);
});
