/**
 * Chunking Unit Tests (TDD - Write tests first)
 */

import { describe, it, expect } from '@jest/globals';
import { spawnSync } from 'child_process';
import { resolve } from 'path';
import { Chunking } from '../../../src/knowledge/chunking';

describe('Chunking', () => {
  describe('Text Chunking', () => {
    it.each<[string, string[]]>([
      ['The item costs $3.99. Delivery is free.', ['The item costs $3.99.', 'Delivery is free.']],
      ['Use version 1.2.3. Then restart.', ['Use version 1.2.3.', 'Then restart.']],
    ])('keeps numeric periods inside a sentence: %s', (text, expected) => {
      const chunker = new Chunking({ strategy: 'sentence' });
      for (const chunks of [chunker.chunk(text), chunker.chunkBySentence(text)]) {
        expect(chunks.map(({ content }) => content)).toEqual(expected);
        for (const chunk of chunks) {
          expect(text.slice(chunk.startOffset, chunk.endOffset)).toBe(chunk.content);
        }
      }
    });

    it.each([
      { chunkSize: 0 }, { chunkSize: -1 }, { chunkSize: NaN },
      { chunkSize: Infinity }, { chunkSize: 1.5 },
      { chunkSize: 20, overlap: 20 }, { chunkSize: 20, overlap: 21 },
      { overlap: -1 }, { overlap: NaN }, { overlap: Infinity }, { overlap: 0.5 },
    ])('rejects invalid size/overlap configuration %j', async config => {
      const { Chunking } = await import('../../../src/knowledge/chunking');
      expect(() => new Chunking(config)).toThrow(RangeError);
    });

    it('terminates with complete coverage when a small chunk uses the default overlap', () => {
      // Isolate the historical unbounded loop so it cannot exhaust the test runner.
      const source = resolve(__dirname, '../../../src/knowledge/chunking.ts');
      const script = `
        const assert = require('assert/strict');
        const { Chunking } = require(${JSON.stringify(source)});
        const text = 'abcdefghijklmnopqrst'.repeat(5);
        for (const chunkSize of [1, 2, 20, 50, 51, 100]) {
          const chunks = new Chunking({chunkSize}).chunk(text);
          assert.ok(chunks.length > 0 && chunks.length <= text.length);
          let covered = 0;
          for (const chunk of chunks) {
            assert.ok(chunk.startOffset <= covered);
            assert.ok(chunk.endOffset > covered);
            assert.equal(text.slice(chunk.startOffset, chunk.endOffset), chunk.content);
            assert.ok(chunk.content.length <= chunkSize);
            covered = chunk.endOffset;
          }
          assert.equal(covered, text.length);
          if (chunkSize <= 50) {
            assert.ok(chunks.length <= Math.ceil(text.length / (chunkSize - Math.floor(chunkSize / 10))));
          }
        }
        assert.equal(new Chunking({chunkSize: 51}).chunk(text).length, 50);
        assert.equal(new Chunking({chunkSize: 20, overlap: 19}).chunk(text).length, 81);
      `;
      const result = spawnSync(process.execPath, [
        '--max-old-space-size=128', '-r', 'ts-node/register/transpile-only', '-e', script,
      ], { timeout: 10000, encoding: 'utf-8' });
      expect(result.error).toBeUndefined();
      expect(result.status).toBe(0);
    });

    it('should chunk text by size', async () => {
      const { Chunking } = await import('../../../src/knowledge/chunking');
      const chunker = new Chunking({ chunkSize: 100, overlap: 20 });
      const text = 'A'.repeat(250);
      const chunks = chunker.chunk(text);
      expect(chunks.length).toBeGreaterThan(1);
    });

    it('should respect overlap', async () => {
      const { Chunking } = await import('../../../src/knowledge/chunking');
      const chunker = new Chunking({ chunkSize: 50, overlap: 10 });
      const text = 'Word '.repeat(30);
      const chunks = chunker.chunk(text);
      expect(chunks.length).toBeGreaterThan(2);
    });

    it('should chunk by sentences', async () => {
      const { Chunking } = await import('../../../src/knowledge/chunking');
      const chunker = new Chunking({ strategy: 'sentence' });
      const text = 'First sentence. Second sentence. Third sentence.';
      const chunks = chunker.chunkBySentence(text);
      expect(chunks.length).toBe(3);
    });

    it.each([
      'First sentence. Final important fact without punctuation',
      'Echo.Echo.Echo.',
      ' \nFirst.  Second! \nTail \t',
      '... Leading punctuation. Tail',
      'No punctuation here',
      'Really?! Next.',
      '你好。完整段落',
    ])('preserves sentence content and its source span: %j', async text => {
      const { Chunking } = await import('../../../src/knowledge/chunking');
      const chunks = new Chunking({ strategy: 'sentence' }).chunk(text);
      let cursor = 0;
      for (const [index, chunk] of chunks.entries()) {
        expect(chunk.index).toBe(index);
        expect(chunk.content.length).toBeGreaterThan(0);
        expect(chunk.startOffset).toBeGreaterThanOrEqual(cursor);
        expect(text.slice(cursor, chunk.startOffset).trim()).toBe('');
        expect(text.slice(chunk.startOffset, chunk.endOffset)).toBe(chunk.content);
        cursor = chunk.endOffset;
      }
      expect(text.slice(cursor).trim()).toBe('');
    });

    it.each(['', ' \n\t '])('does not emit empty sentence chunks for %j', async text => {
      const { Chunking } = await import('../../../src/knowledge/chunking');
      expect(new Chunking({ strategy: 'sentence' }).chunk(text)).toEqual([]);
    });

    it('should chunk by paragraphs', async () => {
      const { Chunking } = await import('../../../src/knowledge/chunking');
      const chunker = new Chunking({ strategy: 'paragraph' });
      const text = 'Paragraph one.\n\nParagraph two.\n\nParagraph three.';
      const chunks = chunker.chunkByParagraph(text);
      expect(chunks.length).toBe(3);
    });
  });

  describe('chunks that end where the text does', () => {
    const load = () => import('../../../src/knowledge/chunking');
    const text = 'Rent is due on the 1st. It costs 3.50 per day.\n\nPets are welcome. Ask first.\nBikes go in the shed. Thanks!';

    it('ends a recursive chunk at a paragraph, line, sentence or word', async () => {
      const { Chunking } = await load();
      const chunks = new Chunking({ strategy: 'recursive', chunkSize: 50, overlap: 0 }).chunk(text);
      expect(chunks.map((c) => c.content)).toEqual([
        'Rent is due on the 1st. It costs 3.50 per day.', 'Pets are welcome. Ask first.', 'Bikes go in the shed. Thanks!',
      ]);
      for (const c of chunks) expect(text.slice(c.startOffset, c.endOffset)).toBe(c.content);
    });

    it.each([0, 10, 49])('loses no word and starts at words with an overlap of %d', async (overlap) => {
      const { Chunking } = await load();
      const words = Array.from({ length: 300 }, (_, i) => `word${i}`);
      const chunks = new Chunking({ strategy: 'recursive', chunkSize: 50, overlap }).chunk(words.join(' '));
      expect(new Set(chunks.flatMap((c) => c.content.split(' ')))).toEqual(new Set(words));
      expect(chunks.every((c) => c.content.length <= 50)).toBe(true);
    });

    it('cuts text without spaces at the size, never inside a character', async () => {
      const { Chunking } = await load();
      const emoji = '😀'.repeat(100);
      const chunks = new Chunking({ strategy: 'recursive', chunkSize: 25, overlap: 0 }).chunk(emoji);
      expect(chunks.map((c) => c.content).join('')).toBe(emoji);
      expect(chunks.every((c) => c.content.length <= 25 && !/^[\udc00-\udfff]/.test(c.content))).toBe(true);
    });

    it('joins sentences and paragraphs up to a size that was asked for', async () => {
      const { Chunking } = await load();
      const sentences = new Chunking({ strategy: 'sentence', chunkSize: 50, overlap: 20 }).chunk(text).map((c) => c.content);
      expect(sentences[0]).toBe('Rent is due on the 1st. It costs 3.50 per day.');
      expect(sentences.every((s) => s.length <= 50 && /[.!]$/.test(s))).toBe(true);
      expect(new Chunking({ strategy: 'paragraph', chunkSize: 30, overlap: 0 }).chunk('One.\n\nTwo.\n\nA paragraph that is too long for it.').map((c) => c.content))
        .toEqual(['One.\n\nTwo.', 'A paragraph that is too long', 'for it.']);
      expect(new Chunking({ strategy: 'sentence' }).chunk('One. Two.')).toHaveLength(2);
    });

    it('starts a semantic chunk where an embedding model sees another subject', async () => {
      const { Chunking } = await load();
      const embedBatch = async (texts: string[]) => texts.map((t) => (/cat|kitten/i.test(t) ? [1, 0.1] : [0.1, 1]));
      const animals = 'Cats sleep for most of the day. A kitten plays in the morning. Older cats prefer a warm place.';
      const money = 'The bank raised its interest rate. Loans are now more expensive. Savers get a little more.';
      const chunker = new Chunking({ strategy: 'semantic', embeddingModel: { embed: async () => [], embedBatch } });
      expect((await chunker.chunkAsync(`${animals} ${money}`)).map((c) => c.content)).toEqual([animals, money]);
      expect(() => chunker.chunk(animals)).toThrow(/chunkAsync/);
      expect(await chunker.chunkAsync('')).toEqual([]);
    });
  });

  it('finds the paragraphs of a file with Windows line endings', () => {
    const text = 'One.\r\nStill one.\r\n\r\nTwo.\r\n\r\n\r\nThree.';
    const chunks = new Chunking({ strategy: 'paragraph' }).chunkByParagraph(text);
    expect(chunks.map(({ content }) => content)).toEqual(['One.\r\nStill one.', 'Two.', 'Three.']);
    expect(chunks.map(({ startOffset, endOffset }) => text.slice(startOffset, endOffset))).toEqual(chunks.map(({ content }) => content));
  });

  it.each([['\n'], ['\r\n']])('gives the place of a paragraph without the spaces around it: %j', (end) => {
    const text = ['  One. ', '', '', '\tTwo.', ' ', '', 'One.  '].join(end);
    const chunks = new Chunking({ strategy: 'paragraph' }).chunkByParagraph(text);
    expect(chunks.map(({ content }) => content)).toEqual(['One.', 'Two.', 'One.']);
    for (const { content, startOffset, endOffset } of chunks) expect(text.slice(startOffset, endOffset)).toBe(content);
  });

  it.each([[100, 10], [7, 3], [5, 4], [2, 1], [1, 0]])('never cuts an emoji in half: size %i, overlap %i', (chunkSize, overlap) => {
    const text = `a${'🎉b👩‍👧'.repeat(60)}`;
    const chunks = new Chunking({ strategy: 'size', chunkSize, overlap }).chunk(text);
    const covered = new Set<number>();
    for (const { content, startOffset, endOffset } of chunks) {
      expect(content).toBe(text.slice(startOffset, endOffset));
      expect(encodeURIComponent(content)).toBeTruthy(); // throws for half a character
      for (let i = startOffset; i < endOffset; i++) covered.add(i);
    }
    expect(covered.size).toBe(text.length);
  });
});
