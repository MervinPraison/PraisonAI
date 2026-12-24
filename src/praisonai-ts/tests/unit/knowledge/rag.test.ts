/**
 * Knowledge Base (RAG) Unit Tests
 */

import { describe, it, expect, beforeEach } from '@jest/globals';
import { KnowledgeBase, createKnowledgeBase } from '../../../src/knowledge/rag';

describe('KnowledgeBase', () => {
  let kb: KnowledgeBase;

  beforeEach(() => {
    kb = createKnowledgeBase();
  });

  describe('Document Operations', () => {
    it('should add document', async () => {
      const doc = await kb.add({ id: 'doc1', content: 'Hello world' });
      expect(doc.id).toBe('doc1');
      expect(doc.content).toBe('Hello world');
    });

    it('should get document by id', async () => {
      await kb.add({ id: 'doc1', content: 'Test content' });
      const doc = kb.get('doc1');
      expect(doc?.content).toBe('Test content');
    });

    it('should delete document', async () => {
      await kb.add({ id: 'doc1', content: 'Test' });
      expect(kb.delete('doc1')).toBe(true);
      expect(kb.get('doc1')).toBeUndefined();
    });

    it('should add batch of documents', async () => {
      const docs = await kb.addBatch([
        { id: 'doc1', content: 'First' },
        { id: 'doc2', content: 'Second' }
      ]);
      expect(docs.length).toBe(2);
      expect(kb.size).toBe(2);
    });

    it.each([{ vectors: [[1, 0]] }, { vectors: [[1, 0], [0, 1], [1, 1]] }])(
      'rejects a mismatched batch ($vectors) without publishing partial documents',
      async ({ vectors }) => {
        const indexed = createKnowledgeBase({
          embeddingProvider: {
            embed: async () => [1, 0],
            embedBatch: async () => vectors,
          },
        });
        const previous = await indexed.add({ id: 'existing', content: 'old content' });

        await expect(indexed.addBatch([
          { id: 'existing', content: 'replacement' },
          { id: 'new', content: 'new content' },
        ])).rejects.toThrow('Expected 2 embeddings');
        expect(indexed.list()).toEqual([previous]);
      },
    );

    it('keeps each embedding aligned with its document', async () => {
      const indexed = createKnowledgeBase({
        embeddingProvider: {
          embed: async () => [1, 0],
          embedBatch: async () => [[1, 0], [0, 1]],
        },
      });
      const batch = await indexed.addBatch([
        { id: 'first', content: 'first content' },
        { id: 'second', content: 'second content' },
      ]);
      expect(batch.map(document => document.embedding)).toEqual([[1, 0], [0, 1]]);
      expect((await indexed.search('query')).map(result => result.document.id)).toEqual(['first']);
    });

    it('should list all documents', async () => {
      await kb.add({ id: 'doc1', content: 'First' });
      await kb.add({ id: 'doc2', content: 'Second' });
      const docs = kb.list();
      expect(docs.length).toBe(2);
    });

    it('should clear all documents', async () => {
      await kb.add({ id: 'doc1', content: 'Test' });
      kb.clear();
      expect(kb.size).toBe(0);
    });
  });

  describe('Text Search', () => {
    beforeEach(async () => {
      await kb.add({ id: 'doc1', content: 'The quick brown fox jumps over the lazy dog' });
      await kb.add({ id: 'doc2', content: 'A fast red fox runs through the forest' });
      await kb.add({ id: 'doc3', content: 'The cat sleeps on the mat' });
    });

    it('should search by text', async () => {
      const results = await kb.search('fox');
      expect(results.length).toBeGreaterThan(0);
      expect(results[0].document.content).toContain('fox');
    });

    it('should limit search results', async () => {
      const results = await kb.search('the', 1);
      expect(results.length).toBe(1);
    });

    it('should return empty for no match', async () => {
      const results = await kb.search('elephant');
      expect(results.length).toBe(0);
    });

    it('should answer a question by its words when the whole phrase is not in the text', async () => {
      const results = await kb.search('Where does the red fox run?');
      expect(results.map(r => r.document.id)).toEqual(['doc2', 'doc1']);
    });

    it('should not match on filler words alone', async () => {
      expect(await kb.search('What is the time?')).toEqual([]);
    });

    it('should match words in scripts that do not use the Latin alphabet', async () => {
      await kb.add({ id: 'ta', content: 'கடை ஞாயிறு அன்று மூடப்படும்' });
      expect((await kb.search('ஞாயிறு கடை?')).map(r => r.document.id)).toEqual(['ta']);
    });
  });

  describe('Context Building', () => {
    it('should build context from results', async () => {
      await kb.add({ id: 'doc1', content: 'First document' });
      await kb.add({ id: 'doc2', content: 'Second document' });
      const results = await kb.search('document');
      const context = kb.buildContext(results);
      expect(context).toContain('[1]');
      expect(context).toContain('document');
    });

    it('should return empty string for no results', () => {
      const context = kb.buildContext([]);
      expect(context).toBe('');
    });
  });

  describe('Long documents', () => {
    const filler = 'The committee discussed the yearly budget with members of the board. ';
    const answer = 'Refunds: customers may return an item within 47 days.';
    const long = `${filler.repeat(3000)}\n\n${answer}\n\n${filler.repeat(3000)}`;

    beforeEach(async () => {
      for (let i = 0; i < 8; i++) await kb.add({ id: `d${i}`, content: i === 3 ? long : filler.repeat(6000) });
    });

    it('gives the passages that answer a question, not whole files', async () => {
      const context = kb.buildContext(await kb.search('What did the committee say about a refund for customers?'));
      expect(context).toContain(answer);
      expect(context.length).toBeLessThan(17_000);
    });

    it('still returns the documents themselves', async () => {
      const [first] = await kb.search('Which customers get a refund?');
      expect(first.document).toBe(kb.get('d3'));
      expect(first.excerpt).toContain(answer);
    });

    it('sends a document that holds the exact phrase whole, as before', async () => {
      expect(kb.buildContext(await kb.search('customers may return an item'))).toBe(`[1] ${long}`);
    });

    it('cuts text without spaces', async () => {
      kb.clear();
      await kb.add({ id: 'zh', content: '退款' + '政策说明'.repeat(2000) });
      await kb.add({ id: 'one', content: `refund${'x'.repeat(9000)}` });
      const context = kb.buildContext(await kb.search('refund money'));
      expect(context).toMatch(/^\[1\] refundx/);
      expect(context.length).toBeLessThan(4_000);
    });
  });

  describe('Metadata', () => {
    it('should store document metadata', async () => {
      await kb.add({ 
        id: 'doc1', 
        content: 'Test', 
        metadata: { author: 'John', category: 'test' } 
      });
      const doc = kb.get('doc1');
      expect(doc?.metadata?.author).toBe('John');
    });
  });
});
