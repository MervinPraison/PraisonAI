/**
 * Evaluation Framework Unit Tests
 */

import { describe, it, expect, jest } from '@jest/globals';
import { accuracyEval, performanceEval, reliabilityEval, EvalSuite, EvalResults, relevanceCriterion, containsKeywordsCriterion } from '../../../src/eval';

describe('Evaluation Framework', () => {
  describe('accuracyEval', () => {
    it('should pass for matching output', async () => {
      const result = await accuracyEval({
        input: 'What is 2+2?',
        expectedOutput: 'The answer is 4',
        actualOutput: 'The answer is 4'
      });
      expect(result.passed).toBe(true);
      expect(result.score).toBe(1);
    });

    it('should pass for similar output', async () => {
      const result = await accuracyEval({
        input: 'What is 2+2?',
        expectedOutput: 'The answer is four',
        actualOutput: 'The answer is 4',
        threshold: 0.5
      });
      expect(result.passed).toBe(true);
    });

    it('ignores padding around words, and two empty outputs match', async () => {
      const padded = await accuracyEval({ input: '', expectedOutput: ' hello', actualOutput: 'hello' });
      expect(padded.score).toBe(1);
      expect(padded.passed).toBe(true);
      expect((await accuracyEval({ input: '', expectedOutput: '', actualOutput: ' ' })).score).toBe(1);
      expect((await accuracyEval({ input: '', expectedOutput: '', actualOutput: 'hello' })).score).toBe(0);
    });

    it('should fail for different output', async () => {
      const result = await accuracyEval({
        input: 'What is 2+2?',
        expectedOutput: 'The answer is 4',
        actualOutput: 'Hello world',
        threshold: 0.8
      });
      expect(result.passed).toBe(false);
    });
  });

  describe('performanceEval', () => {
    it('rejects invalid run counts before calling the benchmark', async () => {
      let calls = 0;
      const func = async () => { calls += 1; };

      await expect(performanceEval({ func, iterations: 0 })).rejects.toThrow('iterations');
      await expect(performanceEval({ func, iterations: 1.5 })).rejects.toThrow('iterations');
      await expect(performanceEval({ func, warmupRuns: -1 })).rejects.toThrow('warmupRuns');
      expect(calls).toBe(0);
    });

    it('reports a zero p95 when only one out of forty samples is nonzero', async () => {
      const clock = jest.spyOn(Date, 'now');
      let now = 5;
      let calls = 0;
      clock.mockImplementation(() => now);
      try {
        const result = await performanceEval({
          func: async () => { if (++calls === 40) now += 10; },
          warmupRuns: 0,
          iterations: 40,
        });

        expect(result.maxTime).toBe(10);
        expect(result.p95Time).toBe(0);
      } finally {
        clock.mockRestore();
      }
    });

    it('should measure execution time', async () => {
      const result = await performanceEval({
        func: async () => {
          await new Promise(resolve => setTimeout(resolve, 10));
          return 'done';
        },
        iterations: 3,
        warmupRuns: 1
      });

      expect(result.passed).toBe(true);
      expect(result.times.length).toBe(3);
      expect(result.avgTime).toBeGreaterThan(0);
      expect(result.minTime).toBeLessThanOrEqual(result.avgTime);
      expect(result.maxTime).toBeGreaterThanOrEqual(result.avgTime);
    });
  });

  describe('reliabilityEval', () => {
    it('scores tool-name coverage once per distinct name', async () => {
      const result = await reliabilityEval({
        expectedToolCalls: ['search', 'search', 'calculate'],
        actualToolCalls: ['search', 'search', 'extra', 'extra'],
      });

      expect(result.score).toBe(0.5);
      expect(result.passed).toBe(false);
      expect(result.details?.matched).toEqual(['search']);
      expect(result.details?.missing).toEqual(['calculate']);
      expect(result.details?.extra).toEqual(['extra']);
    });

    it('should pass when all tools called', async () => {
      const result = await reliabilityEval({
        expectedToolCalls: ['calculator', 'search'],
        actualToolCalls: ['calculator', 'search', 'extra']
      });
      expect(result.passed).toBe(true);
      expect(result.score).toBe(1);
    });

    it('should fail when tools missing', async () => {
      const result = await reliabilityEval({
        expectedToolCalls: ['calculator', 'search'],
        actualToolCalls: ['calculator']
      });
      expect(result.passed).toBe(false);
      expect(result.score).toBe(0.5);
    });

    it('should track missing and extra tools', async () => {
      const result = await reliabilityEval({
        expectedToolCalls: ['a', 'b'],
        actualToolCalls: ['b', 'c']
      });
      expect(result.details?.missing).toContain('a');
      expect(result.details?.extra).toContain('c');
    });
  });

  describe('EvalSuite', () => {
    it('should run multiple evaluations', async () => {
      const suite = new EvalSuite();

      await suite.runAccuracy('test1', {
        input: 'test',
        expectedOutput: 'hello world',
        actualOutput: 'hello world'
      });

      await suite.runReliability('test2', {
        expectedToolCalls: ['a'],
        actualToolCalls: ['a']
      });

      const summary = suite.getSummary();
      expect(summary.total).toBe(2);
      expect(summary.passed).toBe(2);
    });

    it('should calculate average score', async () => {
      const suite = new EvalSuite();

      await suite.runAccuracy('test1', {
        input: 'test',
        expectedOutput: 'same',
        actualOutput: 'same'
      });

      const summary = suite.getSummary();
      expect(summary.avgScore).toBe(1);
    });
  });

  describe('coverage criteria', () => {
    it('scores relevance by distinct input words covered, not repeats', async () => {
      const relevance = relevanceCriterion();
      expect(await relevance.evaluator('a b c d', 'a a a a')).toBe(0.25);
      expect(await relevance.evaluator('a b c d', 'd c b a')).toBe(1);
      expect(await relevance.evaluator(' a  b ', 'a b')).toBe(1);
      expect(await relevance.evaluator('', 'anything')).toBe(1);
    });

    it('scores keywords by distinct keywords found, never NaN', async () => {
      const keywords = containsKeywordsCriterion(['cat', 'Cat', 'dog']);
      expect(await keywords.evaluator('', 'the cat sat')).toBe(0.5);
      expect(await containsKeywordsCriterion([]).evaluator('', 'anything')).toBe(1);
      expect(await containsKeywordsCriterion(['', 'dog']).evaluator('', 'cat')).toBe(0);
      // Whitespace-only is no keyword at all, not one always "found".
      expect(await containsKeywordsCriterion([' ']).evaluator('', 'anything')).toBe(1);
      expect(await containsKeywordsCriterion([' ', 'dog']).evaluator('', 'cat')).toBe(0);
      // Padding must not make a present keyword miss, nor split a duplicate.
      expect(await containsKeywordsCriterion([' cat ']).evaluator('', 'cat')).toBe(1);
      expect(await containsKeywordsCriterion([' cat ', 'CAT', 'dog']).evaluator('', 'cat')).toBe(0.5);
    });
  });

  describe('EvalResults.getTrend', () => {
    const makeResults = () => {
      const results = new EvalResults();
      results.import({
        results: [
          { id: '1', name: 'a', passed: true, score: 1, duration: 1, timestamp: 0 },
          { id: '2', name: 'b', passed: true, score: 1, duration: 1, timestamp: 500 },
          { id: '3', name: 'c', passed: false, score: 0, duration: 1, timestamp: 1500 },
        ],
      });
      return results;
    };

    it('returns an empty trend for a non-positive or NaN window', () => {
      const results = makeResults();
      expect(results.getTrend(0)).toEqual([]);
      expect(results.getTrend(-1)).toEqual([]);
      expect(results.getTrend(NaN)).toEqual([]);
    });

    it('buckets results by a normal window', () => {
      expect(makeResults().getTrend(1000)).toEqual([
        { timestamp: 0, passRate: 1, avgScore: 1, testCount: 2 },
        { timestamp: 1000, passRate: 0, avgScore: 0, testCount: 1 },
      ]);
    });
  });
});
