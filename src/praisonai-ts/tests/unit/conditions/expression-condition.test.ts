import { evaluateCondition, ExpressionCondition } from '../../../src/conditions';

describe('ExpressionCondition', () => {
  it('compares a context variable with a numeric literal', () => {
    expect(evaluateCondition('score > 5', { score: 10 })).toBe(true);
    expect(evaluateCondition('score > 5', { score: 3 })).toBe(false);
    expect(evaluateCondition('score <= 5', { score: 5 })).toBe(true);
  });

  it('compares a string variable', () => {
    expect(new ExpressionCondition('status == "ok"').evaluate({ status: 'ok' })).toBe(true);
    expect(new ExpressionCondition('status != "ok"').evaluate({ status: 'ok' })).toBe(false);
  });

  it('compares a boolean variable', () => {
    expect(new ExpressionCondition('done == true').evaluate({ done: true })).toBe(true);
  });

  it('reads numeric literals as a workflow condition does', () => {
    expect(evaluateCondition('score == 1e3', { score: 1000 })).toBe(true);
    expect(evaluateCondition('ratio == .5', { ratio: 0.5 })).toBe(true);
    expect(evaluateCondition('ratio == 5.', { ratio: 5 })).toBe(true);
    expect(evaluateCondition('score == +5', { score: 5 })).toBe(true);
    expect(evaluateCondition('score >= 1e3', { score: 1000 })).toBe(true);
  });

  it('reads strict equality operators', () => {
    expect(evaluateCondition('score === 5', { score: 5 })).toBe(true);
    expect(evaluateCondition('score === 5', { score: '5' })).toBe(false);
    expect(evaluateCondition('score !== 5', { score: 5 })).toBe(false);
    expect(evaluateCondition('score !== 5', { score: 6 })).toBe(true);
  });

  it('does not read mismatched quotes as a string literal', () => {
    expect(evaluateCondition('status == "ok\'', { status: 'ok' })).toBe(false);
  });

  it('looks up a bare variable', () => {
    expect(new ExpressionCondition('flag').evaluate({ flag: 1 })).toBe(true);
    expect(new ExpressionCondition('flag').evaluate({ flag: 0 })).toBe(false);
  });

  it.each(['&&', '||'])('rejects an unsupported compound %s expression', (operator) => {
    expect(evaluateCondition(`status != "blocked" ${operator} approved == true`, {
      status: 'blocked', approved: false,
    })).toBe(false);
  });

  it('preserves operator characters inside a quoted value', () => {
    expect(evaluateCondition('status == "waiting && queued || paused"', {
      status: 'waiting && queued || paused',
    })).toBe(true);
  });

  it('fails closed on an incomplete quoted literal', () => {
    expect(evaluateCondition('status != "blocked', { status: 'blocked' })).toBe(false);
  });

  it.each<[string, boolean]>([
    ['a contains yes', true], ['a contains no', false], ['a not contains yes', false], ['a does not contain no', true],
    ['yes in a', true], ['no in a', false], ['yes not in a', false], ['no not in a', true], ['{{a}} contains yes', true], ['user.age >= 18', true],
  ])('reads "%s" as a workflow does', (condition, expected) => {
    expect(evaluateCondition(condition, { a: 'oh yes', user: { age: 20 } })).toBe(expected);
  });

  it('warns about a text that it cannot read, and not about a variable that is not there', () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    try {
      expect(evaluateCondition('missing', {})).toBe(false);
      expect(evaluateCondition('yes', {})).toBe(false);
      expect(warn).not.toHaveBeenCalled();
      expect(evaluateCondition('(a is fine)', { a: 1 })).toBe(false);
      expect(warn.mock.calls.flat().join()).toContain("Condition '(a is fine)' cannot be read");
    } finally {
      warn.mockRestore();
    }
  });
});
