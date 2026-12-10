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

  it('looks up a bare variable', () => {
    expect(new ExpressionCondition('flag').evaluate({ flag: 1 })).toBe(true);
    expect(new ExpressionCondition('flag').evaluate({ flag: 0 })).toBe(false);
  });
});
