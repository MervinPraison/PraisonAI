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
});
