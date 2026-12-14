import { ContextBudgeter } from '../../../src/context/budgeter';

describe('ContextBudgeter', () => {
  it('keeps overlapping allocations within the shared usage budget', () => {
    const budget = new ContextBudgeter({ totalBudget: 100, responseReserve: 20, tokenRatio: 1 });
    const first = budget.allocate('first', 70)!;
    const second = budget.allocate('second', 70)!;

    expect(budget.use(first.id, 65)).toBe(true);
    expect(budget.fits(second.id, 'a'.repeat(16))).toBe(false);
    expect(budget.use(second.id, 16)).toBe(false);
    expect(budget.use(second.id, 15)).toBe(true);
    expect(budget.getAvailable()).toBe(0);

    expect(budget.release(first.id)).toBe(true);
    expect(budget.use(second.id, 16)).toBe(true);
  });

  it('leaves totals unchanged when usage is negative or non-finite', () => {
    const budget = new ContextBudgeter({ totalBudget: 10, responseReserve: 0 });
    const allocation = budget.allocate('first', 10)!;

    expect(budget.use(allocation.id, NaN)).toBe(false);
    expect(budget.use(allocation.id, -1)).toBe(false);
    expect(budget.getAvailable()).toBe(10);
  });

  it.each([NaN, Infinity, -Infinity, 0, -1])('rejects allocation size %s without changing the budget', (size) => {
    const budget = new ContextBudgeter({ totalBudget: 100, responseReserve: 0, strategy: 'priority' });
    const existing = budget.allocate('existing', 75, 1)!;
    expect(budget.use(existing.id, 75)).toBe(true);
    const allocations = budget.getAllocations().map(allocation => ({ ...allocation }));
    const stats = budget.getStats();

    expect(budget.allocate('invalid', size, 10)).toBeNull();
    expect(budget.getAllocations()).toEqual(allocations);
    expect(budget.getStats()).toEqual(stats);
  });

  it('evicts enough used tokens when making room for a higher priority allocation', () => {
    const budget = new ContextBudgeter({ totalBudget: 100, responseReserve: 0, strategy: 'priority' });
    const unused = budget.allocate('unused', 90, 1)!;
    const first = budget.allocate('first', 70, 2)!;
    const second = budget.allocate('second', 65, 3)!;
    expect(budget.use(first.id, 5)).toBe(true);
    expect(budget.use(second.id, 65)).toBe(true);

    expect(budget.allocate('urgent', 50, 10)?.allocated).toBe(50);
    expect(budget.getAllocations().map(({ id }) => id)).toContain(unused.id);
  });
});
