import { afterEach, expect, it, jest } from '@jest/globals';
import { asystemOne, choiceQuestion, DecisionTriageRouter, systemOne, triageDecision, type DecisionRoutePlan } from '../../../src/decisions';

const plan = (over: Partial<DecisionRoutePlan> = {}): DecisionRoutePlan => ({
  apiBase: 'http://127.0.0.1:11434',
  questions: { team: choiceQuestion('Team?', { billing: 'pay', other: 'rest' }) },
  routes: { billing: { start: async (prompt: string) => `billing: ${prompt}` } },
  ...over,
});
const answer = (choice: string) => jest.spyOn(globalThis, 'fetch').mockImplementation(async () =>
  new Response(JSON.stringify({ model: 'nimble', answers: { team: { type: 'choice', choice, confidence: 0.9 } } })));
const sent = () => JSON.parse(String((globalThis.fetch as any).mock.calls[0][1].body));

afterEach(() => { jest.restoreAllMocks(); });

it('triageDecision asks the questions and starts no agent', async () => {
  answer('billing');
  const start = jest.fn();
  const decision = await triageDecision('refund', plan({ routes: { billing: { start } as any } }), { customer: 'c1' });
  expect(decision.answers.team.choice).toBe('billing');
  expect(sent().state).toEqual({ customer: 'c1', message: 'refund' });
  expect(start).not.toHaveBeenCalled();
});

it('DecisionTriageRouter keeps the plan: decide() only decides, start() also runs the route', async () => {
  answer('billing');
  const router = new DecisionTriageRouter(plan());
  expect((await router.decide('refund')).answers.team.choice).toBe('billing');
  expect(await router.start('refund')).toMatchObject({ route: 'billing', response: 'billing: refund' });
});

it('asystemOne is systemOne', () => expect(asystemOne).toBe(systemOne));
