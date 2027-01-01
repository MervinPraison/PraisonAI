import { describe, expect, it, jest } from '@jest/globals';
import {
  choiceQuestion,
  getChoice,
  isDecisionModel,
  systemOne,
} from '../../../src/decisions';

describe('systemOne', () => {
  it('detects decision model ids', () => {
    expect(isDecisionModel('nimble')).toBe(true);
    expect(isDecisionModel('ollama/nimble')).toBe(true);
    expect(isDecisionModel('llama3.2')).toBe(false);
  });

  it('calls /v1/systemone and parses choice', async () => {
    const fetchImpl = jest.fn(async () => ({
      ok: true,
      status: 200,
      text: async () =>
        JSON.stringify({
          model: 'nimble',
          answers: {
            team: { type: 'choice', choice: 'billing', confidence: 0.9 },
          },
        }),
    })) as unknown as typeof fetch;

    const result = await systemOne(
      { ticket: 'refund' },
      { team: choiceQuestion('Team?', { billing: 'pay' }) },
      { apiBase: 'http://127.0.0.1:11434', fetchImpl },
    );

    expect(fetchImpl).toHaveBeenCalledTimes(1);
    const [url, init] = (fetchImpl as jest.Mock).mock.calls[0] as [string, RequestInit];
    expect(url).toBe('http://127.0.0.1:11434/v1/systemone');
    expect(JSON.parse(String(init.body)).model).toBe('nimble');
    expect(getChoice(result, 'team')).toBe('billing');
  });

  it('exports asystemOne, triageDecision, and DecisionTriageRouter (JS-18)', async () => {
    const root = await import('../../../src/index') as Record<string, any>;
    const mod = await import('../../../src/decisions') as Record<string, any>;

    expect(root.asystemOne).toBe(mod.systemOne);
    expect(root.triageDecision).toBe(mod.triageDecision);
    expect(root.DecisionTriageRouter).toBe(mod.DecisionTriageRouter);

    const fetchImpl = jest.fn(async () => ({
      ok: true,
      status: 200,
      text: async () =>
        JSON.stringify({
          model: 'nimble',
          answers: {
            team: { type: 'choice', choice: 'billing', confidence: 0.92 },
          },
        }),
    })) as unknown as typeof fetch;

    const questions = { team: choiceQuestion('Team?', { billing: 'pay', technical: 'bugs' }) };

    // triageDecision with extraState (both 2-arg options and 3-arg plan + extraState)
    const decided = await mod.triageDecision('Refund please', {
      questions,
      apiBase: 'http://127.0.0.1:11434',
      extraState: { tier: 'pro' },
      fetchImpl,
    });
    expect(getChoice(decided, 'team')).toBe('billing');
    const [, firstInit] = (fetchImpl as jest.Mock).mock.calls[0] as [string, RequestInit];
    const firstBody = JSON.parse(String(firstInit.body));
    expect(firstBody.state).toEqual({ tier: 'pro', message: 'Refund please' });

    const decided3 = await mod.triageDecision('Refund please', {
      questions,
      apiBase: 'http://127.0.0.1:11434',
      fetchImpl,
    }, { customer: 'c1' });
    expect(getChoice(decided3, 'team')).toBe('billing');
    const [, secondInit] = (fetchImpl as jest.Mock).mock.calls[1] as [string, RequestInit];
    expect(JSON.parse(String(secondInit.body)).state).toEqual({ customer: 'c1', message: 'Refund please' });

    // DecisionTriageRouter: plan, decide(), start()
    const billingStart = jest.fn(async (p: string) => `billing:${p}`);
    const plan = {
      routeQuestion: 'team',
      questions,
      apiBase: 'http://127.0.0.1:11434',
      routes: {
        billing: { start: billingStart },
        technical: { start: async (p: string) => `tech:${p}` },
      },
      fetchImpl,
    };
    const router = new mod.DecisionTriageRouter(plan);
    expect(router.plan).toBe(plan);

    const d2 = await router.decide('Double charge', { channel: 'email' });
    expect(getChoice(d2, 'team')).toBe('billing');

    const routed = await router.start('Double charge', { channel: 'email' });
    expect(routed.route).toBe('billing');
    expect(routed.confidence).toBe(0.92);
    expect(routed.response).toBe('billing:Double charge');
    expect(billingStart).toHaveBeenCalledWith('Double charge');

    // Plan validation in DecisionTriageRouter constructor (Python parity)
    expect(() => new mod.DecisionTriageRouter({ questions: {}, routes: {} })).toThrow(/non-empty questions/);
    expect(() => new mod.DecisionTriageRouter({ routeQuestion: 'missing', questions, routes: {} })).toThrow(/missing from questions/);
    expect(() => new mod.DecisionTriageRouter({
      routeQuestion: 'refund',
      questions: { refund: { type: 'noul', instructions: 'Refund?' } },
      routes: {},
    })).toThrow(/must be a choice question/);
  });
});
