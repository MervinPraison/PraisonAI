/**
 * Agent handoff: error types, targets and filters (Python parity: handoff.py).
 * Context, limits, safety and overlapping runs: the other handoff-*.test.ts files.
 */

import {
  HandoffError,
  HandoffCycleError,
  HandoffDepthError,
  HandoffTimeoutError,
  ContextPolicy,
  HandoffInputData,
  handoff,
  type HandoffContext,
  handoffFilters,
} from '../../../src/agent/handoff';
import { Agent } from '../../../src/agent';
import { mockModel, toolCall, expectToolCalled } from '../../../src/testing';

describe('Handoff Error Types (Python Parity)', () => {
  describe('HandoffError', () => {
    it('should be a base error class', () => {
      const error = new HandoffError('Test error');
      expect(error).toBeInstanceOf(Error);
      expect(error).toBeInstanceOf(HandoffError);
      expect(error.message).toBe('Test error');
      expect(error.name).toBe('HandoffError');
    });
  });

  describe('HandoffCycleError', () => {
    it('should capture the handoff chain', () => {
      const chain = ['agent1', 'agent2', 'agent1'];
      const error = new HandoffCycleError(chain);
      expect(error).toBeInstanceOf(HandoffError);
      expect(error.chain).toEqual(chain);
      expect(error.message).toContain('Handoff cycle detected');
      expect(error.message).toContain('agent1 -> agent2 -> agent1');
    });
  });

  describe('HandoffDepthError', () => {
    it('should capture depth and max_depth', () => {
      const error = new HandoffDepthError(11, 10);
      expect(error).toBeInstanceOf(HandoffError);
      expect(error.depth).toBe(11);
      expect(error.maxDepth).toBe(10);
      expect(error.message).toContain('Max handoff depth exceeded');
      expect(error.message).toContain('11 > 10');
    });
  });

  describe('HandoffTimeoutError', () => {
    it('should capture timeout and agent name', () => {
      const error = new HandoffTimeoutError(30, 'specialist');
      expect(error).toBeInstanceOf(HandoffError);
      expect(error.timeout).toBe(30);
      expect(error.agentName).toBe('specialist');
      expect(error.message).toContain('timed out');
      expect(error.message).toContain('specialist');
      expect(error.message).toContain('30');
    });
  });
});

describe('ContextPolicy (Python Parity)', () => {
  it('should have FULL, SUMMARY, NONE, LAST_N values', () => {
    expect(ContextPolicy.FULL).toBe('full');
    expect(ContextPolicy.SUMMARY).toBe('summary');
    expect(ContextPolicy.NONE).toBe('none');
    expect(ContextPolicy.LAST_N).toBe('last_n');
  });
});

describe('HandoffInputData (Python Parity)', () => {
  it('should have all required fields', () => {
    const inputData: HandoffInputData = {
      messages: [{ role: 'user', content: 'Hello' }],
      context: { key: 'value' },
      sourceAgent: 'main',
      handoffDepth: 2,
      handoffChain: ['main', 'specialist'],
    };
    expect(inputData.messages).toHaveLength(1);
    expect(inputData.context).toEqual({ key: 'value' });
    expect(inputData.sourceAgent).toBe('main');
    expect(inputData.handoffDepth).toBe(2);
    expect(inputData.handoffChain).toEqual(['main', 'specialist']);
  });

  it('should have sensible defaults', () => {
    const inputData: HandoffInputData = {
      messages: [],
      context: {},
    };
    expect(inputData.sourceAgent).toBeUndefined();
    expect(inputData.handoffDepth).toBeUndefined();
    expect(inputData.handoffChain).toBeUndefined();
  });
});

describe('Agent Handoff', () => {
  const specialist = (name: string, answer: string) =>
    new Agent({ name, instructions: `You are ${name}.`, llm: mockModel(answer), verbose: false });

  it('names its target and describes itself to the model', () => {
    const tech = specialist('tech', '');
    const transfer = handoff({ agent: tech, description: 'Transfer to tech' });
    expect(transfer.targetAgent).toBe(tech);
    expect(transfer.getToolDefinition()).toMatchObject({ name: 'transfer_to_tech', description: 'Transfer to tech' });
  });

  it('offers every target as a tool, and the model picks one', async () => {
    const model = mockModel([toolCall('sales_inquiry', { reason: 'price' }), 'Sales says: 5 EUR.']);
    const main = new Agent({
      name: 'main', instructions: 'Route.', llm: model, verbose: false,
      handoffs: [
        handoff({ agent: specialist('tech', 'Reboot.'), name: 'tech_support' }),
        handoff({ agent: specialist('sales', '5 EUR.'), name: 'sales_inquiry' }),
      ],
    });
    expect(await main.chat('What does it cost?')).toBe('Sales says: 5 EUR.');
    expect(model.requests[0].toolNames).toEqual(['tech_support', 'sales_inquiry']);
    expect(expectToolCalled(model, 'sales_inquiry').result).toContain('5 EUR.');
    model.assertComplete();
  });
});

describe('Handoff Filters', () => {
  const said = (lastMessage: string, metadata?: Record<string, unknown>): HandoffContext => ({ messages: [], lastMessage, metadata });
  const technical = handoffFilters.topic(['technical', 'Error']);
  const vip = handoffFilters.metadata('userTier', 'vip');

  it('match a topic, metadata, or a combination', () => {
    expect([technical(said('An ERROR came up')), technical(said('Hello'))]).toEqual([true, false]);
    expect([vip(said('', { userTier: 'vip' })), vip(said('', { userTier: 'free' })), vip(said(''))]).toEqual([true, false, false]);
    const both = said('technical', { userTier: 'vip' });
    const one = said('technical');
    expect([both, one].map(handoffFilters.and(technical, vip))).toEqual([true, false]);
    expect([one, said('hi')].map(handoffFilters.or(technical, vip))).toEqual([true, false]);
    expect([handoffFilters.always()(), handoffFilters.never()()]).toEqual([true, false]);
  });

  it('decide whether a handoff applies', () => {
    const transfer = handoff({ agent: new Agent({ name: 'tech', instructions: 'x', llm: mockModel() }), condition: technical });
    expect(transfer.shouldTrigger(said('a technical question'))).toBe(true);
    expect(transfer.shouldTrigger(said('hello'))).toBe(false);
  });
});

it.each([undefined, null, 'billing', { agent: 'x' }, { start: async () => 'x' }])('an entry of `handoffs` that is %j is refused at once', (entry) => {
  const other = new Agent({ name: 'Other', instructions: 'x', llm: 'gpt-4o-mini' });
  expect(() => new Agent({ instructions: 'x', llm: 'gpt-4o-mini', handoffs: [other, entry as any] }))
    .toThrow('handoffs[1] is no Agent and no handoff(). Give the agent itself, or handoff({ agent }).');
  const like = { name: 'Like', chat: async () => 'x' };
  expect(new Agent({ instructions: 'x', llm: 'gpt-4o-mini', handoffs: [other, handoff({ agent: other, name: 'b' }), like as any] }).handoffs).toHaveLength(3);
});
