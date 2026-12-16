/**
 * Agent max_budget / ExecutionConfig parity (Python chat_mixin pre-call guard).
 */
process.env.PRAISONAI_PARITY_SILENT = '1';

import { Agent } from '../../../src/agent/simple';
import { BudgetExceededError } from '../../../src/tools/registry/types';
import {
  assertBudgetAllowsCall,
  estimateMinCallCost,
  resolveExecutionBudget,
} from '../../../src/agent/budget';

const mockLlm = {
  calls: [] as Array<{ method: string }>,
  chatQueue: [] as any[],
};

jest.mock('../../../src/llm/openai', () => ({
  OpenAIService: jest.fn().mockImplementation((model: string) => {
    const next = () => {
      const item = mockLlm.chatQueue.length > 0
        ? mockLlm.chatQueue.shift()
        : { content: 'chat-response', role: 'assistant' };
      if (item instanceof Error) throw item;
      return item;
    };
    return {
      model,
      generateText: jest.fn(async () => {
        mockLlm.calls.push({ method: 'generateText' });
        const item = next();
        return typeof item === 'string' ? item : item.content;
      }),
      generateChat: jest.fn(async () => {
        mockLlm.calls.push({ method: 'generateChat' });
        return next();
      }),
      streamChat: jest.fn(async (_m: any, _t: number, onToken: (t: string) => void) => {
        mockLlm.calls.push({ method: 'streamChat' });
        onToken('streamed');
        return 'streamed';
      }),
      streamChatWithTools: jest.fn(async () => {
        mockLlm.calls.push({ method: 'streamChatWithTools' });
        return next();
      }),
    };
  }),
}));

const quiet = { llm: 'gpt-4o-mini', verbose: false, stream: false } as const;

beforeEach(() => {
  mockLlm.calls = [];
  mockLlm.chatQueue = [];
});

describe('resolveExecutionBudget', () => {
  it('disables when omitted', () => {
    expect(resolveExecutionBudget(undefined).maxBudget).toBeNull();
  });

  it('accepts snake_case and camelCase', () => {
    expect(resolveExecutionBudget({ max_budget: 0.5 }).maxBudget).toBe(0.5);
    expect(resolveExecutionBudget({ maxBudget: 1 }).maxBudget).toBe(1);
    expect(resolveExecutionBudget({ maxBudget: 1, on_budget_exceeded: 'warn' }).onBudgetExceeded).toBe('warn');
  });
});

describe('estimateMinCallCost', () => {
  it('projects a non-zero floor for a short prompt on gpt-4o-mini', () => {
    const cost = estimateMinCallCost('gpt-4o-mini', [{ role: 'user', content: 'Hello' }]);
    expect(cost).toBeGreaterThan(1e-6);
  });
});

describe('assertBudgetAllowsCall', () => {
  it('throws BudgetExceededError when projected spend would breach stop ceiling', () => {
    expect(() =>
      assertBudgetAllowsCall({
        agentName: 'budget-test',
        model: 'gpt-4o-mini',
        messages: [{ role: 'user', content: 'Hello' }],
        totalCost: 0,
        settings: { maxBudget: 1e-6, onBudgetExceeded: 'stop' },
      }),
    ).toThrow(BudgetExceededError);
  });

  it('is a no-op when maxBudget is null', () => {
    expect(() =>
      assertBudgetAllowsCall({
        agentName: 'x',
        model: 'gpt-4o-mini',
        messages: [{ role: 'user', content: 'Hello' }],
        totalCost: 0,
        settings: { maxBudget: null, onBudgetExceeded: 'stop' },
      }),
    ).not.toThrow();
  });
});

describe('Agent execution.maxBudget', () => {
  it('blocks chat before any LLM call when maxBudget is tiny', async () => {
    const agent = new Agent({
      name: 'budget-test',
      instructions: 'Say hi',
      ...quiet,
      execution: { maxBudget: 1e-6, onBudgetExceeded: 'stop' },
    });

    await expect(agent.chat('Hello')).rejects.toBeInstanceOf(BudgetExceededError);
    expect(mockLlm.calls).toHaveLength(0);
  });

  it('allows chat when budget is disabled', async () => {
    const agent = new Agent({
      name: 'no-budget',
      instructions: 'Say hi',
      ...quiet,
    });
    mockLlm.chatQueue.push({ content: 'ok', role: 'assistant' });
    const out = await agent.chat('Hello');
    expect(out).toBe('ok');
    expect(mockLlm.calls.length).toBeGreaterThan(0);
  });

  it('exposes maxBudget on the agent', () => {
    const agent = new Agent({
      ...quiet,
      execution: { max_budget: 0.25, on_budget_exceeded: 'stop' },
    });
    expect(agent.maxBudget).toBe(0.25);
    expect(agent.totalCost).toBe(0);
  });
});
