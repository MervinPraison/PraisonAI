import { describe, it, expect, jest } from '@jest/globals';
import {
  MODEL_LIMITS,
  OUTPUT_RESERVES,
  getModelLimit,
  getOutputReserve,
} from '../../../src/context/policy';
import { CostTracker, MODEL_PRICING } from '../../../src/cli/features/cost-tracker';
import { execute as executeProviders } from '../../../src/cli/commands/providers';
import { MODEL_ALIASES, parseModel } from '../../../src/ai/models';

describe('gpt-6-luna metadata', () => {
  it('registers gpt-6 family limits and output reserves in context/policy.ts', () => {
    for (const model of ['gpt-6-luna', 'gpt-6.1-terra', 'gpt-6.2-sol', 'gpt-6.2-astra', 'gpt-6']) {
      expect(MODEL_LIMITS[model]).toBe(922000);
      expect(getModelLimit(model)).toBe(922000);
      expect(getOutputReserve(model)).toBe(32768);
    }
    expect(OUTPUT_RESERVES['gpt-6']).toBe(32768);
    expect(getModelLimit('openai/gpt-6-luna')).toBe(922000);
    expect(getOutputReserve('openai/gpt-6-luna')).toBe(32768);
    // Existing entries stay untouched
    expect(getModelLimit('gpt-4o-mini')).toBe(128000);
    expect(getOutputReserve('gpt-4o-mini')).toBe(16384);
  });

  it('registers active Anthropic and Gemini limits and output reserves in context/policy.ts', () => {
    expect(MODEL_LIMITS['claude-sonnet-5-5']).toBe(1000000);
    expect(MODEL_LIMITS['claude-opus-5-5']).toBe(1000000);
    expect(MODEL_LIMITS['claude-haiku-4-5']).toBe(200000);
    expect(MODEL_LIMITS['gemini-3.8-flash']).toBe(1048576);
    expect(MODEL_LIMITS['gemini-3.5-flash-lite']).toBe(1048576);

    expect(getModelLimit('claude-sonnet-5-5')).toBe(1000000);
    expect(getModelLimit('anthropic/claude-opus-5-5')).toBe(1000000);
    expect(getModelLimit('claude-haiku-4-5')).toBe(200000);
    expect(getModelLimit('gemini-3.8-flash')).toBe(1048576);
    expect(getModelLimit('google/gemini-3.5-flash-lite')).toBe(1048576);

    expect(OUTPUT_RESERVES['claude-sonnet-5']).toBe(32768);
    expect(OUTPUT_RESERVES['claude-opus-5']).toBe(32768);
    expect(OUTPUT_RESERVES['claude-haiku-4-5']).toBe(16384);
    expect(getOutputReserve('claude-sonnet-5-5')).toBe(32768);
    expect(getOutputReserve('claude-opus-5-5')).toBe(32768);
    expect(getOutputReserve('claude-haiku-4-5')).toBe(16384);
    expect(getOutputReserve('claude-3-5-sonnet')).toBe(8192);
  });

  it('registers gpt-6-luna, Anthropic, and Gemini pricing in USD per 1K tokens in cost-tracker.ts', () => {
    expect(MODEL_PRICING['gpt-6-luna']).toEqual({
      inputCostPer1k: 0.0001,
      outputCostPer1k: 0.0005,
    });
    expect(MODEL_PRICING['claude-sonnet-5-5']).toEqual({
      inputCostPer1k: 0.002,
      outputCostPer1k: 0.01,
    });
    expect(MODEL_PRICING['claude-opus-5-5']).toEqual({
      inputCostPer1k: 0.004,
      outputCostPer1k: 0.02,
    });
    expect(MODEL_PRICING['claude-haiku-4-5']).toEqual({
      inputCostPer1k: 0.001,
      outputCostPer1k: 0.005,
    });
    expect(MODEL_PRICING['gemini-3.8-flash']).toEqual({
      inputCostPer1k: 0.0015,
      outputCostPer1k: 0.0075,
    });
    expect(MODEL_PRICING['gemini-3.5-flash-lite']).toEqual({
      inputCostPer1k: 0.0003,
      outputCostPer1k: 0.0025,
    });
    const tracker = new CostTracker();
    // $0.10 per 1M input + $0.50 per 1M output = $0.60
    expect(tracker.calculateCost('gpt-6-luna', 1_000_000, 1_000_000)).toBeCloseTo(0.6, 8);
    expect(tracker.calculateCost('openai/gpt-6-luna', 1_000_000, 1_000_000)).toBeCloseTo(0.6, 8);
    expect(tracker.calculateCost('claude-sonnet-5-5', 1_000_000, 1_000_000)).toBeCloseTo(12, 8);
    expect(tracker.calculateCost('claude-opus-5-5', 1_000_000, 1_000_000)).toBeCloseTo(24, 8);
    expect(tracker.calculateCost('claude-haiku-4-5', 1_000_000, 1_000_000)).toBeCloseTo(6, 8);
    expect(tracker.calculateCost('gemini-3.8-flash', 1_000_000, 1_000_000)).toBeCloseTo(9, 8);
    expect(tracker.calculateCost('gemini-3.5-flash-lite', 1_000_000, 1_000_000)).toBeCloseTo(2.8, 8);
  });

  it('includes gpt-6-luna in OpenAI provider models as the first one', async () => {
    const logs: string[] = [];
    const spy = jest.spyOn(console, 'log').mockImplementation((...args: any[]) => {
      logs.push(args.map(String).join(' '));
    });
    try {
      await executeProviders(['info', 'openai'], { json: true });
    } finally {
      spy.mockRestore();
    }
    const payload = JSON.parse(logs.join('\n'));
    expect(payload.success).toBe(true);
    expect(payload.data.models[0]).toBe('gpt-6-luna');
    expect(payload.data.models).toContain('gpt-6-luna');
  });

  it('maps gpt-6-luna alias to openai/gpt-6-luna in ai/models.ts', () => {
    expect(MODEL_ALIASES['gpt-6-luna']).toBe('openai/gpt-6-luna');
    expect(parseModel('gpt-6-luna')).toEqual({
      provider: 'openai',
      modelId: 'gpt-6-luna',
      original: 'gpt-6-luna',
    });
  });

  it.each(['deepseek-r1', 'deepseek-v3'])('maps the alias %s to a model that DeepSeek still serves', (alias) => {
    expect(parseModel(alias)).toEqual({ provider: 'deepseek', modelId: 'deepseek-flash', original: alias });
  });
});
