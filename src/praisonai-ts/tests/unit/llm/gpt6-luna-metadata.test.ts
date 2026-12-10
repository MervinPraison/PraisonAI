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

  it('registers gpt-6-luna pricing in USD per 1K tokens in cost-tracker.ts', () => {
    expect(MODEL_PRICING['gpt-6-luna']).toEqual({
      inputCostPer1k: 0.0001,
      outputCostPer1k: 0.0005,
    });
    const tracker = new CostTracker();
    // $0.10 per 1M input + $0.50 per 1M output = $0.60
    expect(tracker.calculateCost('gpt-6-luna', 1_000_000, 1_000_000)).toBeCloseTo(0.6, 8);
    expect(tracker.calculateCost('openai/gpt-6-luna', 1_000_000, 1_000_000)).toBeCloseTo(0.6, 8);
  });

  it('includes gpt-6-luna in OpenAI provider models while preserving gpt-4o at index 0', async () => {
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
    expect(payload.data.models[0]).toBe('gpt-4o');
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
});
