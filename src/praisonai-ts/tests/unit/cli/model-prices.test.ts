import { MODEL_PRICING, billedName, costOf, hasPrice, pricingOf } from '../../../src/cli/features/model-prices';

const perMillion = (model: string) => [pricingOf(model).inputCostPer1k * 1000, pricingOf(model).outputCostPer1k * 1000]
  .map((price) => Number(price.toFixed(6)));

it.each<[string, number, number]>([
  ['gpt-5', 1.25, 10], ['openai/gpt-5', 1.25, 10], ['gpt-5-2025-08-07', 1.25, 10], ['gpt-5-codex', 1.25, 10], ['gpt-5-chat-latest', 1.25, 10],
  ['gpt-5-mini', 0.25, 2], ['gpt-5-nano', 0.05, 0.4], ['gpt-5-pro', 15, 120], ['gpt-4.1-nano', 0.1, 0.4],
  ['o3', 2, 8], ['o3-pro', 20, 80], ['o3-mini', 1.1, 4.4], ['o4-mini', 1.1, 4.4], ['o1-pro', 150, 600], ['o1', 15, 60],
  ['gemini-2.5-pro', 1.25, 10], ['gemini-2.5-flash', 0.3, 2.5], ['gemini-2.5-flash-lite', 0.1, 0.4], ['google/gemini-2.5-flash:free', 0.3, 2.5],
  // The longest name that is a whole part of it.
  ['gpt-4o-mini-2024-07-18', 0.15, 0.6], ['us.anthropic.claude-opus-4-5-v1:0', 5, 25], ['anthropic/claude-sonnet-4@20250514', 3, 15],
  // A row with a date holds for the name without it.
  ['claude-3-5-sonnet', 3, 15], ['claude-3-5-sonnet-latest', 3, 15], ['gemini-3.1-pro', 2, 12],
])('knows the price of %s', (model, input, output) => {
  expect(perMillion(model)).toEqual([input, output]);
  expect(hasPrice(model)).toBe(true);
});

it.each(['claude', 'gpt', '', 'gpt-5.7', 'gpt-5.7-luna', 'my-model', 'default', 'xo3', 'o30', 'constructor', 'my-gpt-5x'])('has no price for "%s", and says so', (model) => {
  expect(hasPrice(model)).toBe(false);
  expect(pricingOf(model)).toBe(MODEL_PRICING.default);
});

it('counts nothing for models on the own computer', () => {
  for (const model of ['ollama/llama3.2', 'lm-studio/qwen/qwen3', 'ollama/gpt-5']) {
    expect(hasPrice(model)).toBe(true);
    expect(costOf(1000, 1000, pricingOf(model))).toBe(0);
    expect(billedName(model)).toBe(model);
  }
  expect(billedName('openai/gpt-5')).toBe('gpt-5');
});
