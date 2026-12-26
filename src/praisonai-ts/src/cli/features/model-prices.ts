/** What the models cost. Apart from `CostTracker`, because every agent counts its cost. */

export interface ModelPricing {
  inputCostPer1k: number;
  outputCostPer1k: number;
}

/**
 * Model pricing data (USD per 1K tokens)
 */
export const MODEL_PRICING: Record<string, ModelPricing> = {
  // OpenAI
  'gpt-6-luna': { inputCostPer1k: 0.0001, outputCostPer1k: 0.0005 },
  'gpt-6.1-terra': { inputCostPer1k: 0.001, outputCostPer1k: 0.005 },
  'gpt-6-sol': { inputCostPer1k: 0.002, outputCostPer1k: 0.01 },
  'gpt-6.1-sol': { inputCostPer1k: 0.002, outputCostPer1k: 0.01 },
  'gpt-6.2-sol': { inputCostPer1k: 0.002, outputCostPer1k: 0.01 },
  'gpt-6-astra': { inputCostPer1k: 0.01, outputCostPer1k: 0.05 },
  'gpt-6.2-astra': { inputCostPer1k: 0.008, outputCostPer1k: 0.04 },
  'gpt-6.3-astra': { inputCostPer1k: 0.008, outputCostPer1k: 0.04 },
  'gpt-5.6-luna': { inputCostPer1k: 0.0002, outputCostPer1k: 0.0012 },
  'gpt-5.6-terra': { inputCostPer1k: 0.002, outputCostPer1k: 0.012 },
  'gpt-5.6-sol': { inputCostPer1k: 0.005, outputCostPer1k: 0.03 },
  'gpt-5.5': { inputCostPer1k: 0.005, outputCostPer1k: 0.03 },
  'gpt-5.5-pro': { inputCostPer1k: 0.03, outputCostPer1k: 0.18 },
  'gpt-5.4': { inputCostPer1k: 0.0025, outputCostPer1k: 0.015 },
  'gpt-5.4-mini': { inputCostPer1k: 0.00075, outputCostPer1k: 0.0045 },
  'gpt-5.4-nano': { inputCostPer1k: 0.0002, outputCostPer1k: 0.00125 },
  'gpt-5.4-pro': { inputCostPer1k: 0.03, outputCostPer1k: 0.18 },
  'gpt-5.2': { inputCostPer1k: 0.00175, outputCostPer1k: 0.014 },
  'gpt-5.2-pro': { inputCostPer1k: 0.021, outputCostPer1k: 0.168 },
  'gpt-5.1': { inputCostPer1k: 0.00125, outputCostPer1k: 0.01 },
  'gpt-4.1': { inputCostPer1k: 0.002, outputCostPer1k: 0.008 },
  'gpt-4.1-mini': { inputCostPer1k: 0.0004, outputCostPer1k: 0.0016 },
  'gpt-4o': { inputCostPer1k: 0.0025, outputCostPer1k: 0.01 },
  'gpt-4o-mini': { inputCostPer1k: 0.00015, outputCostPer1k: 0.0006 },
  'gpt-4-turbo': { inputCostPer1k: 0.01, outputCostPer1k: 0.03 },
  'gpt-4': { inputCostPer1k: 0.03, outputCostPer1k: 0.06 },
  'gpt-3.5-turbo': { inputCostPer1k: 0.0005, outputCostPer1k: 0.0015 },
  'o1': { inputCostPer1k: 0.015, outputCostPer1k: 0.06 },
  'o1-mini': { inputCostPer1k: 0.003, outputCostPer1k: 0.012 },
  'o1-preview': { inputCostPer1k: 0.015, outputCostPer1k: 0.06 },
  
  // Anthropic
  'claude-sonnet-5-5': { inputCostPer1k: 0.002, outputCostPer1k: 0.01 },
  'claude-opus-5-5': { inputCostPer1k: 0.004, outputCostPer1k: 0.02 },
  'claude-fable-5': { inputCostPer1k: 0.01, outputCostPer1k: 0.05 },
  'claude-fable-5-2': { inputCostPer1k: 0.008, outputCostPer1k: 0.04 },
  'claude-opus-5-6': { inputCostPer1k: 0.004, outputCostPer1k: 0.02 },
  'claude-opus-5': { inputCostPer1k: 0.005, outputCostPer1k: 0.025 },
  'claude-sonnet-5': { inputCostPer1k: 0.002, outputCostPer1k: 0.01 },
  'claude-haiku-5-5': { inputCostPer1k: 0.0001, outputCostPer1k: 0.0005 },
  'claude-opus-4': { inputCostPer1k: 0.005, outputCostPer1k: 0.025 },
  'claude-sonnet-4': { inputCostPer1k: 0.003, outputCostPer1k: 0.015 },
  'claude-haiku-4-5': { inputCostPer1k: 0.001, outputCostPer1k: 0.005 },
  'claude-3-5-sonnet-20241022': { inputCostPer1k: 0.003, outputCostPer1k: 0.015 },
  'claude-3-5-haiku-20241022': { inputCostPer1k: 0.001, outputCostPer1k: 0.005 },
  'claude-3-opus-20240229': { inputCostPer1k: 0.015, outputCostPer1k: 0.075 },
  'claude-3-sonnet-20240229': { inputCostPer1k: 0.003, outputCostPer1k: 0.015 },
  'claude-3-haiku-20240307': { inputCostPer1k: 0.00025, outputCostPer1k: 0.00125 },
  
  // Google
  // The price from January 1, 2027. Until then it is half.
  'gemini-3.8-flash': { inputCostPer1k: 0.0015, outputCostPer1k: 0.0075 },
  'gemini-4-carbon': { inputCostPer1k: 0.004, outputCostPer1k: 0.02 },
  'gemini-4-neon': { inputCostPer1k: 0.003, outputCostPer1k: 0.015 },
  'gemini-4-hydrogen': { inputCostPer1k: 0.0015, outputCostPer1k: 0.0075 },
  'gemini-3.1-pro-preview': { inputCostPer1k: 0.002, outputCostPer1k: 0.012 },
  'gemini-3.5-flash-lite': { inputCostPer1k: 0.0003, outputCostPer1k: 0.0025 },
  'gemini-2.0-flash': { inputCostPer1k: 0.0001, outputCostPer1k: 0.0004 },
  'gemini-1.5-pro': { inputCostPer1k: 0.00125, outputCostPer1k: 0.005 },
  'gemini-1.5-flash': { inputCostPer1k: 0.000075, outputCostPer1k: 0.0003 },
  
  // Default fallback
  'default': { inputCostPer1k: 0.001, outputCostPer1k: 0.002 }
};

/** The price of `model`, else of the closest name (`gpt-4o-mini-2024-07-18` is no `gpt-4o`), else the default. */
export function pricingOf(model: string): ModelPricing {
  if (MODEL_PRICING[model]) return MODEL_PRICING[model];
  const keys = Object.keys(MODEL_PRICING);
  const closest = keys.filter((key) => model.includes(key)).sort((a, b) => b.length - a.length)[0]
    ?? keys.find((key) => key.includes(model));
  return MODEL_PRICING[closest ?? 'default'];
}

/** USD for these tokens. */
export function costOf(input: number, output: number, { inputCostPer1k, outputCostPer1k }: ModelPricing): number {
  return (input / 1000) * inputCostPer1k + (output / 1000) * outputCostPer1k;
}
