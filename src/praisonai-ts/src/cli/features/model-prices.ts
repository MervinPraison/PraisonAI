/** What the models cost. Apart from `CostTracker`, because every agent counts its cost. */
import { parseModelString } from '../../llm/model-string';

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
  'gpt-5.3-codex': { inputCostPer1k: 0.00175, outputCostPer1k: 0.014 },
  'gpt-5.2-codex': { inputCostPer1k: 0.00175, outputCostPer1k: 0.014 },
  'gpt-5.1': { inputCostPer1k: 0.00125, outputCostPer1k: 0.01 },
  'gpt-5.1-codex-mini': { inputCostPer1k: 0.00025, outputCostPer1k: 0.002 },
  // gpt-5 to gpt-5-pro, gpt-4.1-nano and the o models: checked on OpenAI's page of each model, 30 December 2026.
  // `gpt-5-codex` and `gpt-5-chat-latest` cost what `gpt-5` costs.
  'gpt-5': { inputCostPer1k: 0.00125, outputCostPer1k: 0.01 },
  'gpt-5-mini': { inputCostPer1k: 0.00025, outputCostPer1k: 0.002 },
  'gpt-5-nano': { inputCostPer1k: 0.00005, outputCostPer1k: 0.0004 },
  'gpt-5-pro': { inputCostPer1k: 0.015, outputCostPer1k: 0.12 },
  'gpt-4.1': { inputCostPer1k: 0.002, outputCostPer1k: 0.008 },
  'gpt-4.1-mini': { inputCostPer1k: 0.0004, outputCostPer1k: 0.0016 },
  'gpt-4.1-nano': { inputCostPer1k: 0.0001, outputCostPer1k: 0.0004 },
  'gpt-4o': { inputCostPer1k: 0.0025, outputCostPer1k: 0.01 },
  'gpt-4o-mini': { inputCostPer1k: 0.00015, outputCostPer1k: 0.0006 },
  'gpt-4-turbo': { inputCostPer1k: 0.01, outputCostPer1k: 0.03 },
  'gpt-4': { inputCostPer1k: 0.03, outputCostPer1k: 0.06 },
  'gpt-3.5-turbo': { inputCostPer1k: 0.0005, outputCostPer1k: 0.0015 },
  'o1': { inputCostPer1k: 0.015, outputCostPer1k: 0.06 },
  'o1-mini': { inputCostPer1k: 0.0011, outputCostPer1k: 0.0044 },
  'o1-preview': { inputCostPer1k: 0.015, outputCostPer1k: 0.06 },
  'o1-pro': { inputCostPer1k: 0.15, outputCostPer1k: 0.6 },
  'o3': { inputCostPer1k: 0.002, outputCostPer1k: 0.008 },
  'o3-pro': { inputCostPer1k: 0.02, outputCostPer1k: 0.08 },
  'o3-mini': { inputCostPer1k: 0.0011, outputCostPer1k: 0.0044 },
  'o4-mini': { inputCostPer1k: 0.0011, outputCostPer1k: 0.0044 },
  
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
  'claude-3-7-sonnet': { inputCostPer1k: 0.003, outputCostPer1k: 0.015 },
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
  'gemini-2.5-pro': { inputCostPer1k: 0.00125, outputCostPer1k: 0.01 },
  'gemini-2.5-flash': { inputCostPer1k: 0.0003, outputCostPer1k: 0.0025 },
  'gemini-2.5-flash-lite': { inputCostPer1k: 0.0001, outputCostPer1k: 0.0004 },
  'gemini-2.0-flash': { inputCostPer1k: 0.0001, outputCostPer1k: 0.0004 },
  'gemini-1.5-pro': { inputCostPer1k: 0.00125, outputCostPer1k: 0.005 },
  'gemini-1.5-flash': { inputCostPer1k: 0.000075, outputCostPer1k: 0.0003 },
  
  // Default fallback
  'default': { inputCostPer1k: 0.001, outputCostPer1k: 0.002 }
};

const LOCAL = /^(?:ollama|lm-studio)\//i;
const FREE: ModelPricing = { inputCostPer1k: 0, outputCostPer1k: 0 };

/** Whether `name` is a whole part of `model`, as in `us.anthropic.claude-opus-5-v1:0` or `openai/gpt-5@2025-08-07`. */
function isPart(model: string, name: string): boolean {
  for (let at = model.indexOf(name); at >= 0; at = model.indexOf(name, at + 1)) {
    if ((at === 0 || '/.:-'.includes(model[at - 1])) && /^(?:$|[-@:])/.test(model.slice(at + name.length))) return true;
  }
  return false;
}

/** The row of `model`: its own, else that of the longest name in it. A row with a date also holds without it. */
function rowOf(model: string): ModelPricing | undefined {
  if (LOCAL.test(model)) return FREE;
  if (model !== 'default' && Object.prototype.hasOwnProperty.call(MODEL_PRICING, model)) return MODEL_PRICING[model];
  let longest = 0;
  let row: ModelPricing | undefined;
  for (const [key, price] of Object.entries(MODEL_PRICING)) {
    const name = key.replace(/-(?:\d{8}|preview)$/, '');
    if (key === 'default' || name.length <= longest || !isPart(model, name)) continue;
    longest = name.length;
    row = price;
  }
  return row;
}

/**
 * The price of `model`, else of the longest listed name in it (`gpt-4o-mini-2024-07-18` is no `gpt-4o`), else the
 * default, which is a guess: see {@link hasPrice}. What `ollama/` and `lm-studio/` run on the user's computer is free.
 */
export function pricingOf(model: string): ModelPricing {
  return rowOf(model) ?? MODEL_PRICING.default;
}

/** Whether the price of `model` is known. */
export function hasPrice(model: string): boolean {
  return rowOf(model) !== undefined;
}

/** The name to count `model` under: without its provider, unless that is what makes it free. */
export function billedName(model: string): string {
  return LOCAL.test(model) ? model : parseModelString(model).modelId;
}

/** USD for these tokens. */
export function costOf(input: number, output: number, { inputCostPer1k, outputCostPer1k }: ModelPricing): number {
  return (input / 1000) * inputCostPer1k + (output / 1000) * outputCostPer1k;
}
