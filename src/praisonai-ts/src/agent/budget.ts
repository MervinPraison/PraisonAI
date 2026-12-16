/**
 * Agent USD budget guard (Python ExecutionConfig.max_budget parity).
 *
 * Pre-call projected cost uses input size + a reserved output token floor so a
 * tiny ``maxBudget`` (e.g. 1e-6) blocks before the first paid request.
 * Post-call accounting uses provider usage when present, else the same floor.
 */

import { BudgetExceededError } from '../tools/registry/types';

/** Output-token reservation when ``maxTokens`` is unset (Python DEFAULT_OUTPUT_RESERVATION_TOKENS). */
export const DEFAULT_OUTPUT_RESERVATION_TOKENS = 1024;

/** USD per 1K tokens — subset aligned with CLI CostTracker / Python cost_utils. */
export interface ModelPricing {
  inputCostPer1k: number;
  outputCostPer1k: number;
}

const MODEL_PRICING: Record<string, ModelPricing> = {
  'gpt-4o': { inputCostPer1k: 0.005, outputCostPer1k: 0.015 },
  'gpt-4o-mini': { inputCostPer1k: 0.00015, outputCostPer1k: 0.0006 },
  'gpt-4-turbo': { inputCostPer1k: 0.01, outputCostPer1k: 0.03 },
  'gpt-3.5-turbo': { inputCostPer1k: 0.0005, outputCostPer1k: 0.0015 },
  default: { inputCostPer1k: 0.001, outputCostPer1k: 0.002 },
};

export type BudgetExceededHandler =
  | 'stop'
  | 'warn'
  | ((totalCost: number, maxBudget: number) => void);

export interface AgentExecutionBudgetSettings {
  /** Hard USD ceiling. ``null`` = disabled (zero overhead). */
  maxBudget: number | null;
  /** ``stop`` raises; ``warn`` logs; callable receives (totalCost, maxBudget). */
  onBudgetExceeded: BudgetExceededHandler;
}

export interface AgentExecutionInput {
  maxBudget?: number | null;
  max_budget?: number | null;
  onBudgetExceeded?: BudgetExceededHandler;
  on_budget_exceeded?: BudgetExceededHandler;
}

const DISABLED: AgentExecutionBudgetSettings = {
  maxBudget: null,
  onBudgetExceeded: 'stop',
};

function numberField(source: Record<string, unknown>, ...names: string[]): number | null | undefined {
  for (const name of names) {
    const value = source[name];
    if (value === null) return null;
    if (typeof value === 'number' && Number.isFinite(value)) return value;
  }
  return undefined;
}

/**
 * Resolve ``Agent({ execution })`` budget fields.
 * Unknown / empty input → budget disabled.
 */
export function resolveExecutionBudget(value: unknown): AgentExecutionBudgetSettings {
  if (value == null || value === false) return { ...DISABLED };
  if (typeof value !== 'object') return { ...DISABLED };

  const source = value as Record<string, unknown>;
  const maxBudget = numberField(source, 'maxBudget', 'max_budget');
  const onRaw = source.onBudgetExceeded ?? source.on_budget_exceeded;

  let onBudgetExceeded: BudgetExceededHandler = 'stop';
  if (onRaw === 'warn' || onRaw === 'stop') {
    onBudgetExceeded = onRaw;
  } else if (typeof onRaw === 'function') {
    onBudgetExceeded = onRaw as BudgetExceededHandler;
  }

  if (maxBudget === undefined) {
    return { maxBudget: null, onBudgetExceeded };
  }
  return { maxBudget, onBudgetExceeded };
}

/** ~4 characters per token (matches Python heuristic). */
export function estimateTokensHeuristic(text: string): number {
  if (!text) return 0;
  return Math.max(1, Math.ceil(text.length / 4));
}

function extractMessageText(messages: unknown): string {
  if (!Array.isArray(messages)) return '';
  const parts: string[] = [];
  for (const msg of messages) {
    if (!msg || typeof msg !== 'object') continue;
    const content = (msg as { content?: unknown }).content;
    if (typeof content === 'string') {
      parts.push(content);
    } else if (Array.isArray(content)) {
      for (const part of content) {
        if (part && typeof part === 'object' && typeof (part as { text?: unknown }).text === 'string') {
          parts.push((part as { text: string }).text);
        }
      }
    } else if (content != null) {
      parts.push(String(content));
    }
  }
  return parts.join('');
}

export function getModelPricing(model: string): ModelPricing {
  const bare = model.includes('/') ? model.split('/').slice(1).join('/') : model;
  if (MODEL_PRICING[bare]) return MODEL_PRICING[bare];
  if (MODEL_PRICING[model]) return MODEL_PRICING[model];
  for (const [key, pricing] of Object.entries(MODEL_PRICING)) {
    if (key === 'default') continue;
    if (bare.includes(key) || key.includes(bare)) return pricing;
  }
  return MODEL_PRICING.default;
}

export function calculateLlmCost(
  model: string,
  promptTokens: number,
  completionTokens: number,
): number {
  const pricing = getModelPricing(model);
  return (promptTokens / 1000) * pricing.inputCostPer1k
    + (completionTokens / 1000) * pricing.outputCostPer1k;
}

/**
 * Minimum projected USD for the next call (Python ``_estimate_min_call_cost``).
 */
export function estimateMinCallCost(
  model: string,
  messages: unknown,
  maxTokens?: number | null,
): number {
  const text = extractMessageText(messages);
  const promptTokens = estimateTokensHeuristic(text);
  let completionTokens = 0;
  if (typeof maxTokens === 'number' && maxTokens > 0) {
    completionTokens = Math.floor(maxTokens);
  } else if (text.length > 0) {
    completionTokens = DEFAULT_OUTPUT_RESERVATION_TOKENS;
  }
  return calculateLlmCost(model, promptTokens, completionTokens);
}

export function throwBudgetExceeded(
  agentName: string,
  totalCost: number,
  maxBudget: number,
): never {
  throw new BudgetExceededError(
    `Agent '${agentName}' exceeded budget: $${totalCost.toFixed(4)} >= $${maxBudget.toFixed(4)}`,
    { budgetType: 'cost', limit: maxBudget, used: totalCost, agentId: agentName },
  );
}

/**
 * Pre-call guard (Python ``_chat_completion``): only ``stop`` mode refuses
 * dispatch when projected spend would meet/exceed the ceiling.
 */
export function assertBudgetAllowsCall(opts: {
  agentName: string;
  model: string;
  messages: unknown;
  maxTokens?: number | null;
  totalCost: number;
  settings: AgentExecutionBudgetSettings;
}): void {
  const { maxBudget, onBudgetExceeded } = opts.settings;
  if (maxBudget == null || onBudgetExceeded !== 'stop') return;

  const est = estimateMinCallCost(opts.model, opts.messages, opts.maxTokens);
  const projected = opts.totalCost + est;
  if (projected < maxBudget) return;

  throw new BudgetExceededError(
    `Agent '${opts.agentName}' would exceed budget before call: ` +
      `$${opts.totalCost.toFixed(4)} + est $${est.toFixed(4)} >= $${maxBudget.toFixed(4)}`,
    {
      budgetType: 'cost',
      limit: maxBudget,
      used: opts.totalCost,
      agentId: opts.agentName,
    },
  );
}

/**
 * Add one call's cost and enforce the ceiling after the response.
 * Returns the new total cost.
 */
export function recordLlmUsageAndEnforce(opts: {
  agentName: string;
  totalCost: number;
  costUsd: number;
  settings: AgentExecutionBudgetSettings;
  warn?: (message: string) => void;
}): number {
  const { maxBudget, onBudgetExceeded } = opts.settings;
  const next = opts.totalCost + opts.costUsd;
  if (maxBudget == null) return next;

  if (next >= maxBudget) {
    if (onBudgetExceeded === 'stop') {
      throwBudgetExceeded(opts.agentName, next, maxBudget);
    }
    if (onBudgetExceeded === 'warn') {
      opts.warn?.(
        `[budget] ${opts.agentName}: $${next.toFixed(4)} exceeded $${maxBudget.toFixed(4)} budget`,
      );
    } else if (typeof onBudgetExceeded === 'function') {
      onBudgetExceeded(next, maxBudget);
    }
  }
  return next;
}
