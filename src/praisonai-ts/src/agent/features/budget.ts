/**
 * Agent cost budget.
 *
 * Python parity: `ExecutionConfig(max_budget=..., on_budget_exceeded=...)`
 * (praisonaiagents/agent/chat_mixin.py `_record_llm_usage` / `_llm_usage_sink`).
 *
 * - `maxBudget: 0` or unset disables the budget (Python treats 0 as unset).
 * - Lifetime: one budget per Agent instance, accumulated across every
 *   `start`/`chat` call, as in Python (`_total_cost` is never reset).
 * - Cost: provider-reported token usage priced with `CostTracker`
 *   (`MODEL_PRICING`). A model with no pricing entry is priced at the
 *   `default` entry, so it still counts against the cap. A call whose
 *   provider reports no usage costs nothing.
 * - The call that crosses the cap has already been paid for; with `'stop'` its
 *   result is discarded and `BudgetExceededError` is thrown, and every later
 *   model call on the agent is refused before a request is sent.
 *   `'warn'` logs and a callback is invoked on every call at or over the cap.
 * - Deliberate difference: Python additionally refuses a call whose estimated
 *   minimum cost would cross the cap; this SDK checks only spent cost.
 * - Not counted: the planner (`planning`) and LLM guardrails run on their own
 *   model connections. Planning is refused once a `'stop'` budget is spent.
 */
import { BudgetExceededError } from '../../tools/registry/types';
import { CostTracker } from '../../cli/features/cost-tracker';
import { Logger } from '../../utils/logger';

/** What to do once the budget is reached: throw, log, or call back. */
export type BudgetExceededAction = 'stop' | 'warn' | ((totalCost: number, maxBudget: number) => void);

/** Model-call methods of `OpenAIService` and `LLMProvider` that the budget meters. */
const METERED = new Set([
  'generateText', 'generateObject', 'streamText',
  'generateChat', 'streamChat', 'streamChatWithTools', 'chatCompletion',
]);

function tokens(usage: any, ...keys: string[]): number {
  for (const key of keys) {
    const value = usage?.[key];
    if (typeof value === 'number' && Number.isFinite(value) && value > 0) return value;
  }
  return 0;
}

export class AgentBudget {
  /** USD spent so far by this agent. */
  totalCost = 0;
  private readonly pricing = new CostTracker();

  constructor(
    private readonly agentName: string,
    readonly maxBudget: number,
    private readonly onExceeded: BudgetExceededAction = 'stop',
  ) {}

  /** Refuse a new model call once a `'stop'` budget is spent. */
  ensureAvailable(): void {
    if (this.onExceeded === 'stop' && this.totalCost >= this.maxBudget) {
      throw new BudgetExceededError(this.agentName, this.totalCost, this.maxBudget);
    }
  }

  /** Add one call's provider usage (OpenAI or AI SDK field names). */
  add(model: string, usage: unknown): void {
    const input = tokens(usage, 'promptTokens', 'prompt_tokens', 'inputTokens', 'input_tokens');
    const output = tokens(usage, 'completionTokens', 'completion_tokens', 'outputTokens', 'output_tokens');
    if (input === 0 && output === 0) return;
    this.totalCost += this.pricing.calculateCost(model, input, output);
  }

  /** Act on a reached budget after a call completes. */
  settle(): void {
    if (this.totalCost < this.maxBudget) return;
    if (this.onExceeded === 'stop') {
      throw new BudgetExceededError(this.agentName, this.totalCost, this.maxBudget);
    }
    if (this.onExceeded === 'warn') {
      void Logger.warn(
        `[budget] ${this.agentName}: $${this.totalCost.toFixed(4)} exceeded $${this.maxBudget.toFixed(4)} budget`
      );
    } else if (typeof this.onExceeded === 'function') {
      this.onExceeded(this.totalCost, this.maxBudget);
    }
  }

  /**
   * Wrap a model transport so every call is refused when the budget is spent,
   * metered from the result's (or final stream chunk's) `usage`, and settled.
   */
  meter<T extends object>(target: T, model: string, { readUsage = true }: { readUsage?: boolean } = {}): T {
    return new Proxy(target, {
      get: (obj, prop, receiver) => {
        const value = Reflect.get(obj, prop, receiver);
        if (typeof prop !== 'string' || !METERED.has(prop) || typeof value !== 'function') return value;
        return async (...args: unknown[]) => {
          this.ensureAvailable();
          const result = await value.apply(obj, args);
          if (prop === 'streamText' && result && typeof result[Symbol.asyncIterator] === 'function') {
            return this.meterStream(result, model);
          }
          if (readUsage) this.add(model, (result as { usage?: unknown } | null)?.usage);
          this.settle();
          return result;
        };
      },
    });
  }

  private async *meterStream(stream: AsyncIterable<any>, model: string): AsyncGenerator<any> {
    for await (const chunk of stream) {
      if (chunk?.usage) this.add(model, chunk.usage);
      yield chunk;
    }
    this.settle();
  }
}

/** Build a budget from the agent config, or `undefined` when no cap is set. */
export function resolveBudget(
  agentName: string,
  maxBudget: number | undefined,
  onBudgetExceeded: BudgetExceededAction | undefined,
): AgentBudget | undefined {
  if (maxBudget === undefined || maxBudget === null) return undefined;
  if (typeof maxBudget !== 'number' || !Number.isFinite(maxBudget) || maxBudget < 0) {
    throw new TypeError(`Invalid maxBudget: ${String(maxBudget)}. Expected a non-negative number of USD.`);
  }
  // Python treats a falsy `max_budget` (0) as "no budget".
  if (maxBudget === 0) return undefined;
  const action = onBudgetExceeded ?? 'stop';
  if (action !== 'stop' && action !== 'warn' && typeof action !== 'function') {
    throw new TypeError(`Invalid onBudgetExceeded: ${String(action)}. Expected 'stop', 'warn' or a function.`);
  }
  return new AgentBudget(agentName, maxBudget, action);
}
