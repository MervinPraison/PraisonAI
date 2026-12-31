/**
 * What an agent has used, and its optional cost budget.
 *
 * Python parity: `Agent.cost_summary` and
 * `ExecutionConfig(max_budget=..., on_budget_exceeded=...)`
 * (praisonaiagents/agent/chat_mixin.py `_record_llm_usage` / `_llm_usage_sink`).
 *
 * - Usage is always counted. `maxBudget: 0` or unset sets no cap (Python
 *   treats 0 as unset).
 * - Lifetime: one budget per Agent instance, accumulated across every
 *   `start`/`chat` call, as in Python (`_total_cost` is never reset).
 * - Cost: provider-reported token usage priced as by `CostTracker`
 *   (`MODEL_PRICING`). A model with no pricing entry is priced at the
 *   `default` entry, so it still counts against the cap, with one warning. A call whose
 *   provider reports no usage costs nothing.
 * - With `'stop'` a turn whose estimated cost would reach the cap is refused before
 *   its first request: the messages, and an answer of `maxTokens` (1024 when unset).
 * - A call that costs more than expected and crosses the cap has already been paid
 *   for: `BudgetExceededError` is thrown with its text as `partialText`, and every
 *   later model call on the agent is refused before a request is sent.
 *   `'warn'` logs and a callback is invoked on every call at or over the cap.
 * - Counted too: what the agent asks outside its main turn, such as a plan, a
 *   critique, a summary or the verdict of a guardrail given as text.
 */
import { BudgetExceededError } from '../../tools/registry/types';
import { costOf, hasPrice, pricingOf } from '../../cli/features/model-prices';
import { estimateTokensHeuristic } from '../../context/token-estimate';
import { withPartialText } from '../../llm/answer-outcome';
import { checkBeforeRetry } from '../../llm/retry';
import { Logger } from '../../utils/logger';

/** The next request is estimated to cost more than the remaining agent budget. */
export class BudgetEstimateExceededError extends BudgetExceededError {}

/** What to do once the budget is reached: throw, log, or call back. */
export type BudgetExceededAction = 'stop' | 'warn' | ((totalCost: number, maxBudget: number) => void);

/** Model-call methods of `OpenAIService` and `LLMProvider` that the budget meters. */
const METERED = new Set([
  'generateText', 'generateObject', 'streamText',
  'generateChat', 'streamChat', 'streamChatWithTools', 'chatCompletion',
]);

/** Python `DEFAULT_OUTPUT_RESERVATION_TOKENS`: what an answer is expected to take when `maxTokens` is unset. */
const EXPECTED_ANSWER_TOKENS = 1024;

function tokens(usage: any, ...keys: string[]): number {
  for (const key of keys) {
    const value = usage?.[key];
    if (typeof value === 'number' && Number.isFinite(value) && value > 0) return value;
  }
  return 0;
}

/** The text in what a metered method returned. */
function answerText(result: any): string {
  const text = typeof result === 'string' ? result : result?.text ?? result?.content;
  if (typeof text === 'string' && text) return text;
  return result?.object === undefined ? '' : JSON.stringify(result.object);
}

/** What an agent's model calls have used so far (Python's `Agent.cost_summary`). */
export interface AgentCostSummary {
  tokensIn: number;
  tokensOut: number;
  /** USD, priced with `MODEL_PRICING`; a model that is not listed counts at its `default` price. */
  cost: number;
  /** Calls whose provider reported usage. */
  llmCalls: number;
}

/** One model call, for a report. */
export interface ModelCall {
  /** Milliseconds since 1970, when the call ended. */
  timestamp: number;
  model: string;
  inputTokens: number;
  outputTokens: number;
}

/** {@link AgentCostSummary} in parts. */
export interface AgentUsageDetails {
  models: Record<string, { inputTokens: number; outputTokens: number; calls: number }>;
  /** The last 20 calls, newest last. */
  recent: ModelCall[];
}

/** USD for these tokens. */
export function priceOf(model: string, input: number, output: number): number {
  return costOf(input, output, pricingOf(model));
}

type UsageListener = (budget: AgentBudget, tokensIn: number, tokensOut: number, cost: number) => void;
let usageListener: UsageListener | undefined;

/** `listener` hears of every model call of every agent (`loop/record.ts`, once a run is recorded). */
export function onModelUsage(listener: UsageListener): void {
  usageListener = listener;
}

/** What watches the model calls of all agents, for a limit that several of them share (`team-budget.ts`). */
export interface CallWatcher {
  /** Before a request is sent. Throws to refuse it. */
  beforeCall(): void;
  /** After a call. No tokens: its provider did not report them. `model` may also name what else answered. */
  afterCall(model: string, tokensIn: number, tokensOut: number, cost: number): void;
}
let watcher: CallWatcher | undefined;

export function watchModelCalls(one: CallWatcher): void {
  watcher = one;
  checkBeforeRetry(() => one.beforeCall());
}

/** Refuses a model call once a limit that this agent shares with others is spent. */
export function ensureSharedBudget(): void {
  watcher?.beforeCall();
}

/** `model` has answered, and nobody knows with how many tokens. */
export function noteUncounted(model: string): void {
  watcher?.afterCall(model, 0, 0, 0);
}

/**
 * `input` as it is billed: what came from the provider's cache costs a tenth (a quarter with
 * GPT-4.1, half with older OpenAI models), and what Claude or a newer GPT put there a quarter more. Checked 25 December 2026.
 */
function billedInput(model: string, input: number, usage: any): number {
  const details = usage?.prompt_tokens_details;
  const read = Math.min(input, tokens(usage, 'cachedTokens') || tokens(details, 'cached_tokens'));
  const written = tokens(usage, 'cacheWriteTokens') || tokens(details, 'cache_write_tokens');
  const saved = /gpt-4\.1/.test(model) ? 0.75 : /gpt-4|(^|\/)o\d/.test(model) ? 0.5 : 0.9;
  return input - read * saved + written * 0.25;
}

export class AgentBudget {
  /** USD spent so far by this agent. */
  totalCost = 0;
  /** Told about the tokens of every call, for a caller that shows them. */
  onUsage?: (model: string, input: number, output: number) => void;
  private tokensIn = 0;
  private tokensOut = 0;
  private llmCalls = 0;
  // Made by the first call and kept small: a program may hold thousands of agents.
  private models?: AgentUsageDetails['models'];
  private recent?: ModelCall[];
  private guessed?: Set<string>;

  constructor(
    private readonly agentName: string,
    /** USD; `Infinity` counts without a cap. */
    readonly maxBudget: number,
    private readonly onExceeded: BudgetExceededAction = 'stop',
  ) {}

  /** Whether spending is capped. */
  get capped(): boolean {
    return this.maxBudget !== Infinity;
  }

  /** The totals so far. */
  summary(): AgentCostSummary {
    return { tokensIn: this.tokensIn, tokensOut: this.tokensOut, cost: this.totalCost, llmCalls: this.llmCalls };
  }

  /** The totals for each model, and the last calls. */
  details(): AgentUsageDetails {
    return {
      models: Object.fromEntries(Object.entries(this.models ?? {}).map(([model, total]) => [model, { ...total }])),
      recent: [...(this.recent ?? [])],
    };
  }

  /** Refuse a new model call once a `'stop'` budget is spent, this agent's own or its team's. */
  ensureAvailable(): void {
    ensureSharedBudget();
    if (this.onExceeded === 'stop' && this.totalCost >= this.maxBudget) {
      throw new BudgetExceededError(this.agentName, this.totalCost, this.maxBudget);
    }
  }

  /**
   * Refuse a turn that would reach a `'stop'` budget (Python `_estimate_min_call_cost`).
   * A minimum: tool descriptions and pictures are not counted.
   */
  ensureAffordable(model: string, messages: ReadonlyArray<{ content?: unknown }>, maxTokens?: number): void {
    if (!this.capped || this.onExceeded !== 'stop') return;
    const text = messages
      .flatMap(({ content }) => (Array.isArray(content) ? content.map((part) => part?.text) : [content]))
      .filter((part) => typeof part === 'string').join('');
    const estimate = priceOf(model, estimateTokensHeuristic(text), maxTokens || EXPECTED_ANSWER_TOKENS);
    if (this.totalCost + estimate < this.maxBudget) return;
    this.ensureAvailable();
    throw new BudgetEstimateExceededError(
      `Agent '${this.agentName}' would exceed budget before call: ` +
      `$${this.totalCost.toFixed(4)} + est $${estimate.toFixed(4)} >= $${this.maxBudget.toFixed(4)}`,
      { budgetType: 'cost', limit: this.maxBudget, used: this.totalCost, agentId: this.agentName },
    );
  }

  /** Add one call's provider usage (OpenAI or AI SDK field names), or note that there is none. */
  add(model: string, usage: unknown): void {
    // A provider that chooses between models says which one it was (`RouterAgent`).
    const { model: chosen, alsoPaid } = (usage ?? {}) as { model?: unknown; alsoPaid?: unknown[] };
    for (const one of alsoPaid ?? []) this.add(model, one);
    if (typeof chosen === 'string') model = chosen;
    const input = tokens(usage, 'promptTokens', 'prompt_tokens', 'inputTokens', 'input_tokens');
    const output = tokens(usage, 'completionTokens', 'completion_tokens', 'outputTokens', 'output_tokens');
    if (input === 0 && output === 0) return noteUncounted(model);
    this.onUsage?.(model, input, output);
    this.tokensIn += input;
    this.tokensOut += output;
    this.llmCalls++;
    const cost = priceOf(model, billedInput(model, input, usage), output);
    this.totalCost += cost;
    if (this.capped && !this.guessed?.has(model) && !hasPrice(model)) {
      (this.guessed ??= new Set()).add(model);
      const { inputCostPer1k, outputCostPer1k } = pricingOf(model);
      void Logger.warnAlways(`Agent '${this.agentName}': no price is known for '${model}', so maxBudget counts it at `
        + `$${inputCostPer1k * 1000} / $${outputCostPer1k * 1000} per million tokens.`);
    }
    usageListener?.(this, input, output, cost);
    watcher?.afterCall(model, input, output, cost);
    const total = ((this.models ??= {})[model] ??= { inputTokens: 0, outputTokens: 0, calls: 0 });
    total.inputTokens += input;
    total.outputTokens += output;
    total.calls++;
    const call = { timestamp: Date.now(), model, inputTokens: input, outputTokens: output };
    // Not pushed to an empty list: that makes room for 17.
    if (!this.recent) this.recent = [call];
    else if (this.recent.push(call) > 20) this.recent.shift();
  }

  /** Act on a reached budget after a call completes. `text` is what the call answered. */
  settle(text = ''): void {
    if (this.totalCost < this.maxBudget) return;
    if (this.onExceeded === 'stop') {
      throw withPartialText(new BudgetExceededError(this.agentName, this.totalCost, this.maxBudget), text);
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
      get: (obj, prop) => {
        // Read on the object itself, so a provider with private fields works.
        const value = Reflect.get(obj, prop);
        if (typeof value !== 'function' || prop === 'constructor') return value;
        // The provider's other methods may read private fields too.
        if (typeof prop !== 'string' || !METERED.has(prop)) return value.bind(obj);
        return async (...args: unknown[]) => {
          this.ensureAvailable();
          let result;
          try {
            result = await value.apply(obj, args);
          } catch (error) {
            // An answer that was of no use, such as one that misses its schema, is paid for too.
            const usage = (error as { usage?: unknown } | null)?.usage;
            if (readUsage && usage) {
              this.add(model, usage);
              // To warn, or to call the caller's function. The caller gets the error of the model.
              try { this.settle(); } catch { /* the next call is refused */ }
            }
            throw error;
          }
          if (prop === 'streamText' && result && typeof result[Symbol.asyncIterator] === 'function') {
            return this.meterStream(result, model);
          }
          if (readUsage) this.add(model, (result as { usage?: unknown } | null)?.usage);
          this.settle(answerText(result));
          return result;
        };
      },
    });
  }

  private async *meterStream(stream: AsyncIterable<any>, model: string): AsyncGenerator<any> {
    // A stream may repeat its usage as it grows: the last one is the call's.
    let usage: unknown;
    let text = '';
    let answered = false;
    try {
      for await (const chunk of stream) {
        answered = true;
        if (chunk?.usage) usage = chunk.usage;
        if (typeof chunk?.text === 'string') text += chunk.text;
        yield chunk;
      }
    } finally {
      // Also when the answer broke off, or nobody read on.
      if (answered) this.add(model, usage);
    }
    this.settle(text);
  }
}

/** Build a budget from the agent config; without a cap it only counts. */
export function resolveBudget(
  agentName: string,
  maxBudget: number | undefined,
  onBudgetExceeded: BudgetExceededAction | undefined,
): AgentBudget {
  if (maxBudget === undefined || maxBudget === null) return new AgentBudget(agentName, Infinity);
  if (typeof maxBudget !== 'number' || !Number.isFinite(maxBudget) || maxBudget < 0) {
    throw new TypeError(`Invalid maxBudget: ${String(maxBudget)}. Expected a non-negative number of USD.`);
  }
  // Python treats a falsy `max_budget` (0) as "no budget".
  if (maxBudget === 0) return new AgentBudget(agentName, Infinity);
  const action = onBudgetExceeded ?? 'stop';
  if (action !== 'stop' && action !== 'warn' && typeof action !== 'function') {
    throw new TypeError(`Invalid onBudgetExceeded: ${String(action)}. Expected 'stop', 'warn' or a function.`);
  }
  return new AgentBudget(agentName, maxBudget, action);
}
