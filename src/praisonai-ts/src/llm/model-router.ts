/**
 * Picks a model for a task by how hard the task looks, what the model must be
 * able to do, and what it costs. No model is asked: the choice comes from words
 * in the task and from a table of model profiles.
 *
 * Python parity: praisonaiagents/llm/model_router.py
 */
import { resolveDefaultModel } from './default-model';

export const TaskComplexity = { SIMPLE: 1, MODERATE: 2, COMPLEX: 3, VERY_COMPLEX: 4 } as const;
export type TaskComplexity = (typeof TaskComplexity)[keyof typeof TaskComplexity];

export interface ModelProfile {
  /** As you would write it for an Agent, such as `gpt-6-luna` or `gemini/gemini-3.8-flash`. */
  name: string;
  provider: string;
  /** The easiest and the hardest tasks it is for, from 1 (simple) to 4 (very complex). */
  complexityRange: [TaskComplexity, TaskComplexity];
  /** USD, the average of input and output. */
  costPer1kTokens: number;
  strengths?: string[];
  /** Such as `text`, `vision` and `function-calling`. */
  capabilities: string[];
  contextWindow: number;
  /** Default: true */
  supportsTools?: boolean;
  /** False keeps a retiring model known (cost, profile, explicit `allowedModels`) without auto-selecting it. Default: true */
  autoSelect?: boolean;
}

export interface ModelRouterOptions {
  /** Default: the built-in table */
  models?: ModelProfile[];
  /** Used when no model fits. */
  defaultModel?: string;
  /** Models that cost more per 1,000 tokens (USD) are never chosen. */
  costThreshold?: number;
  /** Among the models that fit, one of these vendors is taken first. */
  preferredProviders?: string[];
}

export interface SelectModelOptions {
  requiredCapabilities?: string[];
  /** Names of the tools the task may use. */
  toolsRequired?: string[];
  /** Tokens */
  contextSize?: number;
  /** true takes the cheapest model that fits, false the most capable one. Default: true */
  budgetConscious?: boolean;
  /** Choose only among these. The nearest one is taken when none is made for tasks this hard. */
  allowedModels?: string[];
}

const { SIMPLE, MODERATE, COMPLEX, VERY_COMPLEX } = TaskComplexity;
const TOOLS = ['text', 'function-calling'];
const VISION = ['text', 'vision', 'function-calling'];

/** Prices and limits of December 2026. Pass your own `models` for others. */
export const DEFAULT_MODEL_PROFILES: readonly ModelProfile[] = [
  { name: 'gpt-6-luna', provider: 'openai', complexityRange: [SIMPLE, MODERATE], costPer1kTokens: 0.0003, strengths: ['speed', 'cost-effective', 'multimodal', 'basic-reasoning'], capabilities: VISION, contextWindow: 1000000 },
  // OpenAI switches off gpt-4o and gpt-4o-mini on 14 January 2027.
  { name: 'gpt-4o-mini', provider: 'openai', complexityRange: [SIMPLE, MODERATE], costPer1kTokens: 0.000375, strengths: ['speed', 'cost-effective', 'basic-reasoning'], capabilities: TOOLS, contextWindow: 128000, autoSelect: false },
  { name: 'gemini/gemini-3.5-flash-lite', provider: 'google', complexityRange: [SIMPLE, MODERATE], costPer1kTokens: 0.0014, strengths: ['speed', 'cost-effective', 'multimodal'], capabilities: VISION, contextWindow: 1048576 },
  { name: 'claude-haiku-4-5-20251001', provider: 'anthropic', complexityRange: [SIMPLE, MODERATE], costPer1kTokens: 0.003, strengths: ['speed', 'instruction-following'], capabilities: TOOLS, contextWindow: 200000 },
  { name: 'gpt-6.2-sol', provider: 'openai', complexityRange: [MODERATE, COMPLEX], costPer1kTokens: 0.006, strengths: ['reasoning', 'code-generation', 'general-purpose'], capabilities: VISION, contextWindow: 1050000 },
  { name: 'gpt-6-sol', provider: 'openai', complexityRange: [MODERATE, COMPLEX], costPer1kTokens: 0.006, strengths: ['reasoning', 'code-generation', 'general-purpose'], capabilities: VISION, contextWindow: 1050000 },
  { name: 'gpt-4o', provider: 'openai', complexityRange: [MODERATE, COMPLEX], costPer1kTokens: 0.00625, strengths: ['reasoning', 'code-generation', 'general-purpose'], capabilities: VISION, contextWindow: 128000, autoSelect: false },
  { name: 'claude-sonnet-5-5', provider: 'anthropic', complexityRange: [MODERATE, VERY_COMPLEX], costPer1kTokens: 0.006, strengths: ['reasoning', 'code-generation', 'analysis', 'writing'], capabilities: VISION, contextWindow: 1000000 },
  { name: 'gemini/gemini-3.8-flash', provider: 'google', complexityRange: [COMPLEX, VERY_COMPLEX], costPer1kTokens: 0.00225, strengths: ['reasoning', 'long-context', 'multimodal'], capabilities: VISION, contextWindow: 1048576 },
  { name: 'claude-opus-5-5', provider: 'anthropic', complexityRange: [COMPLEX, VERY_COMPLEX], costPer1kTokens: 0.012, strengths: ['deep-reasoning', 'complex-analysis', 'creative-writing'], capabilities: VISION, contextWindow: 1000000 },
  { name: 'deepseek/deepseek-flash', provider: 'deepseek', complexityRange: [COMPLEX, VERY_COMPLEX], costPer1kTokens: 0.00075, strengths: ['reasoning', 'code-generation', 'mathematics'], capabilities: TOOLS, contextWindow: 1000000 },
];

/** Hardest first: the first list with a word of the task decides. */
const KEYWORDS: ReadonlyArray<readonly [TaskComplexity, readonly string[]]> = [
  [VERY_COMPLEX, ['multi-step', 'comprehensive analysis', 'deep dive', 'research', 'strategic', 'framework', 'system design', 'proof', 'theorem']],
  [COMPLEX, ['implement', 'code', 'develop', 'design', 'create algorithm', 'optimize', 'debug', 'refactor', 'architect', 'solve']],
  [MODERATE, ['summarize', 'explain', 'compare', 'describe', 'analyze briefly', 'find', 'search', 'extract', 'classify', 'categorize']],
  [SIMPLE, ['calculate', 'compute', 'what is', 'define', 'list', 'count', 'simple', 'basic', 'check', 'verify', 'yes or no', 'true or false']],
];

const bareName = (name: string) => name.slice(name.indexOf('/') + 1);
const vendorOf = (id: string) => (id.toLowerCase() === 'gemini' ? 'google' : id.toLowerCase());

export class ModelRouter {
  readonly models: readonly ModelProfile[];
  readonly defaultModel?: string;
  readonly costThreshold?: number;
  readonly preferredProviders: readonly string[];

  constructor(options: ModelRouterOptions = {}) {
    this.models = options.models?.length ? options.models : DEFAULT_MODEL_PROFILES;
    this.defaultModel = options.defaultModel;
    this.costThreshold = options.costThreshold;
    this.preferredProviders = options.preferredProviders ?? [];
  }

  analyzeTaskComplexity(task: string, toolsRequired: string[] = [], contextSize = 0): TaskComplexity {
    const lower = task.toLowerCase();
    for (const [level, words] of KEYWORDS) {
      if (words.some((word) => lower.includes(word))) return level;
    }
    return toolsRequired.length > 3 || contextSize > 50000 ? COMPLEX : MODERATE;
  }

  /**
   * The name of the model for a task.
   * @throws when `allowedModels` is given and none of them meets the requirements
   */
  selectModel(task: string, options: SelectModelOptions = {}): string {
    const { requiredCapabilities = [], toolsRequired = [], contextSize = 0, budgetConscious = true, allowedModels } = options;
    const complexity = this.analyzeTaskComplexity(task, toolsRequired, contextSize);
    const pool = allowedModels
      ? [...new Set(allowedModels)].map((name) => this.getModelInfo(name)).filter((each) => each !== undefined)
      : this.models.filter((model) => model.autoSelect !== false);
    const able = pool.filter((model) =>
      requiredCapabilities.every((each) => model.capabilities.includes(each)) &&
      (toolsRequired.length === 0 || model.supportsTools !== false) &&
      model.contextWindow >= contextSize &&
      (this.costThreshold === undefined || model.costPer1kTokens <= this.costThreshold));

    const distance = ({ complexityRange: [low, high] }: ModelProfile) => Math.max(low - complexity, complexity - high, 0);
    const nearest = allowedModels ? Math.min(...able.map(distance)) : 0;
    const candidates = able.filter((model) => distance(model) === nearest);
    if (candidates.length === 0) {
      if (!allowedModels) return this.defaultModel ?? resolveDefaultModel();
      throw new Error(
        `None of the models ${allowedModels.join(', ')} can do this. Needed: ${[...requiredCapabilities, `${contextSize} tokens of context`].join(', ')}` +
        `${this.costThreshold === undefined ? '' : `, at most $${this.costThreshold} per 1,000 tokens`}. ` +
        'A model that is not in the built-in table needs a profile in `modelRouter.models`.'
      );
    }
    candidates.sort(budgetConscious
      ? (a, b) => a.costPer1kTokens - b.costPer1kTokens
      : (a, b) => b.complexityRange[1] - a.complexityRange[1]);
    for (const wanted of this.preferredProviders) {
      const preferred = candidates.find(({ provider }) => vendorOf(provider) === vendorOf(wanted));
      if (preferred) return preferred.name;
    }
    return candidates[0].name;
  }

  /** The profile of a model, with or without its vendor in front. */
  getModelInfo(name: string): ModelProfile | undefined {
    const exact = this.models.find((model) => model.name === name);
    if (exact) return exact;
    const vendor = name.includes('/') ? vendorOf(name.slice(0, name.indexOf('/'))) : undefined;
    const same = this.models.find((model) => bareName(model.name) === bareName(name) && (!vendor || vendorOf(model.provider) === vendor));
    return same && { ...same, name };
  }

  /** USD; 0 for a model without a profile. */
  estimateCost(name: string, tokens: number): number {
    return ((this.getModelInfo(name)?.costPer1kTokens ?? 0) * tokens) / 1000;
  }
}
