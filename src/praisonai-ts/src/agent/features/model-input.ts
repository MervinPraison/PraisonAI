/**
 * What `Agent({ llm })` / `Agent({ model })` may be: a model name, an
 * `LLMConfig` settings object, or a model object that answers by itself (any
 * `LLMProvider`, such as `ScriptedModel`). Anything else is refused here: a
 * model object mistaken for settings meant the agent silently called the
 * default provider instead.
 */
import type { LLMConfig } from '../../llm';
import type { LLMProvider } from '../../llm/providers/types';

/** Accepted by the `llm` and `model` options of an Agent. */
export type AgentModelInput = string | LLMConfig | LLMProvider;

export interface ResolvedModelInput {
  name?: string;
  config?: LLMConfig;
  provider?: LLMProvider;
}

const LLM_CONFIG_KEYS: ReadonlySet<string> = new Set<keyof LLMConfig>([
  'model', 'temperature', 'maxTokens', 'apiKey', 'baseURL', 'timeout', 'topP', 'n', 'presencePenalty',
  'frequencyPenalty', 'logitBias', 'responseFormat', 'seed', 'logprobs', 'topLogprobs', 'apiVersion',
  'stopPhrases', 'events', 'webSearch', 'webFetch', 'promptCaching', 'claudeMemory', 'failoverManager',
  'auth', 'maxIter',
]);

function isModelObject(value: object): value is LLMProvider {
  const candidate = value as Partial<LLMProvider>;
  return typeof candidate.generateText === 'function' && typeof candidate.streamText === 'function';
}

function isLLMConfig(value: object): value is LLMConfig {
  const { model } = value as { model?: unknown };
  if (model !== undefined && model !== null && typeof model !== 'string') return false;
  const keys = Object.keys(value);
  return keys.length === 0 ? Object.getPrototypeOf(value) === Object.prototype : keys.some((key) => LLM_CONFIG_KEYS.has(key));
}

/** Sort a `llm` / `model` value into a name, settings or a model object. */
export function resolveModelInput(option: 'llm' | 'model', value: unknown): ResolvedModelInput {
  if (value === undefined || value === null || value === '') return {};
  if (typeof value === 'string') return { name: value };
  if (typeof value === 'object') {
    if (isModelObject(value)) {
      const id = value.modelId || 'model';
      return { name: id.includes('/') ? id : `${value.providerId || 'custom'}/${id}`, provider: value };
    }
    if (isLLMConfig(value)) return { name: value.model || undefined, config: value };
  }
  throw new TypeError(
    `Agent ${option}: unsupported value. Pass a model name such as "gpt-4o-mini" or "anthropic/claude-sonnet-5-5", ` +
    'an LLMConfig object ({ model, temperature, maxTokens, apiKey, baseURL }), or a model object with ' +
    'generateText() and streamText() (an LLMProvider, such as ScriptedModel).'
  );
}
