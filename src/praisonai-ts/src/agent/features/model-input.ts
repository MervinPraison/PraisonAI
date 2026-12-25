/**
 * What `Agent({ llm })` / `Agent({ model })` may be: a model name, an
 * `LLMConfig` settings object, or a model object that answers by itself (an AI
 * SDK model, or any `LLMProvider`, such as `ScriptedModel`). Anything else is refused here: a
 * model object mistaken for settings meant the agent silently called the
 * default provider instead.
 */
import type { LLMConfig } from '../../llm';
import type { LLMProvider } from '../../llm/providers/types';
import { isAISDKModelObject, type AISDKModelObject } from '../../llm/providers/ai-sdk/model-object-types';

/** Accepted by the `llm` and `model` options of an Agent. */
export type AgentModelInput = string | LLMConfig | LLMProvider | AISDKModelObject;

export interface ResolvedModelInput {
  name?: string;
  config?: LLMConfig;
  provider?: LLMProvider;
  /** The model object has its own temperature, so the Agent's default is not sent. */
  ownTemperature?: boolean;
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

/** An AI SDK model object as an `LLMProvider`. Its code loads with the first call; `maxTokens` is read for each. */
function fromAISDKModel(model: AISDKModelObject, maxTokens?: () => number | undefined): LLMProvider {
  let loading: Promise<LLMProvider> | undefined;
  const load = () => loading ??= import('../../llm/providers/ai-sdk/model-object')
    .then(({ AISDKModelProvider }) => new AISDKModelProvider(model, maxTokens));
  return {
    providerId: model.provider,
    modelId: model.modelId,
    generateText: async (options) => (await load()).generateText(options),
    streamText: async (options) => (await load()).streamText(options),
    generateObject: async (options) => (await load()).generateObject(options),
  };
}

/** Sort a `llm` / `model` value into a name, settings or a model object. */
export function resolveModelInput(
  option: 'llm' | 'model',
  value: unknown,
  maxTokens?: () => number | undefined
): ResolvedModelInput {
  if (value === undefined || value === null || value === '') return {};
  if (typeof value === 'string') return { name: value };
  if (typeof value === 'object') {
    if (isModelObject(value)) {
      const id = value.modelId || 'model';
      return { name: id.includes('/') ? id : `${value.providerId || 'custom'}/${id}`, provider: value };
    }
    if (isAISDKModelObject(value)) {
      if (!/^v[1-4]$/.test(value.specificationVersion)) {
        throw new TypeError(
          `Agent ${option}: this AI SDK model object uses specification ${value.specificationVersion}. ` +
          'Versions v1 to v4 (AI SDK 4 to 7) are supported.'
        );
      }
      const id = value.modelId || 'model';
      // `openai.responses` and `google.generative-ai` name the vendor first.
      const vendor = value.provider?.split('.')[0] || 'custom';
      return { name: id.includes('/') ? id : `${vendor}/${id}`, provider: fromAISDKModel(value, maxTokens), ownTemperature: true };
    }
    if (isLLMConfig(value)) return { name: value.model || undefined, config: value };
  }
  throw new TypeError(
    `Agent ${option}: unsupported value. Pass a model name such as "gpt-6-luna" or "anthropic/claude-sonnet-5-5", ` +
    'an LLMConfig object ({ model, temperature, maxTokens, apiKey, baseURL }), an AI SDK model object such as ' +
    'openai("gpt-6-luna"), or a model object with generateText() and streamText() (an LLMProvider, such as ScriptedModel).'
  );
}
