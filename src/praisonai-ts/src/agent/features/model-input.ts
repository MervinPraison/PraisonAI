/**
 * What `Agent({ llm })` / `Agent({ model })` may be: a model name, an
 * `LLMConfig` settings object, or a model object that answers by itself (an AI
 * SDK model, or any `LLMProvider`, such as `ScriptedModel`), alone or as the `model` of
 * the settings. Anything else is refused here: a
 * model object mistaken for settings meant the agent silently called the
 * default provider instead.
 */
import type { LLMConfig } from '../../llm';
import type { LLMProvider } from '../../llm/providers/types';
import { isAISDKModelObject, type AISDKModelObject, type ModelObjectSettings } from '../../llm/providers/ai-sdk/model-object-types';
import { warnUnknownFields } from '../../utils/parity-notice';

/** Settings for a model named in them, for a model object, or for the `model` beside `llm`. */
export type AgentModelSettings = Omit<LLMConfig, 'model'> & { model?: string | LLMProvider | AISDKModelObject };

/** Accepted by the `llm` and `model` options of an Agent. */
export type AgentModelInput = string | LLMConfig | AgentModelSettings | LLMProvider | AISDKModelObject;

export interface ResolvedModelInput {
  name?: string;
  config?: LLMConfig;
  provider?: LLMProvider;
  /** The model object that `provider` stands for, as it was given. */
  object?: LLMProvider | AISDKModelObject;
}

const LLM_CONFIG_KEYS: ReadonlyArray<string> = [
  'model', 'temperature', 'maxTokens', 'apiKey', 'baseURL', 'timeout', 'topP', 'n', 'presencePenalty',
  'frequencyPenalty', 'logitBias', 'responseFormat', 'seed', 'logprobs', 'topLogprobs', 'apiVersion',
  'stopPhrases', 'events', 'webSearch', 'webFetch', 'promptCaching', 'claudeMemory', 'failoverManager',
  'auth', 'maxIter', 'fallbackModels', 'api',
] satisfies Array<keyof LLMConfig>;

function isModelObject(value: object): value is LLMProvider {
  const candidate = value as Partial<LLMProvider>;
  return typeof candidate.generateText === 'function' && typeof candidate.streamText === 'function';
}

/** The field of `LLMConfig` that `key` stands for: itself, its Python spelling (`top_p`), or another name of the address. */
function fieldOf(key: string): string | undefined {
  const name = key.replace(/_([a-z])/g, (_, letter: string) => letter.toUpperCase());
  if (name === 'baseUrl' || name === 'apiBase') return 'baseURL';
  return LLM_CONFIG_KEYS.includes(name) ? name : undefined;
}

const warned = new Set<string>();

/** `value` when it holds settings, under the names of `LLMConfig`. Says which fields nothing reads. */
function toLLMConfig(option: string, value: object): LLMConfig | undefined {
  const { model } = value as { model?: unknown };
  if (model !== undefined && model !== null && typeof model !== 'string') return undefined;
  const keys = Object.keys(value);
  const known = keys.filter(fieldOf);
  if (keys.length === 0 ? Object.getPrototypeOf(value) !== Object.prototype : known.length === 0) return undefined;
  const settings = value as Record<string, unknown>;
  const unknown = keys.filter((key) => !fieldOf(key) && settings[key] !== undefined);
  if (unknown.length > 0 && !warned.has(unknown.join())) {
    warned.add(unknown.join()); // a server makes an Agent for every request
    warnUnknownFields(`Agent ${option}`, Object.fromEntries(unknown.map((key) => [key, true])), LLM_CONFIG_KEYS);
  }
  if (known.every((key) => key === fieldOf(key))) return value as LLMConfig;
  return Object.fromEntries(known.map((key) => [fieldOf(key)!, settings[fieldOf(key)!] ?? settings[key]])) as unknown as LLMConfig;
}

/** An AI SDK model object as an `LLMProvider`. Its code loads with the first call; `settings` is read for each. */
function fromAISDKModel(model: AISDKModelObject, settings?: ModelObjectSettings): LLMProvider {
  let loading: Promise<LLMProvider> | undefined;
  const load = () => loading ??= import('../../llm/providers/ai-sdk/model-object')
    .then(({ AISDKModelProvider }) => new AISDKModelProvider(model, settings));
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
  settings?: () => ModelObjectSettings
): ResolvedModelInput {
  if (value === undefined || value === null || value === '') return {};
  if (typeof value === 'string') return { name: value };
  if (typeof value === 'object') {
    if (isModelObject(value)) {
      const id = value.modelId || 'model';
      return { name: id.includes('/') ? id : `${value.providerId || 'custom'}/${id}`, provider: value, object: value };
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
      return { name: id.includes('/') ? id : `${vendor}/${id}`, provider: fromAISDKModel(value, settings?.()), object: value };
    }
    const { model } = value as { model?: unknown };
    if (typeof model === 'object' && model !== null) {
      const own = resolveModelInput(option, model, settings);
      if (own.object) return { ...own, config: toLLMConfig(option, { ...value, model: own.name }) };
    }
    const config = toLLMConfig(option, value);
    if (config) return { name: config.model || undefined, config };
  }
  throw new TypeError(
    `Agent ${option}: unsupported value. Pass a model name such as "gpt-6-luna" or "anthropic/claude-sonnet-5-5", ` +
    'an LLMConfig object ({ model, temperature, maxTokens, apiKey, baseURL }), an AI SDK model object such as ' +
    'openai("gpt-6-luna"), or a model object with generateText() and streamText() (an LLMProvider, such as ScriptedModel). ' +
    'Settings go beside the model object: { model: anthropic("claude-sonnet-5-5"), promptCaching: true }.'
  );
}
