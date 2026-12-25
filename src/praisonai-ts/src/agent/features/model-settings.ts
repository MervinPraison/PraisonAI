/**
 * The settings an Agent sends with every model request: `llm: { topP, seed, ... }`
 * and `reasoningEffort`. OpenAI-shaped requests get them as body fields
 * (`openaiSettings`); every other model gets them as options of its call.
 */
import type { LLMConfig } from '../../llm';
import type { LLMProvider, ModelSettings } from '../../llm/providers/types';
import { notYetHonoured } from '../../utils/parity-notice';

/** Settings of `LLMConfig` that `BaseLLM` acts on and an Agent does not. */
const LLM_CLASS_ONLY: Array<[keyof LLMConfig, string]> = [
  ['timeout', 'Pass an AbortSignal instead: agent.chat(prompt, undefined, AbortSignal.timeout(60_000)).'],
  ['apiVersion', 'Put it in the baseURL, or use the "azure/" models.'],
  ['auth', 'Use the `auth` option of the Agent.'],
  ['maxIter', 'Use the `maxIterations` option of the Agent.'],
  ['failoverManager', 'Use `fallbackModels`.'],
  ['events', 'Use the `hooks` option of the Agent, or agent.streamEvents().'],
  ['webSearch', 'Use the `web` option of the Agent.'],
  ['webFetch', 'Use the `web` option of the Agent.'],
  ['promptCaching', 'An Agent does not mark prompts for caching yet; the BaseLLM class does.'],
  ['claudeMemory', 'Use the `memory` option of the Agent, or the BaseLLM class.'],
];

/** Options often written on the Agent that belong to its model. */
export const MODEL_OPTIONS = ['maxTokens', 'topP', 'topK', 'seed', 'temperature', 'stopPhrases', 'frequencyPenalty', 'presencePenalty', 'fallbackModels', 'fallback', 'failover'];

/** Options of Python's Agent, or of older pages, that have another name here. */
export const OTHER_NAMES: Record<string, string> = {
  execution: 'Set `maxIterations`, `maxExecutionTime`, `maxBudget` and `retry` on the Agent itself.',
  caching: 'Use `cache: true`.',
  maxIter: 'Use `maxIterations`.',
  criteria: 'Use `guardrails: \'...\'` with the criteria as text.',
};
const EFFORTS = /^(off|none|minimal|low|medium|high|xhigh|max)$/;

/** Say which model settings the Agent cannot act on, and where they belong. */
export function checkModelSettings(llm: LLMConfig | undefined, config: object): void {
  for (const [name, instead] of LLM_CLASS_ONLY) {
    if (llm?.[name] !== undefined && llm[name] !== false) notYetHonoured('Agent', `llm.${name}`, instead);
  }
  for (const name of MODEL_OPTIONS) {
    if ((config as Record<string, unknown>)[name] === undefined) continue;
    const right = /^fall|^failover/.test(name) ? 'fallbackModels' : name;
    notYetHonoured('Agent', name, `Set it with the model: llm: { model: '...', ${right}: ... }.`);
  }
  for (const [name, instead] of Object.entries(OTHER_NAMES)) {
    if ((config as Record<string, unknown>)[name] !== undefined) notYetHonoured('Agent', name, instead);
  }
  const { reasoningEffort } = config as { reasoningEffort?: unknown };
  if (reasoningEffort !== undefined && !EFFORTS.test(String(reasoningEffort))) {
    notYetHonoured('Agent', 'reasoningEffort', `'${reasoningEffort}' is not one of off, minimal, low, medium, high, xhigh and max.`);
  }
}

export function modelSettingsOf(llm: LLMConfig | undefined, reasoningEffort: string | undefined, seed: number | undefined): ModelSettings {
  const { stopPhrases } = llm ?? {};
  const all: ModelSettings = {
    stop: typeof stopPhrases === 'string' ? [stopPhrases] : stopPhrases,
    topP: llm?.topP,
    frequencyPenalty: llm?.frequencyPenalty,
    presencePenalty: llm?.presencePenalty,
    seed: seed ?? llm?.seed,
    reasoningEffort,
  };
  return Object.fromEntries(Object.entries(all).filter(([, value]) => value !== undefined));
}

const MODEL_CALLS = new Set<string | symbol>(['generateText', 'streamText', 'generateObject']);

/** `provider` with `settings()` added to every call. Read for each, as a seed can differ per call. */
export function withModelSettings(provider: LLMProvider, settings: () => ModelSettings): LLMProvider {
  return new Proxy(provider, {
    get(target, prop) {
      const value = Reflect.get(target, prop);
      if (typeof value !== 'function' || prop === 'constructor') return value;
      if (!MODEL_CALLS.has(prop)) return value.bind(target);
      return (options: object) => value.call(target, { ...settings(), ...options });
    },
  });
}
