/** The settings of an Agent's model as fields of a Chat Completions request. */
import type { LLMConfig } from './index';
import type { ModelSettings } from './providers/types';
import { hasNoEffect, notYetHonoured } from '../utils/parity-notice';

const REASONING_FAMILY_RE = /^(gpt-5|gpt-6|o1|o3|o4)(?:$|[.-])/i;
const bare = (model: string): string => model.split('/').pop() ?? model;

/** Fields that only `LLMConfig` has. */
type OpenAIOnly = Pick<LLMConfig, 'n' | 'logitBias' | 'logprobs' | 'topLogprobs' | 'responseFormat'>;

/** Only the first GPT-5 has `minimal`, and few models can stop reasoning (Python: `_normalize_gpt6_reasoning_effort`). */
export function openaiEffort(model: string, effort: string | undefined): string | undefined {
  if (effort === 'off') return /^(gpt-6-(?:luna|sol)(?:$|-)|gpt-6\.1-terra$)/i.test(bare(model)) ? 'none' : undefined;
  return effort === 'minimal' && /^gpt-(5\.|6(?:$|[.-]))/i.test(bare(model)) ? 'low' : effort || undefined;
}

const LUNA_RE = /^gpt-6-luna(?:$|-)/i;

/** Whether a request keeps `model` from reasoning only because it has a `temperature`: see `openaiSamplingParams`. */
export const temperatureStopsReasoning = (model: string, temperature: number | undefined, hasTools: boolean): boolean =>
  temperature !== undefined && !hasTools && LUNA_RE.test(bare(model));

/** "Newer models reject an explicit `n`, even `n=1`" (OpenAI's reference). */
export const refusesN = (model: string): boolean => /^gpt-6(?:$|[.-])/i.test(bare(model));

/**
 * Whether OpenAI takes tools for `model` only through its Responses API: GPT-6
 * Astra, and every model from GPT-6.1 on. Their Chat Completions refuse tools
 * with any reasoning effort. Checked 25 December 2026 against
 * https://developers.openai.com/api/docs/guides/latest-model/gpt-6-astra and
 * the pages of the models. OpenAI does not say it for GPT-6.2 and 6.3, but they
 * refuse `none`, the only effort that Chat Completions takes with tools.
 */
export const toolsNeedResponses = (model: string): boolean => /^gpt-6(?:-astra|\.[1-9])(?:$|[.-])/i.test(bare(model));

/** Only what is set. What a reasoning model refuses is left out, and said once. */
export function openaiSettings(model: string, settings: ModelSettings & OpenAIOnly): Record<string, unknown> {
  let effort = openaiEffort(model, settings.reasoningEffort);
  // OpenAI and most other servers cache by themselves. Claude has to be asked, and this format has no field for it.
  if (settings.promptCaching && /claude/i.test(model)) {
    hasNoEffect('Agent', 'llm.promptCaching', 'It does not reach Claude through an OpenAI-compatible server.');
  }
  const sampling = { top_p: settings.topP, logprobs: settings.logprobs, top_logprobs: settings.topLogprobs };
  const steering = {
    frequency_penalty: settings.frequencyPenalty, presence_penalty: settings.presencePenalty, logit_bias: settings.logitBias,
  };
  const refused: Record<string, unknown> = {};
  if (REASONING_FAMILY_RE.test(bare(model))) {
    Object.assign(refused, steering, { stop: settings.stop }, refusesN(model) && { n: settings.n });
    const sampled = Object.values(sampling).some((value) => value !== undefined);
    // Luna takes these when it does not reason.
    if (sampled && !effort && LUNA_RE.test(bare(model))) effort = 'none';
    if (effort !== 'none') Object.assign(refused, sampling);
  }
  const fields: Record<string, unknown> = {
    reasoning_effort: effort, seed: settings.seed, stop: settings.stop, n: settings.n, response_format: settings.responseFormat,
    ...sampling, ...steering,
  };
  for (const name of Object.keys(fields)) {
    if (refused[name] !== undefined) {
      notYetHonoured('Agent', `llm.${name}`, `${model} is a reasoning model and refuses it, so it is not sent.`);
      delete fields[name];
    } else if (fields[name] === undefined) {
      delete fields[name];
    }
  }
  return fields;
}

/** `body` with `fields`, less what OpenAI itself would refuse in this request. */
export function withOpenAISettings(body: Record<string, any>, fields: Record<string, unknown>, isOpenAI: boolean): Record<string, any> {
  const { reasoning_effort: effort, ...rest } = fields;
  // OpenAI refuses this field on a request without tools.
  if (!body.tools?.length) delete rest.parallel_tool_calls;
  // The schema of a structured answer comes first.
  if (body.response_format) delete rest.response_format;
  const merged = { ...body, ...rest };
  if (effort === undefined) return merged;
  if (isOpenAI && /^(gpt-3|gpt-4|chatgpt-4)/i.test(String(body.model))) {
    notYetHonoured('Agent', 'reasoningEffort', `${body.model} has no reasoning to control.`);
  } else if (isOpenAI && body.reasoning_effort === 'none' && effort !== 'none') {
    // Set by the client: OpenAI takes tools, or a temperature, on this model only so.
    notYetHonoured('Agent', 'reasoningEffort', `OpenAI does not let ${body.model} reason in a chat request that has tools or a temperature.`);
  } else {
    merged.reasoning_effort = effort;
  }
  return merged;
}
