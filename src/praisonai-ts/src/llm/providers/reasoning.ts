/**
 * What a model can take, by its name, and `reasoningEffort` in the words of Claude, Gemini and AI SDK models (Python:
 * `thinking/effort.py`). OpenAI's own field is set in `agent/features/model-settings.ts`.
 */
import { hasNoEffect, notYetHonoured } from '../../utils/parity-notice';
import { openaiEffort } from '../openai-settings';
import type { GenerateTextOptions } from './types';

/** Tokens a model may think, for the models that take a number. The same as in Python. */
const BUDGETS: Record<string, number> = { minimal: 2000, low: 4000, medium: 8000, high: 16000, xhigh: 24000, max: 32000 };
/** Room for the answer after the thinking, when the caller sets no limit. */
const ANSWER_TOKENS = 4096;

const isOff = (effort: string): boolean => effort === 'off' || effort === 'none';

/** Major and minor version of a Claude model id; a date after them is not a version. */
const CLAUDE_VERSION_RE = /claude-(?:[a-z]+-)?(\d+)(?:[.-](\d{1,2})(?!\d))?/i;

/** `[4, 7]` for `claude-opus-4-7`; undefined for a name without a version. */
export function claudeVersion(model: string): [major: number, minor: number] | undefined {
  const [, major, minor = '0'] = CLAUDE_VERSION_RE.exec(model) ?? [];
  return major === undefined ? undefined : [Number(major), Number(minor)];
}

/**
 * Claude models from 4.7 on, of every family (e.g. `claude-opus-4-8`,
 * `claude-haiku-5-5`), reject sampling parameters (`temperature`, `top_p`, `top_k`).
 */
export function anthropicRejectsSamplingParams(model: string): boolean {
  const [major, minor] = claudeVersion(model) ?? [0, 0];
  return major > 4 || (major === 4 && minor >= 7);
}

/**
 * Claude 5.1 and later refuse a request that forces a tool call; Haiku takes it. See
 * https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools#forcing-tool-use
 */
function anthropicRejectsForcedTools(model: string): boolean {
  const [major, minor] = claudeVersion(model) ?? [0, 0];
  return !/haiku/i.test(model) && (major > 5 || (major === 5 && minor >= 1));
}

/** Whether `model` refuses its own thinking when something before it has changed: see `thinking-prefix.ts`. */
export function claudeChecksThinking(model: string): boolean {
  // An unknown name is taken for a new model.
  const [major, minor] = claudeVersion(model) ?? [Infinity, 0];
  return major > 5 || (major === 5 && minor >= 1);
}

/** What to tell such a model instead, with the instructions; '' where a call can be forced, or none is. */
export function forcedToolText(model: string, choice: GenerateTextOptions['toolChoice']): string {
  if (!choice || choice === 'auto' || choice === 'none' || !anthropicRejectsForcedTools(model)) return '';
  return `Call ${typeof choice === 'object' ? `the \`${choice.function.name}\` tool` : 'at least one of your tools'} before you answer.`;
}

export interface ClaudeReasoning {
  thinking?: { type: 'adaptive' } | { type: 'disabled' } | { type: 'enabled'; budget_tokens: number };
  effort?: string;
  /** The answer's token limit with room to think. Unset: leave the limit as it is. */
  maxTokens?: number;
}

/**
 * Claude from 4.6 on takes an effort; earlier ones take a number of tokens to think.
 * See https://platform.claude.com/docs/en/build-with-claude/effort
 *
 * @param given - The caller's own token limit. Thinking counts toward it.
 * @param plain - This request cannot carry `thinking`: it forces a tool call, or
 *   continues a tool round whose thinking is not at hand.
 */
export function claudeReasoning(model: string, effort: string | undefined, given?: number, plain = false): ClaudeReasoning {
  // An unknown name is taken for a new model.
  const [major, minor] = claudeVersion(model) ?? [Infinity, 0];
  const room = (level: string) => (given === undefined ? { maxTokens: BUDGETS[level] + ANSWER_TOKENS } : {});
  // Claude 5 thinks unasked, at `high` or `medium`.
  if (!effort) return claudeVersion(model) && major >= 5 ? room('high') : {};
  if (isOff(effort)) {
    if (major < 5) return {}; // does not think unless asked
    const canStop = !/fable|mythos/i.test(model) && ((major === 5 && minor === 0) || /haiku/i.test(model));
    return canStop ? { thinking: { type: 'disabled' } } : { effort: 'low', ...room('low') };
  }
  const budget = BUDGETS[effort];
  if (!budget) return {};

  if (major > 4 || (major === 4 && minor >= 6)) {
    const level = effort === 'minimal' ? 'low' : effort === 'xhigh' && major === 4 && minor === 6 ? 'high' : effort;
    return {
      ...(major === 4 && !plain ? { thinking: { type: 'adaptive' as const } } : {}),
      effort: level,
      ...room(effort),
    };
  }
  if (major < 3 || (major === 3 && minor < 7)) {
    notYetHonoured('Agent', 'reasoningEffort', `${model} has no reasoning to control.`);
    return {};
  }
  if (plain) return {};
  // These models write 32,000 tokens at most, and think with 1,024 at least.
  const maxTokens = given ?? Math.min(budget + ANSWER_TOKENS, 32000);
  const tokens = Math.min(budget, given === undefined ? maxTokens - ANSWER_TOKENS : Math.max(Math.floor(given / 2), given - ANSWER_TOKENS));
  if (tokens < 1024) {
    notYetHonoured('Agent', 'reasoningEffort', `${model} needs a maxTokens of at least 2048 to reason.`);
    return {};
  }
  return { thinking: { type: 'enabled', budget_tokens: tokens }, maxTokens };
}

/** Gemini 3 and later take a level; Gemini 2.5 takes a number of tokens. */
export function geminiThinking(model: string, effort: string | undefined): { thinkingLevel: string } | { thinkingBudget: number } | undefined {
  if (!effort || !(isOff(effort) || BUDGETS[effort])) return undefined;
  const [, major = '3', minor = '9'] = /gemini-(\d+)(?:\.(\d+))?/i.exec(model) ?? [];
  const flash = /flash/i.test(model);
  if (Number(major) >= 3) {
    // It always thinks a little. From 3.7 on, Flash has no `minimal` either.
    if (isOff(effort) || effort === 'minimal') return { thinkingLevel: /gemini-3(?:\.[0-6])?-flash/i.test(model) ? 'minimal' : 'low' };
    if (effort === 'medium' && !flash && /gemini-3(?!\.)/i.test(model)) return { thinkingLevel: 'high' };
    return { thinkingLevel: effort === 'low' || effort === 'medium' ? effort : 'high' };
  }
  if (Number(major) < 2 || minor !== '5') {
    if (!isOff(effort)) notYetHonoured('Agent', 'reasoningEffort', `${model} has no reasoning to control.`);
    return undefined;
  }
  if (isOff(effort)) return { thinkingBudget: flash ? 0 : 128 };
  return { thinkingBudget: Math.min(BUDGETS[effort], flash ? 24576 : 32000) };
}

/** The same for a model of the AI SDK, as its `providerOptions`. */
export function aiSdkReasoning(
  provider: string, model: string, effort: string | undefined, given?: number, plain = false
): { providerOptions?: Record<string, Record<string, unknown>>; maxTokens?: number; thinks?: boolean } {
  if (!effort) return {};
  const vendor = provider.split('.')[0];
  if (/bedrock/i.test(vendor)) {
    notYetHonoured('Agent', 'reasoningEffort', 'It does not reach models on Amazon Bedrock yet.');
    return {};
  }
  if (/claude/i.test(model) && /anthropic|vertex/i.test(provider)) {
    const { thinking, effort: level, maxTokens } = claudeReasoning(model, effort, given, plain);
    if (!thinking && !level) return {};
    const said = thinking?.type === 'enabled' ? { type: 'enabled', budgetTokens: thinking.budget_tokens } : thinking;
    return {
      providerOptions: { anthropic: { ...(said ? { thinking: said } : {}), ...(level ? { effort: level } : {}) } },
      // The AI SDK adds the thinking to the token limit itself.
      maxTokens: maxTokens !== undefined && thinking?.type === 'enabled' ? maxTokens - thinking.budget_tokens : maxTokens,
      thinks: Boolean(thinking && thinking.type !== 'disabled'),
    };
  }
  if (/gemini/i.test(model) && /google|vertex/i.test(provider)) {
    const thinkingConfig = geminiThinking(model, effort);
    return thinkingConfig ? { providerOptions: { google: { thinkingConfig }, vertex: { thinkingConfig } } } : {};
  }
  const isOpenAI = /^(openai|azure)$/.test(vendor);
  const level = isOpenAI ? openaiEffort(model, effort) : effort === 'off' ? undefined : effort;
  if (!level) return {};
  // Packages for OpenAI-compatible servers read a common name too.
  const options = { reasoningEffort: level };
  return { providerOptions: { [vendor]: options, [isOpenAI ? 'openai' : 'openaiCompatible']: options } };
}

/** Where the mark for the cache goes: on the call, and the server picks the place, or on the messages up to which it is to keep. */
export interface CacheMarks {
  onCall?: { anthropic: { cacheControl: { type: 'ephemeral' } } };
  onMessages?: Record<string, object>;
}

/** `promptCaching` for a model of the AI SDK. OpenAI, Gemini and most others cache by themselves. */
export function aiSdkCaching(provider: string, model: string): CacheMarks | undefined {
  if (!/claude/i.test(model)) return undefined;
  const anthropic = { cacheControl: { type: 'ephemeral' as const } };
  // Bedrock's own format, and Claude's for the package's second client. Each ignores the other.
  if (/bedrock/i.test(provider)) return { onMessages: { bedrock: { cachePoint: { type: 'default' } }, anthropic } };
  if (/anthropic|vertex/i.test(provider)) return { onCall: { anthropic } };
  hasNoEffect('Agent', 'llm.promptCaching', `It does not reach Claude through ${provider}: mark the prompts there yourself.`);
  return undefined;
}
