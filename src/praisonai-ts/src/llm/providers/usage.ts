/** The token counts of every provider in one shape. */
import type { TokenUsage } from './types';

/**
 * `promptTokens` and `completionTokens` are everything that was read and written.
 * The parts are named only when the provider reports them.
 */
export function tokenUsage(
  promptTokens = 0,
  completionTokens = 0,
  { cachedTokens, cacheWriteTokens, reasoningTokens }: Partial<TokenUsage> = {},
  totalTokens = promptTokens + completionTokens
): TokenUsage {
  return {
    promptTokens,
    completionTokens,
    totalTokens,
    ...(cachedTokens ? { cachedTokens } : {}),
    ...(cacheWriteTokens ? { cacheWriteTokens } : {}),
    ...(reasoningTokens ? { reasoningTokens } : {}),
  };
}

export const openaiUsage = (usage: any): TokenUsage => tokenUsage(
  usage?.prompt_tokens ?? 0, usage?.completion_tokens ?? 0,
  {
    cachedTokens: usage?.prompt_tokens_details?.cached_tokens,
    cacheWriteTokens: usage?.prompt_tokens_details?.cache_write_tokens,
    reasoningTokens: usage?.completion_tokens_details?.reasoning_tokens,
  },
  usage?.total_tokens ?? 0
);

/** Claude counts what it read from its cache, and what it wrote there, apart from `input_tokens`. */
export const claudeUsage = (usage: any): TokenUsage => {
  const cachedTokens = usage?.cache_read_input_tokens ?? 0;
  const cacheWriteTokens = usage?.cache_creation_input_tokens ?? 0;
  return tokenUsage((usage?.input_tokens ?? 0) + cachedTokens + cacheWriteTokens, usage?.output_tokens ?? 0,
    { cachedTokens, cacheWriteTokens, reasoningTokens: usage?.output_tokens_details?.thinking_tokens });
};

/** Gemini counts its thoughts apart from the answer; they are billed as output. */
export const geminiUsage = (usage: any): TokenUsage => tokenUsage(
  usage?.promptTokenCount ?? 0, (usage?.candidatesTokenCount ?? 0) + (usage?.thoughtsTokenCount ?? 0),
  { cachedTokens: usage?.cachedContentTokenCount, reasoningTokens: usage?.thoughtsTokenCount },
  usage?.totalTokenCount ?? 0
);
