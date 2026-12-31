/**
 * The summary that `context: 'summarize'` sends in the place of old turns
 * (Python: `Agent._create_llm_summarize_fn`, `LLMSummarizeOptimizer`).
 * Loaded when the first one is written.
 */
import { BudgetExceededError } from '../../tools/registry/types';
import { Logger } from '../../utils/logger';
import type { Message } from './turn-transcript';

/** One call of the agent's model. */
export type AskForSummary = (prompt: string) => Promise<string>;

export interface SummaryLimits {
  /** Tokens the model takes in one request, and what the summary should have. */
  room: number;
  length: number;
  tokens(text: string): number;
}

/** Python `_llm_summarize`: characters of one message that the model gets to read. */
export const MESSAGE_CHARS = 2000;

const clip = (text: string, chars: number): string => (text.length <= chars ? text : `${text.slice(0, chars)}...`);

function asText(messages: readonly Message[], chars: number): string {
  const lines: string[] = [];
  for (const { role, content, name, tool_calls: calls } of messages) {
    const text = Array.isArray(content) ? content.map((part) => part?.text ?? `[${part?.type ?? 'attachment'}]`).join(' ') : content;
    if (text) lines.push(`[${role}${name ? ` ${name}` : ''}]: ${clip(String(text), chars)}`);
    for (const call of (calls ?? []) as any[]) {
      lines.push(`[${role} called ${call?.function?.name}]: ${clip(String(call?.function?.arguments ?? ''), chars)}`);
    }
  }
  return lines.join('\n');
}

/** `earlier` extended by `messages`, or `undefined` when the model did not write a summary. */
export async function writeSummary(
  messages: readonly Message[], earlier: string | undefined, { room, length, tokens }: SummaryLimits, ask: AskForSummary,
  signal?: AbortSignal,
): Promise<string | undefined> {
  const task = 'Summarize the following conversation concisely, so that it can be continued from the summary alone. '
    + 'Preserve key facts, names, numbers, decisions, tool results and open requests. '
    + `Keep the summary under ${length} tokens and answer with the summary only.`
    + (earlier ? `\n\nSummary of what was said before, to be included in the new one:\n${earlier}` : '')
    + '\n\nConversation:\n';
  // All of it has to fit one request: long messages are cut first, then the oldest left out.
  const most = Math.max(0, room * 0.9 - tokens(task));
  let chars = MESSAGE_CHARS;
  let text = asText(messages, chars);
  while (tokens(text) > most && chars > 100) text = asText(messages, chars = Math.floor(chars / 2));
  const size = tokens(text);
  if (size > most) text = text.slice(Math.ceil(text.length * (1 - most / size)));

  try {
    if (!text) throw new Error('the context window is too small');
    const summary = (await ask(`${task}${text}\n\nSummary:`)).trim();
    if (!summary) throw new Error('the model wrote nothing');
    // A model that does not keep to the length must not fill the window.
    return clip(summary, Math.floor(summary.length * Math.min(1, (length * 2) / tokens(summary))));
  } catch (error) {
    const spent = error instanceof BudgetExceededError;
    // The summary is not a part of the answer.
    if (spent) delete (error as { partialText?: string }).partialText;
    if (spent || signal?.aborted) throw error;
    void Logger.warnAlways(`The older part of the conversation could not be summarized, so it is left out: ${(error as Error)?.message ?? error}`);
    return undefined;
  }
}

/** For 1.13.0's deep imports. */
export const summarizeAnswers: typeof import('./team-summary').summarizeAnswers = async (...args) =>
  (await import('./team-summary')).summarizeAnswers(...args);
