/**
 * An answer that the output token limit cut off, asked for further and put together.
 * Loaded by the first answer that is. Python parity: `praisonaiagents/llm/_continuation.py`.
 */
import { BudgetExceededError } from '../../tools/registry/types';
import { Logger } from '../../utils/logger';
import type { Agent } from '../simple';
import { withRetry } from './try-again';
import type { LoopMessage, ModelReply, ModelRequest } from './types';

/** Python `CONTINUE_PROMPT`. */
const CONTINUE_PROMPT = 'Your previous response was cut off by the output token limit. '
  + 'Continue exactly where you left off. Do not repeat anything you already wrote and do not add any preamble.';

/** Python `DEFAULT_MAX_CONTINUATIONS`. */
const DEFAULT_MAX_CONTINUATIONS = 3;

/**
 * `cut` with its rest: one reply, which may end with tool calls. `cut` answers `request`, and `ask` asks again.
 * When the rest cannot be had, what there is comes back, still cut off. Only a cancelled run and a
 * spent budget throw, with the text so far as `partialText`.
 */
export async function withRest(
  agent: Agent, setting: boolean | number, cut: ModelReply, request: ModelRequest, ask: (request: ModelRequest) => Promise<ModelReply>,
): Promise<ModelReply> {
  let left = setting === true ? DEFAULT_MAX_CONTINUATIONS : Math.floor(Number(setting)) || 0;
  // Claude refuses a message of white space only. The arguments of a call that was cut are for the tool round to refuse.
  const goesOn = ({ finishReason, text, toolCalls }: ModelReply) =>
    left > 0 && finishReason === 'length' && text.trim() && (request.wrapUp || !toolCalls?.length);
  if (!goesOn(cut)) return cut;
  void Logger.warn(`Agent ${agent.name}: the output token limit cut the answer off; asking for the rest (at most ${left} more requests). `
    + 'maxTokens limits each request. outputContinuation: false turns this off.');

  const messages: LoopMessage[] = [...request.messages];
  let whole = cut;
  for (let last = cut; goesOn(last); left--) {
    // The question comes last: Claude refuses a conversation that ends with white space of its own.
    messages.push({ role: 'assistant', content: last.text }, { role: 'user', content: CONTINUE_PROMPT });
    let shown = '';
    const onToken = request.onToken && ((token: string) => { shown += token; request.onToken!(token); });
    try {
      last = await withRetry(agent, () => ask({ ...request, messages: [...messages], onToken }), () => !shown, request.signal);
    } catch (error) {
      const text = whole.text + (shown || (error as { partialText?: string } | undefined)?.partialText || '');
      if (request.signal?.aborted || error instanceof BudgetExceededError) {
        if (error instanceof Error && Object.isExtensible(error)) Object.assign(error, { partialText: text });
        throw error;
      }
      void Logger.warn(`Agent ${agent.name}: the rest of the answer could not be had, so it stays cut off:`, error);
      return { ...whole, text };
    }
    whole = { ...last, text: whole.text + last.text };
  }
  return whole;
}
