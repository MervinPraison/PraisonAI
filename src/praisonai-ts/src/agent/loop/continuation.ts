/**
 * An answer that the output token limit cut off, asked for further and put together.
 * Loaded by the first answer that is. Python parity: `praisonaiagents/llm/_continuation.py`.
 */
import { parseModelString } from '../../llm/model-string';
import { BudgetExceededError } from '../../tools/registry/types';
import { Logger } from '../../utils/logger';
import { BudgetEstimateExceededError } from '../features/budget';
import type { Agent } from '../simple';
import type { PreparedTurn } from './prepare';
import { withRetry } from './try-again';
import type { LoopMessage, ModelReply, ModelRequest } from './types';

/** Python `CONTINUE_PROMPT`. */
const CONTINUE_PROMPT = 'Your previous response was cut off by the output token limit. '
  + 'Continue exactly where you left off. Do not repeat anything you already wrote and do not add any preamble.';

/** Python `DEFAULT_MAX_CONTINUATIONS`. */
const DEFAULT_MAX_CONTINUATIONS = 3;

/**
 * `cut` with its rest: one reply, which may end with tool calls. `cut` answers `request`, and `ask` asks again.
 * When the rest cannot be had, or the budget has no room for it, what there is comes back, still cut
 * off, with a note on `turn`. Only a cancelled run and a spent budget throw, with the text so far as `partialText`.
 */
export async function withRest(
  agent: Agent, turn: Pick<PreparedTurn, 'transcript' | 'restMissing'>, cut: ModelReply, request: ModelRequest, ask: (request: ModelRequest) => Promise<ModelReply>,
): Promise<ModelReply> {
  const setting = agent['outputContinuation'];
  let left = setting === true ? DEFAULT_MAX_CONTINUATIONS : Math.floor(Number(setting)) || 0;
  // Claude refuses a message of white space only. The arguments of a call that was cut are for the tool round to refuse.
  const goesOn = ({ finishReason, text, toolCalls }: ModelReply) =>
    left > 0 && finishReason === 'length' && text.trim() && (request.wrapUp || !toolCalls?.length);
  if (!goesOn(cut)) return cut;
  void Logger.warn(`Agent ${agent.name}: the output token limit cut the answer off; asking for the rest (at most ${left} more requests). `
    + 'maxTokens limits each request. outputContinuation: false turns this off.');

  const { transcript } = turn;
  const budget = agent['_budget'];
  const messages: LoopMessage[] = [...request.messages];
  let whole = cut;
  for (let last = cut; goesOn(last); left--) {
    // The question comes last: Claude refuses a conversation that ends with white space of its own.
    messages.push({ role: 'assistant', content: last.text }, { role: 'user', content: CONTINUE_PROMPT });
    const seen = transcript.shownText.length;
    try {
      const askOn = async () => {
        // Before each try: one that broke off is paid for too.
        budget.ensureAffordable(parseModelString(agent['llm']).modelId, messages, agent['defaultMaxTokens']);
        return ask({ ...request, messages: [...messages] });
      };
      last = await withRetry(agent, askOn, () => transcript.shownText.length === seen, request.signal);
    } catch (error) {
      const text = whole.text + (transcript.shownText.slice(seen) || (error as { partialText?: string } | undefined)?.partialText || '');
      // An estimate may preclude only the extra request. An exhausted budget ends the turn.
      const stoppedByBudget = error instanceof BudgetExceededError &&
        (budget.totalCost >= budget.maxBudget || !(error instanceof BudgetEstimateExceededError));
      if (request.signal?.aborted || stoppedByBudget) {
        if (error instanceof Error && Object.isExtensible(error)) Object.assign(error, { partialText: text });
        throw error;
      }
      void Logger.warn(`Agent ${agent.name}: the rest of the answer could not be had, so it stays cut off:`, error);
      turn.restMissing = true;
      return { ...whole, text };
    }
    whole = { ...last, text: whole.text + last.text };
  }
  return whole;
}
