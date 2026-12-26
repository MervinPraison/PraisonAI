import { LLMError } from '../errors-base';
import { refusedError, tokenLimitError } from '../llm/answer-outcome';
import type { StopReason } from './simple';

/**
 * The stop reason for a turn whose last model call ended with `finishReason`.
 * Throws when there is no text to return and the model did not stop by itself,
 * so an empty answer always says why.
 */
export function stopReasonFor(finishReason: string | undefined, text: string): StopReason {
  if (finishReason === 'length') {
    if (!text) throw tokenLimitError();
    return 'length_truncated';
  }
  if (finishReason === 'content_filter') {
    if (!text) throw refusedError();
    return 'content_filtered';
  }
  if (finishReason === 'error') {
    if (!text) throw new LLMError('The model stopped with an error before answering.');
    return 'error';
  }
  return 'completed';
}
