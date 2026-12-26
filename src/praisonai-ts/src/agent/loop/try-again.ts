/** What an agent does when a model request fails: `retry` first, then its `fallbackModels`. */
import { isTransientError, requestedDelayMs, wait } from '../../llm/retry';
import { Logger } from '../../utils/logger';
import { runWithFallback } from '../features/fallback-models';
import type { Agent } from '../simple';

/** The stream ended before the answer did. By its code: the error may come from the other copy (CommonJS or ES module) of the package. */
const isCutOff = (error: unknown) => codeOf(error) === 'INCOMPLETE';
const codeOf = (error: unknown) => (error as { code?: unknown } | undefined)?.code;

/**
 * `run` with the agent, again after each passing failure as `retry` says, and then with each of its
 * `fallbackModels` in the same way. `run` gets the agent to ask with: a stand-in for another model.
 */
export async function untilAnswered<A extends Agent, T>(
  agent: A, run: (agent: A) => Promise<T>, mayRepeat: () => boolean, signal?: AbortSignal,
): Promise<T> {
  const models = agent['_llmConfig']?.fallbackModels;
  const retrying = (current: A) => withRetry(current, () => run(current), mayRepeat, signal);
  return models?.length ? runWithFallback(agent, models, retrying, mayRepeat) : retrying(agent);
}

/** `run`, again after each passing failure as the agent's `retry` says, while `mayRepeat`. */
export async function withRetry<T>(agent: Agent, run: () => Promise<T>, mayRepeat: () => boolean, signal?: AbortSignal): Promise<T> {
  const config = agent['retryConfig'];
  if (!config) return run();
  for (let attempt = 0; ;) {
    try {
      return await run();
    } catch (error) {
      // A durable run ends when its journal cannot be written, whatever `shouldRetry` says: the next step would not be on the disk.
      if (codeOf(error) === 'JOURNAL_NOT_WRITTEN') throw error;
      const retryable = config.shouldRetry ? config.shouldRetry(error) : isTransientError(error) || isCutOff(error);
      if (!retryable || attempt >= config.maxRetries || !mayRepeat()) throw error;
      const delay = Math.min(config.baseDelay * 2 ** attempt, config.maxDelay);
      const jitter = delay * config.jitterRatio * Math.random();
      // Never sooner than the server asked, within `maxDelay` (as in Python).
      const asked = Math.min((requestedDelayMs(error) ?? 0) / 1000, config.maxDelay);
      attempt++;
      await Logger.warn(`Agent ${agent.name}: retrying after a transient error (attempt ${attempt}/${config.maxRetries})`);
      // Cancelled while waiting: the next try reports it without calling the model.
      await wait(Math.max(delay + jitter, asked) * 1000, signal);
    }
  }
}
