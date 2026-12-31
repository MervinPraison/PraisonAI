import type { ContextManager } from '../../context/manager';
import { supportsRunScope } from '../run-scope';
import type { Agent } from '../simple';
import { MESSAGE_CHARS, writeSummary } from './conversation-summary';
import type { Message } from './turn-transcript';

/**
 * What conversation-summary.ts does, for the shared context of a team: when a task's prompt and answer would fill it, `agent`
 * puts a summary in the place of the answers this run has so far, before the oldest are dropped.
 *
 * @param earlier - how many answers in `manager` belong to runs before this one.
 * @returns what to add for `answer`: a summary of it, when it is too long even alone.
 */
export async function summarizeAnswers(
  manager: ContextManager, earlier: number, prompt: string, answer: string, agent: Agent, signal?: AbortSignal,
): Promise<string> {
  const { usable, trigger } = manager.requestLimits();
  const tokens = (text: string) => manager.estimateTokens(text);
  const { usedTokens } = manager.getBudget();
  const next = tokens(prompt) + tokens(answer);
  if (usedTokens + next < usable * trigger || !supportsRunScope(agent)) return answer;
  const summarize = (messages: Message[], room: number) => writeSummary(
    messages, undefined, { room, length: Math.min(500, Math.floor(usable / 8)), tokens },
    (request) => agent['completeOnce']([{ role: 'user', content: request }], { signal }), signal,
  ).catch(() => undefined); // The task itself is done: a budget that is spent now must not make it fail.

  const items = manager.getAll();
  const answers = manager.getByRole('assistant');
  const old = items.slice(earlier > 0 ? items.indexOf(answers[earlier - 1]) + 1 : 0).filter(({ role }) => role !== 'system');
  const messages = old.filter(({ role }) => role === 'assistant')
    .map(({ role, content, metadata }) => ({ role, content, name: metadata?.agent }));
  const summary = messages.length > 0 ? await summarize(messages, usable) : undefined;
  // Another task that ended at the same time may have done it already.
  if (summary !== undefined && old.every(({ id }) => manager.remove(id))) {
    manager.add(`Summary of the answers so far:\n${summary}`, 'assistant', { priority: 0.9, metadata: { summary: true } });
  }
  if (manager.getBudget().usedTokens + next <= usable) return answer;
  // The model wrote this answer, so it can also read it, whatever the limit of the shared context is.
  const { getModelLimit } = await import('../../context/policy');
  const room = Math.max(usable, Math.min(getModelLimit(agent.getModel()), Math.ceil(tokens(answer) * 1.3) + 500));
  const parts = answer.match(new RegExp(`[^]{1,${MESSAGE_CHARS}}`, 'g')) ?? [];
  const short = await summarize(parts.map((content) => ({ role: 'assistant', content, name: agent.name })), room);
  return short === undefined ? answer : `Summary of a long answer:\n${short}`;
}
