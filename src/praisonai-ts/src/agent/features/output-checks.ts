/** `rules` and `guardrails` on the answer of an Agent. Loaded by the first answer that has to pass one. */
import { GuardrailRetry, type Guardrail, type GuardrailContext } from '../../guardrails';
import { cancelledOr } from '../../llm/answer-outcome';
import type { RulesManager } from '../../memory/rules-manager';
import { Logger } from '../../utils/logger';

/** The answer as the rules leave it. Throws when one of them blocks it. */
export function applyRules(rules: RulesManager, response: string, agentName: string, sessionId: string): string {
  const evaluation = rules.evaluate(response, { source: 'agent', agentId: agentName, sessionId });
  if (evaluation.passed) return evaluation.content;
  const reason = evaluation.blocked[0]?.message ?? evaluation.blocked[0]?.ruleId;
  throw new Error(`Agent ${agentName}: response blocked by rules${reason ? `: ${reason}` : ''}`);
}

/**
 * The answer as the guardrails leave it, each seeing what the one before made of
 * it. One that blocks throws a `GuardrailRetry`, as a check may do itself: the
 * model is told the reason and answers again while there are retries left.
 */
export async function applyGuardrails(guardrails: readonly Guardrail[], response: string, context: GuardrailContext): Promise<string> {
  let current = response;
  for (const guardrail of guardrails) {
    const result = await guardrail.run(current, context);
    // What a check says that was cut short is no verdict.
    if (context.signal?.aborted) throw cancelledOr(undefined, context.signal, response);
    const changed = typeof result.modifiedContent === 'string' ? result.modifiedContent : undefined;
    if (result.status !== 'failed') {
      current = changed ?? current;
    } else if (guardrail.onFail === 'block') {
      throw new GuardrailRetry(result.message ?? '', guardrail.name);
    } else if (guardrail.onFail === 'modify' && changed !== undefined) {
      current = changed;
    } else {
      await Logger.warn(`Guardrail "${guardrail.name}" flagged the response`, result.message);
    }
  }
  return current;
}
