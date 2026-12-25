/**
 * The independent judge of a goal-gated run: it sees the goal, its definition
 * of done and the end of the latest answer, never the conversation.
 *
 * Python parity: praisonaiagents/goal/judge.py. A judge that fails or answers
 * nonsense means "continue"; the caller limits how often.
 */
import { Logger } from '../utils/logger';
import type { GoalState } from './models';

export type GoalVerdict = 'done' | 'continue';

export interface GoalJudgement {
  verdict: GoalVerdict;
  reason: string;
  /** The judge answered, but not with a verdict. */
  unparseable?: boolean;
}

/** Python `_tail(limit=4000)`. */
const TAIL = 4000;

export function buildGoalJudgePrompt(state: GoalState, output: string, checks = ''): string {
  const { criteria } = state;
  const lines = [
    'You are an independent completion judge for an autonomous agent.',
    "Decide whether the agent's GOAL has been ACHIEVED based on the evidence in the agent output below.",
    '',
    `GOAL: ${state.goal}`,
  ];
  if (criteria?.outcome) lines.push(`DEFINITION OF DONE: ${criteria.outcome}`);
  if (criteria?.verification) {
    lines.push(`VERIFICATION (mark done ONLY with concrete evidence meeting this bar): ${criteria.verification}`);
  }
  if (criteria?.constraints.length) {
    lines.push(
      'CONSTRAINTS (must NOT be violated):',
      ...criteria.constraints.map((constraint) => `  - ${constraint}`),
      "If ANY constraint is violated, you MUST answer 'continue'.",
    );
  }
  if (checks) {
    lines.push('', 'EXECUTABLE VERIFICATION RESULTS (authoritative; prefer this over prose claims):', checks);
  }
  lines.push(
    '',
    'AGENT OUTPUT (most recent):',
    output.slice(-TAIL),
    '',
    "Do NOT accept mere claims of completion (e.g. the word 'done') as evidence. Require concrete evidence that the goal is actually met.",
    'Respond with ONLY a JSON object, no prose, in this exact form:',
    '{"verdict": "done" | "continue", "reason": "<one sentence>"}',
  );
  return lines.join('\n');
}

/** The top-level `{...}` blocks of a text; braces inside JSON strings do not count. */
function* jsonObjects(text: string): Generator<string> {
  let depth = 0;
  let start = 0;
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const char = text[i];
    if (quoted) {
      if (char === '\\') i++;
      else if (char === '"') quoted = false;
    } else if (char === '"') quoted = depth > 0;
    else if (char === '{') {
      if (depth++ === 0) start = i;
    } else if (char === '}' && depth > 0 && --depth === 0) yield text.slice(start, i + 1);
  }
}

/** The first valid verdict in a judge's answer. `{"done": true}` is understood as well. */
export function parseGoalVerdict(text: string): GoalJudgement | undefined {
  for (const candidate of jsonObjects(text)) {
    let data: Record<string, unknown>;
    try {
      data = JSON.parse(candidate);
    } catch {
      continue;
    }
    const said = String(data.verdict ?? data.done ?? '').trim().toLowerCase();
    const reason = String(data.reason ?? '').trim();
    if (said === 'done' || (!('verdict' in data) && /^(true|yes|1)$/.test(said))) return { verdict: 'done', reason };
    if (said === 'continue' || (!('verdict' in data) && /^(false|no|0)$/.test(said))) return { verdict: 'continue', reason };
  }
  return undefined;
}

/** Judge the latest answer against the goal. Rejects only when `signal` aborts. */
export async function judgeGoal(
  state: GoalState,
  output: string,
  ask: (prompt: string) => Promise<string>,
  { checks, signal }: { checks?: string; signal?: AbortSignal } = {},
): Promise<GoalJudgement> {
  let answer: string;
  try {
    answer = await ask(buildGoalJudgePrompt(state, output, checks));
  } catch (error) {
    if (signal?.aborted) throw error;
    await Logger.warnAlways(`Goal judge unavailable: ${error instanceof Error ? error.message : String(error)}`);
    return { verdict: 'continue', reason: 'judge unavailable' };
  }
  const judgement = parseGoalVerdict(answer);
  if (judgement) return judgement;
  await Logger.warn('The goal judge gave no verdict');
  return { verdict: 'continue', reason: 'judge response unparseable', unparseable: true };
}
