/**
 * An autonomous run that ends when a judge finds its goal met.
 *
 * Python parity: praisonaiagents/goal/loop.py (`GoalLoopMixin.run_goal`).
 * Loaded by `agent.runGoal()` only.
 */
import {
  describeChecks, runAutonomousLoop, turnLimit,
  type AutonomyResult, type GoalGate, type RunAutonomousOptions, type RunHost, type RunInternals,
} from '../agent/autonomous-run';
import type { DbAdapter } from '../db/types';
import { Logger } from '../utils/logger';
import { judgeGoal } from './judge';
import { GoalCriteria, GoalState, type GoalCriteriaOptions } from './models';

/** Python `_MAX_CONSECUTIVE_PARSE_FAILURES`. */
const MAX_UNPARSEABLE = 3;

export interface RunGoalOptions extends RunAutonomousOptions {
  /** What "done" means, how to check it, and what must never happen. */
  criteria?: GoalCriteria | GoalCriteriaOptions;
  /** Judged turns before the run pauses with `budget_paused` (default 20). Turns of a resumed run count as well. */
  maxTurns?: number;
  /** Model of the judge. Default: the model of the agent. */
  judgeModel?: string;
  /** Go on with a paused run for the same goal (default true). */
  resume?: boolean;
}

/** Where the state of a goal is kept between runs. */
export interface GoalStore {
  load(): Promise<GoalState | null>;
  save(state: GoalState): Promise<void>;
}

/** The state in the metadata of a saved session, as Python keeps it (`goal_state`). */
export function sessionGoalStore(db: DbAdapter, sessionId: string): GoalStore {
  return {
    async load() {
      const saved = (await db.getSession(sessionId))?.metadata?.goal_state;
      return saved ? GoalState.fromDict(saved as Record<string, unknown>) : null;
    },
    async save(state) {
      const session = await db.getSession(sessionId);
      const metadata = { ...session?.metadata, goal_state: state.toDict() };
      const updatedAt = Date.now();
      if (session) await db.updateSession(sessionId, { metadata, updatedAt });
      else await db.createSession({ id: sessionId, createdAt: updatedAt, updatedAt, metadata });
    },
  };
}

/** For an agent without a database: the state lasts as long as the agent. */
export function memoryGoalStore(): GoalStore {
  let kept: Record<string, unknown> | undefined;
  return {
    load: async () => (kept ? GoalState.fromDict(kept) : null),
    save: async (state) => { kept = state.toDict(); },
  };
}

/** Python `_goal_continuation_prompt`: complete by itself, for a run that forgets its conversation. */
function continuationPrompt(state: GoalState): string {
  const { criteria } = state;
  return [
    'The goal is not complete yet. Keep working with your tools until the acceptance criteria are met.',
    `GOAL: ${state.goal}`,
    ...(criteria?.outcome ? [`DEFINITION OF DONE: ${criteria.outcome}`] : []),
    ...(criteria?.verification ? [`VERIFICATION: ${criteria.verification}`] : []),
    ...(criteria?.constraints.length ? [`CONSTRAINTS (never violate): ${criteria.constraints.join('; ')}`] : []),
    `Reason it is not done yet: ${state.lastReason || 'the goal is not yet met'}`,
  ].join('\n');
}

export async function runGoalLoop(
  host: RunHost,
  task: string,
  goal: string,
  options: RunGoalOptions = {},
  internals: RunInternals & { store?: GoalStore } = {},
): Promise<AutonomyResult> {
  const { criteria, maxTurns = 20, judgeModel, resume = true, ...run } = options;
  turnLimit(maxTurns, 'maxTurns');
  const { store } = internals;
  const keep = async (state: GoalState) => {
    try {
      await store?.save(state);
    } catch (error) {
      await Logger.warnAlways(`Agent ${host.name}: the state of the goal could not be saved:`, error);
    }
  };

  let state = resume ? await store?.load().catch(() => null) : null;
  if (state && state.goal === goal && state.status !== 'done') {
    state.status = 'active';
    state.maxTurns = maxTurns;
    state.consecutiveParseFailures = 0;
  } else {
    state = new GoalState({ goal, maxTurns });
  }
  if (criteria) state.criteria = criteria instanceof GoalCriteria ? criteria : new GoalCriteria(criteria);
  const current = state;
  // A run that is killed leaves an `active` state behind, which is resumed like a paused one.
  await keep(current);

  const gate: GoalGate = async (response, checks, signal) => {
    current.turnsUsed++;
    const report = describeChecks(checks);
    const failed = checks.filter((check) => check.blocking && !check.success);
    // Checks that fail settle it: no judge is asked.
    const { verdict, reason, unparseable } = failed.length
      ? { verdict: 'continue' as const, reason: `verification gate failed:\n${describeChecks(failed)}`, unparseable: false }
      : await judgeGoal(current, response, (prompt) => host.ask(prompt, { model: judgeModel, temperature: 0, signal }), { checks: report, signal });
    current.lastVerdict = verdict;
    current.lastReason = reason;
    current.consecutiveParseFailures = unparseable ? current.consecutiveParseFailures + 1 : 0;

    const wedged = current.consecutiveParseFailures >= MAX_UNPARSEABLE;
    const outcome = verdict === 'done' ? 'done' : wedged || current.turnsUsed >= maxTurns ? 'paused' : 'continue';
    if (outcome !== 'continue') current.status = outcome;
    await keep(current);
    return { outcome, reason: wedged ? 'judge repeatedly unparseable' : reason, prompt: continuationPrompt(current) };
  };

  try {
    return await runAutonomousLoop(host, task, { ...run, maxIterations: run.maxIterations ?? maxTurns }, { ...internals, goal: gate });
  } finally {
    // Stopped by something else (turns, time, money, an error, a cancel): it can go on later.
    if (current.status === 'active') {
      current.status = 'paused';
      await keep(current);
    }
  }
}
