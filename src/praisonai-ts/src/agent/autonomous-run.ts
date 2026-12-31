/**
 * Work on one task over several turns until it is done.
 *
 * Python parity: `Agent.run_autonomous_async` (agent/agent.py) and
 * `AutonomyResult` (agent/autonomy.py). Loaded only by a run that needs it:
 * `agent.runAutonomous()`, `agent.runGoal()`, `agent.start()` with an iterative
 * `autonomy`, and the last stage of `EscalationPipeline`.
 *
 * Every run has a limit of turns and ends when its signal aborts.
 */
import { DoomLoopTracker, type AutonomyConfig, type VerificationHook, type VerificationResult } from './features/autonomy';
import type { AgentCostSummary } from './features/budget';
import { ranOutOfTime } from './features/turn-end';
import type { RunStep } from './run-scope';
import { isSuspended } from './run-suspended';
import { throwIfCancelled, untilAborted } from './cancelled';
import { EscalationTrigger } from '../escalation/triggers';
import { BudgetExceededError } from '../tools/registry/types';
import { linkAbortSignal } from '../utils/abort-link';
import { Logger } from '../utils/logger';
import { timerDelay } from '../utils/timers';

/** What a run of several turns needs from its agent. */
export interface RunHost {
  readonly name: string;
  readonly instructions: string;
  /** The agent's own signal, for a run without one. */
  readonly signal?: AbortSignal;
  /** One turn of the agent's conversation. */
  turn(prompt: string, step: RunStep, signal: AbortSignal | undefined): Promise<string>;
  /** One question outside the conversation, with the credentials of the agent. */
  ask(prompt: string, options: { model?: string; temperature?: number; signal?: AbortSignal }): Promise<string>;
  usage(): AgentCostSummary;
  /** Forget the conversation; what is saved in a database stays. */
  forget(): Promise<void>;
}

/** Why a run ended. `goal_met` and `budget_paused` come from `runGoal()` only. */
export type AutonomyCompletionReason =
  | 'goal' | 'tool_completion' | 'promise' | 'no_tool_calls' | 'goal_met'
  | 'max_iterations' | 'timeout' | 'budget_exhausted' | 'budget_paused'
  | 'doom_loop' | 'needs_help' | 'cancelled' | 'error';

export type AutonomyStageName = 'direct' | 'heuristic' | 'planned' | 'autonomous';

export interface AutonomyAction {
  iteration: number;
  /** The first 500 characters of the answer. */
  response: string;
  toolCalls: number;
}

/** How an autonomous run ended (Python `AutonomyResult`). As a string it is the `output`. */
export class AutonomyResult {
  success = false;
  /** The answer, or what stopped the run. */
  output = '';
  completionReason: AutonomyCompletionReason = 'goal';
  iterations = 0;
  stage: AutonomyStageName = 'direct';
  actions: AutonomyAction[] = [];
  durationSeconds = 0;
  error?: string;
  startedAt = '';
  /** Spending of a `budget_exhausted` run, the last verdict of a goal, failed checks. */
  metadata?: Record<string, unknown>;

  constructor(fields: Partial<Omit<AutonomyResult, 'toString'>> = {}) {
    Object.assign(this, fields);
  }

  toString(): string {
    return this.output;
  }
}

export interface RunAutonomousOptions {
  /** Most turns. Default: `autonomy.maxIterations` (20). */
  maxIterations?: number;
  /** The run ends with `timeout` after this many seconds, also in the middle of a turn. */
  timeoutSeconds?: number;
  /** The run is done only once an answer contains `<promise>TEXT</promise>`. */
  completionPromise?: string;
  /** Forget the conversation after every turn. */
  clearContext?: boolean;
  /** Cancels the run: the promise rejects, and `agent.lastAutonomyResult` says how far it got. */
  signal?: AbortSignal;
}

/** Decides after each turn whether a goal is met (`goal/loop.ts`). */
export type GoalGate = (
  response: string,
  checks: CheckedHook[],
  signal: AbortSignal,
) => Promise<{ outcome: 'done' | 'paused' | 'continue'; reason: string; prompt: string }>;

/** For callers inside the SDK. */
export interface RunInternals {
  config?: Partial<AutonomyConfig>;
  goal?: GoalGate;
  /** Where the run starts, instead of what the prompt suggests. */
  stage?: AutonomyStageName;
  /** The same answer over and over, without a tool call or an error in it, is the final answer and not a loop. */
  repeatedAnswerIsFinal?: boolean;
  /** Reject when a turn fails, instead of returning an `error` result. */
  throwErrors?: boolean;
  /** Told how the run ended, in every case. */
  onEnd?: (result: AutonomyResult) => void;
}

const STAGES: readonly AutonomyStageName[] = ['direct', 'heuristic', 'planned', 'autonomous'];

// ------------------------------------------------------------------ completion

/** Python `_COMPLETION_PATTERNS`: what a finished answer says, and whether a "not" before it counts. */
const COMPLETION: ReadonlyArray<[pattern: RegExp, negatable: boolean]> = [
  [/\btask\s+completed?\b/, false],
  [/\btask\s+(?:is|was|has\s+been)\s+(?:(?:now|fully|successfully)\s+)*completed?\b/, true],
  [/\bcompleted\s+successfully\b/, false],
  [/\ball\s+done\b/, false],
  [/\bdone\b/, true],
  [/\bfinished\b/, true],
];
const NEGATION = /\b(?:not|never|no longer|hardly|barely|(?:is|are|was|were|has|have|had|wo|would|ca|could|should|do|does|did)n['’]t)\b.{0,20}/;

/** "until the task is completed", "make sure the task is complete": not said to be so. */
const OPEN = /\b(?:until|till|once|when|whenever|if|unless|whether|before|after|as soon as|ensure|sure|verify|check|confirm)\b[^.!?\n]*$/;

/** Whether an answer says that the task is complete (Python `_is_completion_signal`). */
export function isCompletionSignal(response: string): boolean {
  const text = response.toLowerCase();
  return COMPLETION.some(([pattern, negatable]) => {
    const match = pattern.exec(text);
    if (!match || !negatable) return match !== null;
    const before = text.slice(Math.max(0, match.index - 30), match.index);
    return !NEGATION.test(before) && !(match[0].startsWith('task') && OPEN.test(before));
  });
}

/** Python `_response_indicates_failure`. */
function saysFailure(response: string): boolean {
  return !response.trim()
    || /traceback \(most recent call last\)|an error occurred|i encountered an error|failed to complete the task/i.test(response);
}

// ---------------------------------------------------------------- verification

export interface CheckedHook extends VerificationResult {
  hook: string;
  blocking: boolean;
}

async function runChecks(hooks: readonly VerificationHook[], signal: AbortSignal): Promise<CheckedHook[]> {
  const checked: CheckedHook[] = [];
  for (const hook of hooks) {
    const about = { hook: hook.name ?? 'unknown', blocking: hook.blocking !== false };
    try {
      const result = await untilAborted(Promise.resolve().then(() => hook.run({ signal })), signal);
      checked.push({ ...(typeof result === 'object' && result ? result : { success: result === true }), ...about });
    } catch (error) {
      throwIfCancelled(signal);
      checked.push({ success: false, error: error instanceof Error ? error.message : String(error), ...about });
    }
  }
  return checked;
}

/** Python `_verification_summary_tail`. */
export function describeChecks(checks: readonly CheckedHook[], limit = 800): string {
  return checks.flatMap(({ hook, success, output, error, details }) => {
    const exit = details?.returncode ?? details?.exitCode;
    const said = !success && (output || error);
    return [
      `[${success ? 'PASS' : 'FAIL'}] ${hook}${exit === undefined ? '' : ` (exit=${exit})`}`,
      ...(said ? [String(said).slice(-limit)] : []),
    ];
  }).join('\n');
}

// ------------------------------------------------------------------------- run

/** A limit of turns that ends: a whole number from 1 up. */
export function turnLimit(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 1) throw new RangeError(`Invalid ${name}: ${value}. It must be a whole number from 1 up.`);
  return value;
}

export async function runAutonomousLoop(
  host: RunHost,
  task: string,
  options: RunAutonomousOptions = {},
  { config = {}, goal, stage: firstStage, repeatedAnswerIsFinal, throwErrors, onEnd }: RunInternals = {},
): Promise<AutonomyResult> {
  const maxIterations = turnLimit(options.maxIterations ?? config.maxIterations ?? 20, 'maxIterations');
  const timeoutSeconds = options.timeoutSeconds || undefined;
  const promise = options.completionPromise ?? config.completionPromise;
  const clearContext = options.clearContext ?? config.clearContext ?? false;
  const hooks = [...(config.verificationHooks ?? [])];
  if (config.verification?.length) hooks.push(...(await import('./features/verification')).declaredChecks(config.verification));
  const tag = promise ? `<promise>${promise}</promise>` : undefined;

  let prompt = task;
  if (tag && !prompt.includes(tag) && !host.instructions.includes(tag)) {
    prompt += `\n\nWhen the task is fully complete, include ${tag} in your response.`;
  }

  const trigger = new EscalationTrigger();
  let stage = firstStage ?? STAGES[trigger.recommendStage(trigger.analyze(task))];

  const began = Date.now();
  const startedAt = new Date(began).toISOString();
  const spentBefore = host.usage();
  const loops = new DoomLoopTracker(config.doomLoopThreshold ?? 3);
  const actions: AutonomyAction[] = [];
  let iterations = 0;
  let turnsWithoutTools = 0;
  let recovering = false;

  const end = (completionReason: AutonomyCompletionReason, success: boolean, output: string, more: Partial<AutonomyResult> = {}) => {
    const result = new AutonomyResult({
      success, output, completionReason, iterations, stage, actions, startedAt,
      durationSeconds: (Date.now() - began) / 1000, ...more,
    });
    onEnd?.(result);
    return result;
  };

  /** Python `_autonomy_budget_result`: only what this run spent counts. */
  const overBudget = (output: string) => {
    const now = host.usage();
    const usd = now.cost - spentBefore.cost;
    const tokens = now.tokensIn + now.tokensOut - spentBefore.tokensIn - spentBefore.tokensOut;
    const { maxBudgetUsd, maxTokens } = config;
    if (!(usd >= (maxBudgetUsd ?? Infinity)) && !(tokens >= (maxTokens ?? Infinity))) return undefined;
    return end('budget_exhausted', false, output, {
      metadata: { spendUsd: usd, tokens, maxBudgetUsd, maxTokens, status: config.budgetAction === 'stop' ? 'stopped' : 'paused' },
    });
  };

  const source = options.signal ?? host.signal;
  const link = linkAbortSignal(source);
  let timedOut = false;
  const timer = timeoutSeconds === undefined ? undefined : setTimeout(() => {
    timedOut = true;
    link.abort(new Error(`The autonomous run took longer than ${timeoutSeconds} seconds`));
  }, timerDelay(timeoutSeconds * 1000));

  try {
    while (iterations < maxIterations) {
      throwIfCancelled(link.signal);
      iterations++;
      const step: RunStep = { planned: iterations > 1, ownWords: Boolean(tag), toolRounds: [] };
      const response = await untilAborted(host.turn(prompt, step, link.signal), link.signal);
      const toolCalls = step.toolRounds.filter((message) => message.role === 'tool').length;

      const spent = overBudget(response);
      if (spent) return spent;

      loops.recordResponse(response);
      loops.record('chat', { response: response.slice(0, 500) }, undefined, !saysFailure(response));
      if (loops.isDoomLoop()) {
        if (repeatedAnswerIsFinal && toolCalls === 0 && turnsWithoutTools > 0 && !saysFailure(response)) {
          return end('no_tool_calls', true, response);
        }
        const recovery = loops.getRecoveryAction();
        await Logger.debug(`Agent ${host.name}: the answers repeat (turn ${iterations}): ${recovery}`);
        if (recovery === 'request_help') return end('needs_help', false, 'Task needs human guidance (doom loop recovery exhausted)');
        if (recovery === 'abort') return end('doom_loop', false, 'Task stopped due to repeated actions (doom loop)');
        prompt += recovery === 'retry_different'
          ? '\n\n[System: Previous approach repeated. Try a completely different strategy.]'
          : '\n\n[System: You are stuck in a loop. Check that all tool argument names exactly match the function signature, and use only the documented parameter names.]';
        loops.clearActions();
        turnsWithoutTools = 0;
        recovering = true;
        continue;
      }

      actions.push({ iteration: iterations, response: response.slice(0, 500), toolCalls });
      if (config.observe) {
        await Logger.info(`[autonomy] ${host.name}: turn ${iterations}/${maxIterations}, stage ${stage}, ${toolCalls} tool calls, ${response.length} characters`);
      }

      const checks = hooks.length ? await runChecks(hooks, link.signal) : [];
      if (goal) {
        const { outcome, reason, prompt: next } = await goal(response, checks, link.signal);
        throwIfCancelled(link.signal);
        if (outcome !== 'continue') {
          return end(outcome === 'done' ? 'goal_met' : 'budget_paused', outcome === 'done', response, { metadata: { reason } });
        }
        prompt = next;
        if (clearContext) await host.forget();
        continue;
      }
      const failed = checks.filter((check) => check.blocking && !check.success);
      if (failed.length) {
        prompt = 'Completion is blocked: the following verification checks failed. Fix the underlying problem, then continue.\n'
          + describeChecks(failed);
        // Without the conversation the checks alone do not say what the task is.
        if (clearContext) {
          prompt = `${task}\n\n${prompt}`;
          await host.forget();
        }
        if (tag && !prompt.includes(tag)) prompt += `\n\nWhen the task is fully complete, include ${tag} in your response.`;
        continue;
      }

      if (tag) {
        if (response.includes(tag) || step.said?.includes(tag)) return end('promise', true, response);
      } else {
        // The model used its tools and then stopped by itself.
        if (toolCalls > 0 && response.length > 100) return end('tool_completion', true, response);
        if (isCompletionSignal(response) || (stage === 'direct' && (iterations === 1 || config.autoEscalate === false))) {
          return end('goal', true, response);
        }
      }
      if (config.autoEscalate !== false && iterations > 1 && (stage === 'direct' || stage === 'heuristic')) {
        stage = STAGES[STAGES.indexOf(stage) + 1];
      }
      if (clearContext) await host.forget();

      if (!tag && toolCalls === 0 && iterations > 1 && !recovering) {
        if (++turnsWithoutTools >= 2) return end('no_tool_calls', true, response);
      } else {
        turnsWithoutTools = 0;
      }
    }
    return end('max_iterations', false, 'Max iterations reached');
  } catch (error) {
    if (timedOut) return end('timeout', false, 'Task timed out');
    const message = error instanceof Error ? error.message : String(error);
    if (link.signal.aborted) {
      if (ranOutOfTime(link.signal.reason)) end('timeout', false, 'Task timed out', { error: message });
      else end('cancelled', false, 'Task cancelled', { error: message });
      throw error;
    }
    const result = error instanceof BudgetExceededError
      ? overBudget('') ?? end('budget_exhausted', false, message, { error: message })
      : end('error', false, message, { error: message });
    // Who gets a result would not learn the questions.
    if (throwErrors || isSuspended(error)) throw error;
    return result;
  } finally {
    clearTimeout(timer);
    link.unlink();
  }
}
