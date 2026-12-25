/**
 * How a tool loop ends when it may not go on: the model is asked once more,
 * without tools, for the best answer it can give (Python parity:
 * `LLM._finalise_on_limit`), and the run ends with the reason `max_steps`.
 */
import type { StopReason } from '../simple';
import { stopReasonFor } from '../finish-reason';
import { Logger } from '../../utils/logger';
import { stableStringify } from './autonomy';
import { isReadTool } from './tool-round';

type ToolChoice = 'auto' | 'none' | 'required' | { type: 'function'; function: { name: string } };

/** Python `STEP_LIMIT_WRAP_UP_PROMPT`. */
const STEPS_USED_UP =
  'You have reached the step limit for this task. Do not call any tools. ' +
  'Provide a final answer that summarises what you accomplished, what remains unfinished, ' +
  'and any suggested next steps, using the tool results already gathered.';
/** Python `TOOL_LOOP_STALL_PROMPT`. */
const REPEATING =
  'The tools have already been called and their results are above. Do not call any tools. ' +
  'Answer the original question now using those results.';

/** Python `LoopGuardConfig.no_progress_halt`. */
const MAX_REPEATS = 8;

/**
 * Ends a run whose model repeats one call and keeps getting one result. One per turn.
 * As in Python, a tool that only reads, or that fails, also repeats itself when only
 * its arguments change. A write that says "ok" to other arguments does not.
 */
export class RepeatGuard {
  /** Set once the model has to answer without tools. */
  stopped = false;
  private tool = '';
  private args: unknown;
  private result = '';
  private runs = 0;
  private begun = 0;

  /** The arguments in one order of keys. */
  private static plain(json: unknown): string {
    try {
      return stableStringify(typeof json === 'string' ? JSON.parse(json) : json);
    } catch {
      return String(json);
    }
  }

  /** Whether the call is the last one again; `sameArgs` when it is so to the letter. */
  private repeats(tool: string, args: unknown): { again: boolean; sameArgs: boolean } {
    if (tool !== this.tool) return { sameArgs: false, again: false };
    const sameArgs = args === this.args || RepeatGuard.plain(args) === RepeatGuard.plain(this.args);
    return { sameArgs, again: sameArgs || isReadTool(tool) || this.result.startsWith('Error: ') };
  }

  /** The message that replaces this call when it would be one repeat too many. */
  refuse(toolCall: any): string | undefined {
    const tool = toolCall.function.name;
    const { again, sameArgs } = this.repeats(tool, toolCall.function.arguments);
    if (!again) return undefined;
    // Calls of the same round have no result yet. They count once the call is known to repeat.
    const repeats = this.runs + (this.runs > 1 ? this.begun : 0) + 1;
    this.begun++;
    // New arguments get one more try.
    if (repeats < MAX_REPEATS + (sameArgs ? 0 : 1)) return undefined;
    this.stopped = true;
    return `Error: "${tool}" was called ${repeats} times with ${sameArgs ? 'the same arguments and ' : ''}the same result. ` +
      'It was not run again. Answer with what you already know.';
  }

  /** Note the results of a round, in call order. Another call or another result starts the count again. */
  record(toolCalls: readonly any[], answers: ReadonlyArray<{ content: string }>): void {
    this.begun = 0;
    toolCalls.forEach((toolCall, i) => {
      const tool = toolCall.function.name;
      const args = toolCall.function.arguments;
      const result = answers[i].content;
      this.runs = this.repeats(tool, args).again && result === this.result ? this.runs + 1 : 1;
      this.tool = tool;
      this.args = args;
      this.result = result;
    });
  }
}

/** What to ask in place of another tool round, or `undefined` while tools may be used. */
export function wrapUpMessage(round: number, maxRounds: number, repeats: RepeatGuard): { role: 'user'; content: string } | undefined {
  if (repeats.stopped) return { role: 'user', content: REPEATING };
  return round <= maxRounds ? undefined : { role: 'user', content: STEPS_USED_UP };
}

/**
 * The tool choice for one round. As in Python, a forced tool applies to the
 * first round only: kept on, the model could never answer.
 */
export function roundToolChoice<T extends ToolChoice | undefined>(choice: T, round: number, wrapUp: unknown): T | 'none' | 'auto' {
  if (wrapUp) return 'none';
  return round > 1 && choice && choice !== 'none' ? 'auto' : choice;
}

/**
 * The answer of a run that was ended early: the last text the model wrote. A
 * final answer that was itself cut off says so, rather than `max_steps`.
 */
export function answerAtLimit(
  agent: string,
  maxRounds: number,
  answer: string,
  finishReason: string | undefined,
  messages: ReadonlyArray<{ role: string; content?: unknown }>,
  turn: { stopReason: StopReason | null },
): string {
  turn.stopReason = 'max_steps';
  void Logger.warn(`Agent ${agent} may not call more tools in this run (maxIterations ${maxRounds}); it answers with what it has.`);
  if (answer.trim()) {
    const reason = stopReasonFor(finishReason, answer);
    if (reason !== 'completed') turn.stopReason = reason;
    return answer;
  }
  for (let i = messages.length - 1; i >= 0 && messages[i].role !== 'user'; i--) {
    const { role, content } = messages[i];
    if (role === 'assistant' && typeof content === 'string' && content.trim()) return content;
  }
  throw new Error(
    `Agent ${agent}: reached maximum tool-call iterations (${maxRounds}) without a final answer. ` +
    'Increase maxIterations in the agent config if the task legitimately needs more tool round-trips.'
  );
}
