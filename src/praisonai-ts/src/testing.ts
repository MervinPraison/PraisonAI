/**
 * Test your agents offline, in milliseconds, with any test runner.
 *
 * ```ts
 * import { mockModel, toolCall, expectToolCalled } from 'praisonai/testing';
 *
 * const model = mockModel([toolCall('refund', { orderId: 'A1' }), 'Refunded.']);
 * const agent = new Agent({ instructions: 'Support bot.', llm: model, tools: [refund] });
 *
 * await agent.chat('Refund order A1');        // 'Refunded.'
 * expectToolCalled(model, 'refund', { orderId: 'A1' });
 * model.assertComplete();                     // the whole script was used
 * ```
 *
 * A separate entry point: `praisonai` itself does not load it.
 */
import { ScriptedModel, type ScriptEntry } from './model-harness/scripted';
import type { LLMConfig } from './llm';

export { ScriptedModel, ScriptExhausted } from './model-harness/scripted';
export type {
  RecordedRequest,
  ScriptedAnswer,
  ScriptedReply,
  ScriptedToolCall,
  ScriptEntry,
} from './model-harness/scripted';
export { allowModelRequests, noModelRequests, modelRequestsAllowed, ModelRequestBlocked } from './model-harness/guard';

/** A model for `Agent({ llm })` that answers from a script: one reply, or a list used in order. */
export function mockModel(script: ScriptEntry | ScriptEntry[] = [], config?: Partial<LLMConfig>): ScriptedModel {
  return new ScriptedModel(Array.isArray(script) ? script : [script], config);
}

/** A script entry: the model calls a tool. For several at once, put them in a list. */
export const toolCall = ScriptedModel.toolCall;

/**
 * A script entry: the model fails with this HTTP status, for example 429 or 500.
 * The agent asks again only when it has `retry`; `retry: { maxRetries: 1, baseDelay: 0.001 }`
 * (seconds) keeps such a test fast.
 */
export function modelError(status: number, message = `Scripted model error ${status}`): Error & { status: number } {
  return Object.assign(new Error(message), { status });
}

/** A tool call the model asked for, and what the agent sent back. */
export interface RecordedToolCall {
  name: string;
  /** Parsed arguments, or the raw text when it is not JSON. */
  arguments: unknown;
  /** The result the model was given; undefined when the run ended first. */
  result?: string;
}

function parsed(args: unknown): unknown {
  if (typeof args !== 'string') return args ?? {};
  try {
    return JSON.parse(args);
  } catch {
    return args;
  }
}

/** Every tool call of the run, in order. */
export function toolCalls(model: Pick<ScriptedModel, 'requests'>): RecordedToolCall[] {
  return model.requests.flatMap((request, i) =>
    (request.reply?.toolCalls ?? []).map((call) => {
      const answer = model.requests.slice(i + 1)
        .flatMap((later) => later.toolResults)
        .find((message) => message.tool_call_id === call.id);
      return { name: call.name, arguments: parsed(call.arguments), ...(answer ? { result: answer.content ?? '' } : {}) };
    })
  );
}

/** What the agent tells the model when it did not run the tool. */
const NOT_RUN = [
  /^Error: Function \S+ not registered$/,
  /^Error: Unknown tool '/,
  /^Error: Tool \S+ is not available in this handoff$/,
  /^Error: Tool call "[^"]+" was (blocked|denied) by /,
  /^Error: Tool approval denied for: /,
  /^\{"error":"Tool '[^']+' was blocked by an input guardrail: /,
  /^Error: "[^"]+" was called \d+ times with (?:the same arguments and )?the same result\. It was not run again\./,
  /^Error: Doom loop detected: /,
  /^Error: Tool call limit reached /,
  /^Error: Invalid arguments for tool /,
];

/** Every key of `expected` is in `actual`, at any depth; lists must be as long. Takes `expect.any(String)` and the like. */
function matches(actual: any, expected: any): boolean {
  if (typeof expected?.asymmetricMatch === 'function') return expected.asymmetricMatch(actual);
  if (expected === null || typeof expected !== 'object') return Object.is(actual, expected);
  if (actual === null || typeof actual !== 'object' || Array.isArray(actual) !== Array.isArray(expected)) return false;
  if (Array.isArray(expected) && actual.length !== expected.length) return false;
  return Object.keys(expected).every((key) => matches(actual[key], expected[key]));
}

function fail(message: string, calls: RecordedToolCall[], from: Function): never {
  const list = calls.map((c) => `\n  ${c.name}(${JSON.stringify(c.arguments)}) -> ${c.result ?? '(no result)'}`).join('');
  const error = new Error(`${message} Tool calls in this run:${list || ' none'}`);
  // Point the report at the test, not at this file (V8 only).
  (Error as { captureStackTrace?: (target: object, below: Function) => void }).captureStackTrace?.(error, from);
  throw error;
}

/**
 * Check that the agent ran a tool, and return the call. A call that was
 * denied, blocked or named an unknown tool does not count; one whose tool
 * threw does.
 *
 * @param args The arguments it must have been called with; others are ignored. Or a function that tests them.
 */
export function expectToolCalled(
  model: Pick<ScriptedModel, 'requests'>,
  name: string,
  args?: Record<string, unknown> | ((args: any) => boolean)
): RecordedToolCall {
  const calls = toolCalls(model);
  const ran = calls.filter((c) => c.name === name && outcome(c) === 'ran');
  const found = ran.find((c) => (typeof args === 'function' ? args(c.arguments) : matches(c.arguments, args ?? {})));
  if (found) return found;
  if (ran.length > 0) {
    fail(`Tool "${name}" ran, but not with ${typeof args === 'function' ? 'matching arguments' : JSON.stringify(args)}.`, calls, expectToolCalled);
  }
  const asked = calls.some((c) => c.name === name);
  return fail(`Tool "${name}" was ${asked ? 'asked for but did not run' : 'not called'}.`, calls, expectToolCalled);
}

/**
 * Check that the agent did not run a tool. A call that was denied or blocked
 * is fine; one without a result is not, because the tool may have run.
 */
export function expectToolNotCalled(model: Pick<ScriptedModel, 'requests'>, name: string): void {
  const calls = toolCalls(model);
  const bad = calls.find((c) => c.name === name && outcome(c) !== 'refused');
  if (bad) {
    fail(`Tool "${name}" ${outcome(bad) === 'ran' ? 'ran' : 'may have run: the run ended before its result'}.`, calls, expectToolNotCalled);
  }
}

function outcome({ arguments: args, result }: RecordedToolCall): 'ran' | 'refused' | 'unknown' {
  // Arguments that are not an object never reach the tool.
  if (typeof args !== 'object' || args === null || Array.isArray(args)) return 'refused';
  if (result === undefined) return 'unknown';
  return NOT_RUN.some((text) => text.test(result)) ? 'refused' : 'ran';
}
