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
 * `mockAgents()` does this for a whole team, and `untilCrash()` tests what a `durable` agent does after a crash.
 *
 * A separate entry point: `praisonai` itself does not load it.
 */
import { ScriptedModel, type ScriptEntry } from './model-harness/scripted';
import type { LLMConfig } from './llm';
import type { Agent } from './agent/simple';
import type { AgentTeam } from './agent/team';
import { loadNodeOnly } from './agent/features/node-only';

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

/**
 * Give the agents of a team that your program made a script each, in place of their models.
 *
 * ```ts
 * const models = mockAgents(team, { researcher: ['Three facts.'], writer: [toolCall('save', {}), 'Saved.'] });
 * await team.start();
 * expectToolCalled(models.writer, 'save');
 * ```
 *
 * An agent without a script fails when it asks its model. Agents with one name share a script. A
 * `hierarchical` team has one more: `Manager`, which answers with
 * `JSON.stringify({ task_id: 0, agent_name: 'writer', action: 'execute' })`. When you make the
 * agents in the test, `new Agent({ llm: mockModel([...]) })` is all you need.
 *
 * @param agents A team, an agent, or a list of agents, for example those of an `AgentFlow`.
 * @param scripts For each `name` of an agent what `mockModel()` takes.
 */
export function mockAgents<Name extends string>(
  agents: AgentTeam | Agent | readonly Agent[],
  scripts: Record<Name, ScriptEntry | ScriptEntry[]>
): Record<Name, ScriptedModel> {
  const team = 'agents' in agents ? agents as AgentTeam : undefined;
  const all = team?.['agents'] ?? [agents].flat() as Agent[];
  const names = [...all.map(({ name }) => name), ...(team?.['process'] === 'hierarchical' ? ['Manager'] : [])];
  const unknown = Object.keys(scripts).find((name) => !names.includes(name));
  if (unknown !== undefined) throw new Error(`mockAgents: there is no agent "${unknown}". Agents: ${names.join(', ')}.`);
  const models = Object.fromEntries(names.map((name) => [name, mockModel(scripts[name as Name] ?? [])]));
  for (const agent of all) {
    agent['_modelObject'] = models[agent.name];
    agent['configureModel'](models[agent.name].modelId);
  }
  if (team && models.Manager) (team as { managerLlm?: unknown }).managerLlm = models.Manager;
  return models as Record<Name, ScriptedModel>;
}

let crashes: typeof import('./model-harness/crash') | undefined;

/**
 * The program dies here, as if it were killed. Use it as an entry of a script, or call it in the
 * code of your test that a tool or a hook uses, for example your fake of a bank. Only inside
 * {@link untilCrash}.
 */
export function crash(): Promise<never> {
  const end = crashes?.crash();
  if (!end) throw new Error('crash() works only in a program that untilCrash() runs.');
  return end;
}

/**
 * Run a program until its {@link crash}, and leave the journal of its `durable` runs as a killed process
 * leaves it, so that you can test what your agent does afterwards. The test runner lives on. Needs Node.js.
 *
 * ```ts
 * const start = (script: ScriptEntry[], options = {}) => new Agent({
 *   instructions: 'You pay bills.', llm: mockModel(script), tools: [pay], durable: true, journalPath,
 * }).start('Pay the bill', options);
 *
 * // It dies when the bank has the money, and before the agent knows it.
 * bank.charge.mockImplementationOnce(async () => { charged++; await crash(); });
 * const [resumeRunId] = await untilCrash(() => start([toolCall('pay', { amount: 5 })]));
 *
 * await start(['Please check whether the bill was paid.'], { resumeRunId });
 * expect(charged).toBe(1);
 * ```
 *
 * To die when a tool has ended and its result is written, put `crash` in the script: `[toolCall('pay', {}), crash]`.
 * Nothing that waits for the dead program goes on: no `catch`, no hook, no saving. A tool that is at work beside the
 * one that crashed is not stopped, but the journal does not hear of it.
 *
 * @returns The ids of the durable runs that were cut off, in the order they began. Throws when the program ends without a crash.
 */
export async function untilCrash(program: () => unknown): Promise<string[]> {
  crashes ??= await loadNodeOnly<typeof import('./model-harness/crash')>('model-harness/crash');
  return crashes.untilCrash(program);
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
