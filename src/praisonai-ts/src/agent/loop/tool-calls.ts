/**
 * Running the tool calls of one model reply: from what the model wrote to the
 * answers it reads. {@link runToolCalls} is the whole way of a call, top to bottom.
 */
import type { ApprovalManager } from '../../ai/tool-approval';
import { MODEL_FAILURE, modelErrorIn } from '../../errors-base';
import { ModelAnswerError } from '../../llm/answer-outcome';
import { visitorText } from '../../llm/model-error';
import { wait } from '../../llm/retry';
import { parseToolArguments } from '../../tools/agent-tools';
import type { PictureLink } from '../../llm/providers/image-parts';
import type { ToolContext } from '../../tools/decorator';
import { traced } from '../../trace/active';
import { Logger } from '../../utils/logger';
import { beforeTool, runToolWithHooks, type HookedAgent, type HookedCall } from '../features/agent-hooks';
import { askApproval, askBeforePlacing, wasApproved } from '../features/approval-gate';
import { doomLoopMessage, levelApproves, type AutonomyLevel, type DoomLoopTracker } from '../features/autonomy';
import { loadNodeOnly } from '../features/node-only';
import type { ToolPlaceLike } from '../features/placement';
import type { RepeatGuard } from '../features/step-limit';
import { executeWithToolConfig, truncateToolOutput, type ToolConfig } from '../features/tool-config';
import { comparable, keepPictures, readPictures, splitToolResult } from '../features/tool-pictures';
import { planToolRound, runToolRound } from '../features/tool-round';
import type { ToolSearchAssembly } from '../features/tool-search';
import { resolveUnderlyingCall } from '../features/tool-search-option';
import type { Handoff } from '../handoff';
import type { RunScope } from '../run-scope';
import { isSuspended, type PendingApproval } from '../run-suspended';
import type { AgentEvent } from '../simple';
import { agentBehind, durableCalls, handoffTools, toolObjects } from './tool-objects';
import type { DurableCall, DurableRun } from './durable';
import type { LoopMessage, LoopToolCall, RunToolCall } from './types';

type Args = Record<string, unknown>;

export { handoffTools, toolObjects };

/** What running tools needs of an agent, as it is when the round begins. */
export interface ToolHost {
  /** Whose hooks run, and whose name an approval question gives. */
  agent: HookedAgent;
  /** What runs each tool of the agent. */
  functions: Record<string, Function>;
  /** Adds a tool that `toolConfig.allowGlobalTools` found to `functions`. */
  register(name: string, run: Function): void;
  handOff(handoff: Handoff, args: Args, turn?: ToolTurn, signal?: AbortSignal): Promise<string>;
  /** Calls over this number are answered, not run (Python `split_at_tool_limit`). */
  maxCalls: number;
  approval?: ApprovalManager;
  /** `onApproval: 'suspend'`: a `durable` run ends at a question, in place of waiting for the answer. */
  suspends?: boolean;
  /** Calls that this level of `autonomy` lets through are not asked about. */
  autonomyLevel?: AutonomyLevel;
  /** `toolConfig`: time limit, retries, size of the output. */
  config?: ToolConfig;
  /** `toolsRunOn`: where tools run. */
  place?: ToolPlaceLike;
}

/** What a tool call needs to know of its turn. */
export interface ToolTurn {
  /** The agent's own functions, and in front of them those given for this turn. */
  functions: Record<string, Function>;
  scope?: RunScope;
  prompt?: string;
  /** The agent whose turn it is, also while a stand-in asks a fallback model. */
  owner?: object;
  /** The same object in every turn of a run that takes several. */
  run?: object;
  toolSearch?: ToolSearchAssembly;
  /** Receives the name of every tool that the model used. */
  toolsUsed?: string[];
  /** How many calls of this turn ran, for the reminder to learn from them. */
  toolCalls?: number;
  repeats?: RepeatGuard;
  doomLoop?: DoomLoopTracker;
  /** Writes down, with `durable`, that a tool begins and what came of it. */
  durable?: DurableRun;
}

export interface ToolCallOptions {
  turn?: ToolTurn;
  signal?: AbortSignal;
  onEvent?: (event: AgentEvent) => void;
  /** Filled with every call, at the position it has in the reply, for who reports the steps of a run. */
  record?: RunToolCall[];
  /** The caller can show the model the pictures that a tool returns (features/tool-pictures.ts). */
  pictures?: boolean;
}

/** `name` is part of it because providers other than OpenAI refuse a tool result without one. */
export interface ToolAnswer extends LoopMessage {
  role: 'tool';
  tool_call_id: string;
  name: string;
  content: string;
}

/** One call on its way. */
interface Call {
  at: number;
  id: string;
  /** The tool the model named, or the one inside `tool_call`. */
  name: string;
  args: Args;
  announced: boolean;
  /** A call before it waits for a person, so this one is only asked about, and nobody hears of it unless it waits too. */
  ahead: boolean;
}

/**
 * Run the calls of one reply and give one answer for each, in the order of the
 * calls. They are checked in order and then run together, unless
 * `toolConfig.parallel` is false or a call must run alone (features/tool-round.ts).
 * Whatever goes wrong is an answer to the model; only a cancelled run rejects, at once,
 * and a `durable` one whose journal cannot be written or that waits for a person.
 */
export async function runToolCalls(
  host: ToolHost, toolCalls: readonly LoopToolCall[], { turn, signal, onEvent, record, pictures }: ToolCallOptions = {},
): Promise<ToolAnswer[]> {
  const answers: ToolAnswer[] = new Array(toolCalls.length);
  const durable = turn?.durable;
  const asked = toolCalls.slice(0, host.maxCalls);
  if (turn?.toolCalls !== undefined) turn.toolCalls += asked.length;
  const waiting: PendingApproval[] = [];

  const callAt = (at: number): Call => {
    const { id, function: { name } } = toolCalls[at];
    return { at, id, name, args: {}, announced: false, ahead: waiting.length > 0 };
  };
  const announce = (call: Call): void => {
    if (call.ahead) return;
    onEvent?.({ type: 'tool_call', callId: call.id, name: call.name, args: call.args });
    call.announced = true;
  };
  // `ok` is said, never guessed: a tool that failed with a message reads like one that succeeded with it.
  const answer = (
    { at, id, name, args, ahead }: Call, ok: boolean, content: string, failure?: unknown, seen?: PictureLink[],
  ): Promise<undefined> | undefined => {
    // Again, and for good, when the run goes on.
    if (ahead) return undefined;
    const tell = (): undefined => {
      answers[at] = { role: 'tool', tool_call_id: id, name, content };
      keepPictures(answers[at], seen);
      if (record) record[at] = { callId: id, name, args, ok, output: content };
      onEvent?.({ type: 'tool_result', callId: id, name, ok, output: content, ...(failure !== undefined && { [MODEL_FAILURE]: failure }) });
    };
    return durable ? durable.ended(id, content, ok).then(tell) : tell();
  };
  const failed = async (call: Call, error: any): Promise<void> => {
    if (signal?.aborted) throw signal.reason ?? error;
    if (error?.code === 'JOURNAL_NOT_WRITTEN' && error.runId === durable?.runId) throw error;
    if (call.ahead) return;
    const { redactError, redactText } = await import('../../observability/redact');
    await Logger.error(redactText(`Error executing tool ${call.name}: ${error?.message ?? error}`), redactError(error));
    // Every result has its call before it, also when the arguments could not be read.
    if (!call.announced) announce(call);
    // A tool can throw anything, also a text or nothing at all.
    // An agent inside the tool: what its provider said, with the address and advice, is for the log and not for the model.
    // That an answer was cut off or did not fit is in words of our own, and the model can use them.
    const said = String(error?.message || (typeof error !== 'object' && error) || 'Unknown error');
    await answer(call, false, `Error: ${redactText(modelErrorIn(error) instanceof ModelAnswerError ? said : visitorText(error, said))}${
      durable?.askedBefore(call.id)?.run ? ' It may have done its work: do not call it again before you know that it did not.' : ''}`, modelErrorIn(error));
  };
  const wait = (call: Call, open: readonly PendingApproval[]): undefined => {
    waiting.push(...open);
    call.ahead = false;
    if (!call.announced) announce(call);
    return undefined;
  };

  /** With `durable`: the call has its result from before the run was cut off, and nobody is told again. */
  const isRestored = (at: number): boolean => {
    const done = durable?.resultBefore(toolCalls[at].id);
    if (!done) return false;
    answers[at] = { role: 'tool', tool_call_id: done.callId, name: done.name, content: done.output };
    if (record) record[at] = done;
    return true;
  };

  const begin = async (at: number): Promise<(() => Promise<void>) | undefined> => {
    if (isRestored(at)) return undefined;
    const call = callAt(at);
    const json = asked[at].function.arguments;
    await Logger.debug(`Processing tool call: ${call.name}`, { arguments: json });
    const repeated = turn?.repeats?.refuse(asked[at]);
    try {
      stopIfCancelled(signal);
      const args = readArguments(call.name, json);

      // Tool search: `tool_search` and `tool_describe` are answered here, and `tool_call`
      // becomes the call inside it, so that all that follows sees the real tool.
      const search = turn?.toolSearch?.bridgeMode ? turn.toolSearch : undefined;
      if (search && (call.name === 'tool_search' || call.name === 'tool_describe')) {
        const found = await searchTools(search, call.name, args);
        call.args = args;
        announce(call);
        return answer(call, true, found);
      }
      Object.assign(call, search ? resolveUnderlyingCall(call.name, args) : { args });
      const { id, name } = call;
      turn?.toolsUsed?.push(name);
      announce(call);

      // A handoff's tool policy holds even if the model names another tool.
      if (turn?.scope?.allowedTools && !turn.scope.allowedTools.has(name)) {
        throw new Error(`Tool ${name} is not available in this handoff`);
      }
      if (repeated) return answer(call, false, repeated);
      const found = toolFunction(host, name, turn) || await findGlobalTool(host, name);
      const refusal = durable?.refusal(id, name, toolFunction(host, name, turn));
      if (refusal) return answer(call, false, refusal);
      const shown = durable?.askedBefore(id);
      const mustBeThere = () => { if (!found) throw new Error(`Function ${name} not registered`); };
      // A question stays open, also for an agent without the tool: another one can go on with the run.
      if (shown?.status !== 'pending') mustBeThere();

      // What was shown to a person has been through the hooks. They can still refuse it.
      const hooked = hookedCall(host, name, shown?.args ?? call.args, id, turn);
      const { args: hookedArgs, blockedBy } = await beforeTool(host.agent, hooked);
      if (blockedBy) return answer(call, false, `Error: Tool call "${name}" was blocked by a ${blockedBy} hook.`);

      let input = shown?.args ?? hookedArgs;
      if (durable && (host.suspends || shown)) {
        const decision = await durable.approval({ host, call: { id, name, args: input }, run: toolFunction(host, name, turn), turn, signal });
        stopIfCancelled(signal);
        if ('waits' in decision) return wait(call, [decision.waits]);
        if ('refusal' in decision) return answer(call, false, decision.refusal);
        input = decision.args;
      } else if (host.approval) {
        const decision = await approveCall(host, { id, name, args: input }, signal, turn);
        // Cancelled while waiting: stop the run, whatever the answer was.
        stopIfCancelled(signal);
        if ('refusal' in decision) {
          await Logger.debug(`Tool call denied by approval gate: ${name}`);
          return answer(call, false, decision.refusal);
        }
        input = decision.args;
      }

      mustBeThere();
      if (call.ahead) return undefined;
      const loops = refuseLoop(turn, name, input);
      if (loops) return answer(call, false, loops);

      // Everything above happens in call order; from here calls may overlap.
      return async () => {
        const noted = durable && await durable.begins({ id, name, args: input });
        let result: unknown;
        let content: string;
        let seen: ReturnType<typeof splitToolResult>;
        let shownWith: ReturnType<typeof readPictures> | undefined;
        const added: unknown[] | undefined = pictures ? [] : undefined;
        // The result as the tool gave it: a hook may change the object itself.
        let own: string | undefined;
        const passesTo = durable && (host.suspends || shown?.run) && agentBehind(toolFunction(host, name, turn));
        const work = () => runToolWithHooks(host.agent, { ...hooked, args: input }, signal,
          async () => {
            const given = await invokeTool(host, name, input, turn, signal, id, noted, added);
            if (added?.length) own = asText(given);
            return given;
          });
        try {
          result = await (passesTo ? durable.handing({ id, name, args: input }, passesTo, work) : work());
          seen = pictures ? splitToolResult(result) : undefined;
          content = seen?.text ?? asText(result);
          // A hook that changed the result may have meant to take something out of it: the pictures go too.
          if (added?.length && asText(result) === own) shownWith = readPictures(added);
          if (shownWith?.notes.length) content += `\n${shownWith.notes.join('\n')}`;
          if (host.config) content = truncateToolOutput(host.config, content);
        } catch (error) {
          if (passesTo && isSuspended(error)) return void wait(call, error.pendingApprovals);
          return failed(call, error);
        }
        // An MCP result can hold one picture twice: in its content and as structured content.
        const returned = seen?.pictures ?? [];
        const more = shownWith?.pictures.filter(({ url }) => !returned.some((one) => one.url === url)) ?? [];
        await answer(call, true, content, undefined, [...returned, ...more]);
        // The data of a picture is not for the log.
        await Logger.debug(`Tool call result for ${name}:`, { result: seen ? content : result });
      };
    } catch (error) {
      await failed(call, error);
      return undefined;
    }
  };

  const together = asked.length > 1 && host.config?.parallel !== false;
  const alone = together ? planToolRound(asked, (name) => toolRunsAlone(host, name, turn)) : () => true;
  await runToolRound(asked.length, alone, begin, signal);
  if (waiting.length) throw durable!.suspended(waiting);
  turn?.repeats?.record(asked, comparable(answers));
  // The result that the model reads, and keeps, says that it repeats itself; events and the guard have the plain one.
  const hint = turn?.repeats?.hint();
  if (hint && asked.length) answers[asked.length - 1].content += `\n\n${hint}`;

  for (let at = asked.length; at < toolCalls.length; at++) {
    if (isRestored(at)) continue;
    const call = callAt(at);
    announce(call);
    await answer(call, false, `Error: Tool call limit reached (${host.maxCalls} calls in one round); "${call.name}" was not run.`);
  }
  if (asked.length < toolCalls.length) {
    await Logger.warn(`Agent ${host.agent.name}: ${toolCalls.length} tool calls in one round; only the first ${asked.length} ran (maxToolCallsPerTurn).`);
  }
  return answers;
}

// ------------------------------------------------------- the steps, in order

function stopIfCancelled(signal: AbortSignal | undefined): void {
  if (signal?.aborted) throw signal.reason ?? new Error('The operation was aborted');
}

/** A tool takes named arguments, so null, a list or a single value is refused. */
function readArguments(name: string, json: string): Args {
  const args = parseToolArguments(json);
  if (args === null || typeof args !== 'object' || Array.isArray(args)) {
    throw new Error(`Invalid arguments for tool ${name}: expected a JSON object`);
  }
  return args as Args;
}

async function searchTools({ deferrableTools, config }: ToolSearchAssembly, name: 'tool_search' | 'tool_describe', args: Args): Promise<string> {
  const { dispatchToolSearch, dispatchToolDescribe } = await import('../features/tool-search');
  return JSON.stringify(name === 'tool_search'
    ? dispatchToolSearch(String(args.query ?? ''), typeof args.limit === 'number' ? args.limit : undefined, deferrableTools, config)
    : dispatchToolDescribe(String(args.tool_name ?? ''), deferrableTools));
}

/** What runs the tool `name` in this turn. */
export function toolFunction(host: ToolHost, name: string, turn?: ToolTurn): Function | undefined {
  return (turn?.functions ?? host.functions)[name];
}

/** `toolConfig.allowGlobalTools`: take a tool that the agent does not carry from what `registerTool()` was given, then from the tools built by id. */
async function findGlobalTool(host: ToolHost, name: string): Promise<boolean> {
  if (!host.config?.allowGlobalTools) return false;
  try {
    const tool: { execute?: (input: any, context?: ToolContext) => unknown } | null | undefined =
      (await import('../../tools/decorator')).getTool(name)
      ?? (await loadNodeOnly<typeof import('../../tools/registry/registry')>('tools/registry/registry')).tryCreateToolInstance(name);
    if (typeof tool?.execute !== 'function') return false;
    const execute = (input: unknown, context?: ToolContext) => tool.execute!(input, context);
    toolObjects.set(execute, tool as object);
    host.register(name, execute);
    return true;
  } catch {
    return false;
  }
}

/** What the hooks of a tool call are told. */
export function hookedCall(host: ToolHost, name: string, args: Args, callId: string, turn?: ToolTurn): HookedCall {
  return { name, args, callId, tool: toolObjects.get(toolFunction(host, name, turn)!) };
}

/** Ask the agent's approval manager about a tool call; its autonomy level may answer. */
export async function approveCall(
  host: ToolHost, call: { id: string; name: string; args: Args }, signal?: AbortSignal, turn?: ToolTurn,
  options: { approved?: boolean; onUndecided?: () => void } = {},
): Promise<{ args: Args } | { refusal: string }> {
  const approved = options.approved || (host.autonomyLevel !== undefined && await levelApproves(host.autonomyLevel, call));
  return askApproval(host.approval!, host.agent, call, signal, { ...options, approved, owner: turn?.owner });
}

/**
 * The same call with the same arguments, over and over, will not start working
 * on the fourth try: what to tell the model instead of running it.
 */
function refuseLoop(turn: ToolTurn | undefined, name: string, args: Args): string | undefined {
  const loop = turn?.doomLoop;
  if (!loop?.wouldLoop(name, args)) {
    // Before the call, so that equal calls of one round and failing calls count.
    loop?.record(name, args, undefined, true);
    return undefined;
  }
  const repeats = loop.identicalRun(name, args) + 1;
  loop.record(name, args, undefined, false);
  const recovery = loop.getRecoveryAction();
  // Out of recovery steps: no more tools, the model has to answer.
  if (recovery === 'abort' && turn?.repeats) turn.repeats.stopped = true;
  return doomLoopMessage(name, repeats, recovery);
}

/** Run a tool, where `toolsRunOn` says and within `toolConfig`. Every tool of an agent runs through here. */
export function invokeTool(
  host: ToolHost, name: string, args: Args, turn?: ToolTurn, signal?: AbortSignal, callId?: string, noted?: DurableCall,
  pictures?: unknown[],
): Promise<unknown> {
  // One for all attempts of `toolConfig`.
  const key = noted ?? durableCalls.inside?.(host.agent, turn?.prompt, turn, name, args);
  return traced('tool', name, () => ({ input: args }), async () => {
    const { place, config } = host;
    const fn = toolFunction(host, name, turn)!;
    const tool = toolObjects.get(fn);
    const handoff = handoffTools.get(fn);
    const input = place ? await askBeforePlacing(name, tool, args, { agentName: host.agent.name, signal, toolCallId: callId }) : args;
    const context = tool && contextOf(host, input, signal, callId, key);
    const run = handoff
      ? () => host.handOff(handoff, input, turn, signal)
      : async () => {
        if (!tool) return fn(input);
        if (!pictures) return fn(input, context);
        // Each attempt has its own pictures: those of one that failed are not the call's.
        const shown: unknown[] = [];
        const result = await fn(input, { ...context!, addPicture: (picture: unknown) => void shown.push(picture) });
        pictures.splice(0, pictures.length, ...shown);
        return result;
      };
    const here = key ? () => durableCalls.during!(key, run) : run;
    const placed = place ? () => place.runTool(name, input, here, tool, context) : here;
    return config ? executeWithToolConfig(config, name, placed, (ms) => wait(ms, signal), signal) : placed();
  });
}

/** What a tool object is told besides its arguments, so that a cancelled run can stop its work. */
function contextOf(host: ToolHost, args: Args, signal?: AbortSignal, callId?: string, noted?: DurableCall) {
  const context: ToolContext = {
    agentName: host.agent.name, sessionId: host.agent.getSessionId(), signal, ...(wasApproved(args) && { approved: true }), ...noted,
  };
  // The AI SDK's names for the same things.
  return { ...context, abortSignal: signal, toolCallId: callId };
}

/** Objects as JSON, also null; nothing at all is an empty text. */
function asText(result: unknown): string {
  if (typeof result === 'string') return result;
  // JSON has no word for undefined, a function or a symbol.
  return JSON.stringify(result) ?? '';
}

// ------------------------------------------------------- around the round

/** Whether calls of this tool never overlap another call: it says so, asks a person, or is an ordinary handoff. */
export function toolRunsAlone(host: ToolHost, name: string, turn?: ToolTurn): boolean {
  const fn = toolFunction(host, name, turn);
  if (!fn) return false;
  const handoff = handoffTools.get(fn);
  if (handoff) return !handoff.config.allowParallel;
  const tool = toolObjects.get(fn);
  return tool?.parallel === false || Boolean(tool?.needsApproval);
}
