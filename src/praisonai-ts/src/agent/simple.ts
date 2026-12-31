import { cancelledOr } from '../llm/answer-outcome';
import { isSchemaObject, jsonSchemaOf, looksLikeJsonSchema } from '../schema/to-json-schema';
import { namedFunctionTool, normalizeTools, pluginTools, type AgentTools } from '../tools/agent-tools';
import { wasFlat } from '../tools/tool-definition';
import { OpenAIService } from '../llm/openai-service';
import { setHidden } from '../utils/hidden';
import { Logger } from '../utils/logger';
import { expectAbort, logErrorOnce } from '../utils/log-once';
import type { DbAdapter } from '../db/types';
import type { LLMProvider, ModelSettings, ToolDefinition } from '../llm/providers/types';
import type { BackendResolutionResult } from '../llm/backend-resolver';
import { ApprovalManager, turnApproval } from '../ai/tool-approval';
import { createDefaultApprovalManager, resolveApprovalOption } from './features/approval-gate';
import { settledEvents } from './features/turn-transcript';
import { addToolResults, leavingOutPictures, withPictures } from './features/tool-pictures';
import { ranOutOfTime, resolveTimeLimit, runTurnUntil } from './features/turn-end';
import { handoffTools, runToolCalls, toolObjects, type ToolAnswer, type ToolHost, type ToolTurn } from './loop/tool-calls';
import { roundToolChoice } from './features/step-limit';
import { completeToolRounds, ConversationWindow, followModel, isBranchMessage, replayedMessages, restoredMessages } from './features/conversation-window';
import { flatTools, providerPort, servicePort } from './loop/model-port';
import { runLoop } from './loop/run-loop';
import type { LoopMessage, ModelPort } from './loop/types';
import type { SideRequest } from './loop/side-requests';
import { linkAbortSignal } from '../utils/abort-link';
import { connectionOf, getEnv, isOpenAIHost } from '../llm/openaiClientOptions';
import { openaiSettings, withOpenAISettings, temperatureStopsReasoning } from '../llm/openai-settings';
import { resolveDefaultModel } from '../llm/default-model';
import { randomUUID } from '../utils/uuid';
import { nameModel } from '../llm/model-error';
import { parseModelString } from '../llm/model-string';
import { billedName } from '../cli/features/model-prices';
import { attributionHeaders, fetchWithAttribution } from '../llm/attribution';
import { nvidiaNimReasoningKwargs } from '../llm/providers/ai-sdk/nvidia-nim';
import { hasNoEffect, notYetHonoured, unhonouredFor } from '../utils/parity-notice';
import { nameAgent } from '../errors-base';
import { Handoff, isHandoff, promptWithHandoffInstructions } from './handoff';
import type {
  AgentChatCallOptions, AgentChatOptions, AgentGuardrailEntry, AgentGuardrailInput, AgentMemoryStore, AgentOptions,
  AgentRetryConfig, AgentRunOptions, AgentStreamOptions, WithOutcome,
} from './options';
import { ambientHandoffChain } from './handoff-context';
import { agentAsTool, type AgentAsTool } from './features/as-tool';
import { pointAtModel, type Home } from './features/fallback-models';
import { isOnNode, loadNodeOnly } from './features/node-only';
import type { DurableRun } from './loop/durable';
import type { FileDiff, FileHistory } from '../snapshot/file-history';
import type { ProjectInstructions, ProjectInstructionsConfig } from './project-instructions';
import { currentTurnSeed, registerScopedAgent, runMarkOf, runScopeOf, runStepOf, withRunMark, withRunStep, withTurnSeed } from './run-scope';
import type { AgentAnswerEvent, AgentAnswerOptions, TypedOutput } from './loop/typed-output';
import type { Infer, InputOf, JsonSchema, Schema, Written } from '../tools/infer';
import type { TurnNotes } from './loop/record';
import type { EndedRun } from './run-outcome';
import { isSuspended, type ApprovalResolution } from './run-suspended';
import type { AutonomyResult, RunAutonomousOptions, RunHost, RunInternals } from './autonomous-run';
import type { GoalStore, RunGoalOptions } from '../goal/loop';
import type { EvaluationLoopResult, RunUntilOptions } from '../eval/loop';
import { resolveMemory } from '../memory/source';
import type { KnowledgeBase } from '../knowledge/rag';
import type { RAG, RAGQueryOptions } from '../rag/pipeline';
import type { ContextPack, RAGResult } from '../rag/models';
import { Guardrail, GuardrailRetry, expandGuardrails, type GuardrailConfig } from '../guardrails';
import type { LLMGuardrail } from '../guardrails/llm-guardrail';
import type { HooksManager } from '../hooks/manager';
import { ContextManager, type ContextManagerConfig } from '../context/manager';
import { RulesManager, createSafetyRules } from '../memory/rules-manager';
import type { SkillsInput } from '../skills';
import type { PlanningAgentConfig, Plan } from '../planning';
import type { LLMConfig } from '../llm';
import type { Task } from './types';
import {
  givesSchema,
  readOutputSchema,
  checkRunOptions,
  readPromptParts,
  readRunOptions,
  typedOutputOf,
  type AgentPromptParts,
  type TaskContext,
} from './features/chat-options';
import { prepareTurn, type PreparedTurn } from './loop/prepare';
import { finishTurn, reflectOn } from './loop/finish';
import { resolveToolsetToolNames } from './features/toolsets';
import type { ToolOwner, WebInput } from './features/attached-tools';
import type { AgentMemory } from './features/agent-memory';
import type { Learning } from './features/learning';
import {
  resolveKnowledgeInput,
  type AgentKnowledgeStore,
  type ResolvedKnowledge,
} from './features/knowledge-input';
import type { EmbeddingOptions } from '../llm/embeddings';
import { resolveLearnConfig, type LearnConfig } from './features/learn';
import { resolveModelInput, type AgentModelInput } from './features/model-input';
import { isAISDKModelObject } from '../llm/providers/ai-sdk/model-object-types';
import { checkModelSettings, modelSettingsOf, withModelSettings } from './features/model-settings';
import { resolveToolConfig, type ToolConfig } from './features/tool-config';
import {
  resolveAgentRuntime,
  type ResolvedAgentRuntime,
} from './features/runtime';
import type { AgentRuntimeProtocol, RuntimeConfig } from '../runtime/protocols';
import {
  assertAuthProviderRegistered,
  authDefaultModel,
  resolveAgentAuth,
  withAuthHeaders,
} from './features/auth';
import { resolveSandbox, type ExecuteCodeOptions, type SandboxConfig as AgentSandboxConfig } from './features/sandbox-option';
import type { SandboxResult, SandboxRunner } from './features/sandbox';
import {
  resolveMessageSteering,
  steeringNotesFor,
  SteeringPriority,
  type MessageSteeringProtocol,
} from './features/message-steering';
import type { RawSkillToolCall } from './features/self-improve';
import { resolveSelfImprove, type SelfImproveConfig, type SkillProposal } from './features/self-improve-option';
import {
  DoomLoopTracker,
  resolveAutonomy,
  type AutonomyConfig,
} from './features/autonomy';
import { ensureSharedBudget, noteUncounted, resolveBudget, type AgentBudget, type AgentCostSummary, type AgentUsageDetails } from './features/budget';
// Type-only: the learn stores import fs/os/path at their top level, and a
// value import would put them on this file's graph, which the webview gate
// rejects. The manager is constructed on first use instead.
import type { LearnManager } from '../memory/learn';
import { tracedProvider, tracedTurn } from '../trace/active';
import { countsUsage } from '../telemetry/switch';
import {
  hookedModel, resolveAgentHooks, runWithHooks,
} from './features/agent-hooks';
import { resolveToolSearch } from './features/tool-search-option';
import type { ToolSearchConfig } from '../config';
import { resolveOutput, runWithOutput, withOutputSettings, type AgentOutput } from './features/output';
import { applySystemTemplate, resolveTemplates, type TemplateConfig } from './features/templates';
import type { ReflectionRound } from './features/reflection';
import { resolveReflection, type ReflectionConfig } from './features/reflection-option';
import {
  resolvePlacement,
  type ManagedBackendLike,
  type ToolPlaceLike,
} from './features/placement';

export type {
  AgentChatCallOptions, AgentChatOptions, AgentGuardrailEntry, AgentGuardrailFunction, AgentGuardrailInput, AgentHooksInput,
  AgentMemoryStore, AgentOptions, AgentRetryConfig, AgentRunOptions, AgentStreamOptions, AgentWebConfig, RunOptions,
  SimpleAgentConfig, WithOutcome,
} from './options';

/**
 * The default token sink for `start()` when no `onToken` is supplied.
 *
 * Exported so a test can call it rather than re-implementing the guard. A
 * webview has no `stdout`: unguarded, this threw on the FIRST streamed token,
 * so streaming died immediately even though the constructor had succeeded.
 */
export function writeTokenToStdout(token: string): void {
  if (typeof process !== 'undefined' && process.stdout) {
    process.stdout.write(token);
  }
}

/** Prints an answer as it arrives. `end()` ends its last line, so that what follows, in a pipe too, starts a new one. */
function answerPrinter() {
  let open = false;
  return {
    write: (token: string) => {
      writeTokenToStdout(token);
      if (token) open = !token.endsWith('\n');
    },
    end: () => {
      if (open) writeTokenToStdout('\n');
      open = false;
    },
  };
}

/**
 * Terminal reason for the most recent agent run, mirroring Python's
 * `Agent.last_stop_reason`. Lets callers distinguish a completed run from a
 * truncated one instead of both looking identical.
 */
export type StopReason =
  | 'completed'
  /** A limit ended the work, and the text is what there was: `maxIterations`, a loop, or a limit of `autonomy`. */
  | 'max_steps'
  | 'cancelled'
  /** `maxExecutionTime` was used up. */
  | 'timeout'
  | 'error'
  /** The model's token limit cut the answer; the text is what there was. */
  | 'length_truncated'
  /** The provider withheld all or part of the answer. */
  | 'content_filtered'
  /** A person has to approve a tool first: see `onApproval`. */
  | 'suspended';

/**
 * A single conversation message, as stored on the Agent.
 *
 * This is the shape returned by {@link Agent.getHistory} and accepted by
 * {@link Agent.setHistory}. It carries the tool context (`tool_calls`,
 * `tool_call_id`) so a saved conversation round-trips without silently
 * dropping tool calls or their results — persisting `getHistory()` output is
 * the intended way to save a chat for later restoration.
 */
export interface AgentMessage {
  /** The provider role. A restored message with any other value is rejected. */
  readonly role: 'system' | 'user' | 'assistant' | 'tool';
  /** Text content. `null` on an assistant turn that only called tools. */
  readonly content: string | null;
  /** Present on an assistant turn that called tools. */
  readonly tool_calls?: ReadonlyArray<{
    id: string;
    type: string;
    function: { name: string; arguments: string };
  }>;
  /** Present on a tool turn; pairs it to the `tool_calls` entry above. */
  readonly tool_call_id?: string;
  /**
   * The tool's name, present on a `tool` turn. Required so the AI SDK adapter
   * (`toAISDKPrompt`) can set a non-empty `toolName` on the tool-result part —
   * without it, a restored tool history sent to a non-OpenAI provider is
   * rejected. The live tool loop already records this (`processToolCalls`); it
   * must survive the getHistory/setHistory round-trip too.
   */
  readonly name?: string;
}

/**
 * The duck-type Python's `Agent.execute` looks for: `hasattr(task, 'description')`
 * (praisonaiagents/agent/execution_mixin.py). A {@link Task} satisfies it, and
 * so does any plain object carrying a `description` string.
 */
export interface AgentTaskLike {
  description?: string | null;
  [key: string]: unknown;
}

/**
 * What {@link Agent.execute} accepts as its task.
 *
 * {@link Task} is listed alongside {@link AgentTaskLike} because a class
 * instance gets no implicit index signature in TypeScript, so a real `Task`
 * would not satisfy `AgentTaskLike` -- and `agent.execute(task)`, the exact
 * call this method exists to support, would fail to compile.
 */
export type AgentExecuteTask = string | AgentTaskLike | Task;

/**
 * The prompt {@link Agent.execute} runs, resolved exactly as Python resolves it:
 * `task.description` when present, else the string, else `str(task)`. An absent
 * task falls back to the agent's own instructions (Python's `start(prompt=None)`
 * rule), which is what `execute()` with no argument has always done here.
 */
function resolveExecutePrompt(task: AgentExecuteTask | null | undefined, instructions: string): string {
  if (task === undefined || task === null) return instructions;
  if (typeof task === 'string') return task;
  const description = (task as AgentTaskLike).description;
  if (typeof description === 'string') return description;
  return String(task);
}

/**
 * Errors that survive `errorsAsNull`, mirroring the ones Python's `Agent.chat`
 * re-raises rather than collapsing to `None`
 * (praisonaiagents/agent/chat_mixin.py: `except ToolExecutionError: raise`,
 * `except BudgetExceededError: raise`, `except InterruptedError: raise`).
 *
 * Matched by `name` rather than `instanceof` so this stays a pure-value check:
 * every class here already sets its own `name`, and importing them would put
 * more of the error module on the browser bundle graph for no benefit.
 */
const TERMINAL_CHAT_ERROR_NAMES = new Set([
  'AbortError',
  'BudgetExceededError',
  'InterruptedError',
  'ModelRequestBlocked',
  'RunSuspendedError',
  'ToolExecutionError',
]);

/** True when `error` must reject even though the caller asked for `null`. */
function isTerminalChatError(error: unknown, signal: AbortSignal | undefined): boolean {
  // A cancelled run is not a failed one: swallowing it would make an aborted
  // turn indistinguishable from a model that returned nothing.
  if (signal?.aborted) return true;
  const name = (error as { name?: unknown } | null | undefined)?.name;
  return typeof name === 'string' && TERMINAL_CHAT_ERROR_NAMES.has(name);
}

/** Chained prior output as one string; an array is joined with blank lines. */
function joinContext(context: string | string[] | null | undefined): string | undefined {
  if (context === undefined || context === null) return undefined;
  if (Array.isArray(context)) {
    const parts = context.filter((c): c is string => typeof c === 'string' && c.length > 0);
    return parts.length > 0 ? parts.join('\n\n') : undefined;
  }
  return context;
}

/**
 * Discriminated union emitted by {@link Agent.streamEvents}.
 *
 * Mirrors Python's `StreamEvent` channel (praisonaiagents streaming/events.py):
 * structured information travels here while {@link Agent.stream} yields plain
 * text tokens. `text` carries an incremental delta; `finish` carries the full
 * response; `error` carries a thrown error.
 */
export type AgentEvent =
  /**
   * A piece of the answer. `provisional` marks text that may still be replaced:
   * by a `retry` (reflection, or guardrails with `maxGuardrailRetries`), or by the
   * structured answer in `finish` (`outputSchema`, `outputJson`).
   */
  | { type: 'text'; delta: string; provisional?: true }
  /**
   * The answer shown so far is withdrawn and a new one follows: a guardrail
   * rejected it, or reflection improved it. Drop the text since the last tool
   * result. `text` is what stays: all the text shown before that.
   */
  | { type: 'retry'; reason: string; text: string }
  /**
   * A tool is about to run. `callId` is the provider's id for this invocation
   * and is the ONLY key that may pair a result to its call -- matching by
   * position holds only while exactly one call is ever in flight, and silently
   * attributes the wrong output the moment that stops being true.
   */
  | { type: 'tool_call'; callId: string; name: string; args: Record<string, unknown> }
  /**
   * A tool finished. `ok` is the only signal of success: never infer it from a
   * non-empty `output`, because a tool that failed with a message looks
   * identical to one that succeeded with one.
   */
  | { type: 'tool_result'; callId: string; name: string; ok: boolean; output: string }
  /**
   * What the model has written so far of an answer to a schema in `output`, as data, for a form or a
   * list that fills while it writes. It is NOT checked: fields may be missing, cut short or wrong, and the
   * run can still fail. Only `output` of `finish` is the answer. Each one replaces the one before it: a
   * second attempt begins again with less. Do not change it, its finished parts come back in the next one.
   * Only OpenAI and compatible servers, with streaming on; other models give `finish` alone.
   */
  | { type: 'partial'; partial: unknown }
  /** The answer; `output` is its checked value when the call gave a schema as `output`. */
  | { type: 'finish'; text: string; output?: unknown }
  | { type: 'error'; error: Error };

/** `any` for `any`: a subclass whose `start()` gives a string, written before outcomes existed, still compiles. */
type Ended<TAnswer> = 0 extends 1 & TAnswer ? any : EndedRun<TAnswer>;

/** {@link AgentRunOptions}. `TMaybe` is open for the reason that `TYes` of {@link WithOutcome} is. */
type MaybeOutcome<TMaybe extends boolean> = Omit<AgentRunOptions, 'returnOutcome'> & { returnOutcome?: TMaybe };

/** The options (and connection names) that an Agent does not keep under their own name. */
const KEPT_ELSEWHERE = /^(?:output|model|fetch|stream|approval|maxBudget|onBudgetExceeded|db|telemetry|knowledge|rules|web|context|skills|memory|retry|api_?[kK]ey|base_?(?:URL|Url|url)|api_?[bB]ase)$/;

// Loaded with the first turn that needs them, and kept: `import()` of a loaded module still costs a few microseconds.
let typedOutput: typeof import('./loop/typed-output') | undefined;
let instructionFiles: typeof import('./project-instructions') | undefined;
let attachedTools: typeof import('./features/attached-tools') | undefined;
let durableRuns: typeof import('./loop/durable') | undefined;

/** Tells functions of one name apart. */
const functionIds = new WeakMap<Function, number>();
let functionsSeen = 0;
function functionId(fn: Function): number {
  if (!functionIds.has(fn)) functionIds.set(fn, ++functionsSeen);
  return functionIds.get(fn)!;
}

/**
 * Wrap `fetch` so JSON chat-completion bodies gain extra fields (reasoning_effort,
 * seed, max_tokens). OpenAIService exposes no hook for provider-specific body
 * params, and every OpenAI-compatible request passes through this one seam, so
 * the fields reach streaming and non-streaming calls alike. Returns undefined
 * when no fetch implementation is available (nothing can be wrapped).
 */
function wrapFetchWithBodyExtras(
  base: typeof fetch | undefined,
  extras: (model?: string) => Record<string, unknown>
): typeof fetch | undefined {
  const underlying = base ?? (typeof globalThis.fetch === 'function' ? globalThis.fetch.bind(globalThis) : undefined);
  if (!underlying) return undefined;
  const wrapped = async (input: any, init?: any) => {
    if (init && typeof init.body === 'string' && Object.keys(extras()).length > 0) {
      try {
        const parsed = JSON.parse(init.body);
        const url = String(input?.url ?? input);
        // The Responses API has other names for the same fields.
        const toResponses = /\/responses(?:\?|$)/.test(url);
        // A body that AWS has signed must stay as it is.
        const signed = /^AWS4-/.test(new Headers(init.headers).get('authorization') ?? '');
        if (parsed && !signed && (toResponses || Array.isArray(parsed.messages))) {
          const fields = extras(parsed.model);
          const isOpenAI = isOpenAIHost(url);
          const body = toResponses
            ? (await import('../llm/openai-responses')).withChatFields(parsed, fields, isOpenAI)
            : withOpenAISettings(parsed, fields, isOpenAI);
          // The client measured the body before the fields were added, and a
          // stale length fails the request. The transport sets the right one.
          const headers = new Headers(init.headers);
          headers.delete('content-length');
          init = { ...init, headers, body: JSON.stringify(body) };
        }
      } catch {
        // Not a JSON body: leave it untouched.
      }
    }
    return underlying(input, init);
  };
  return wrapped as typeof fetch;
}

let saidBuiltIn = false;

/** Said once. An option that seems to work and does not is worse than one that is missing. */
function warnAboutAISDKSetting(): void {
  if (saidBuiltIn || !/^ai-?sdk$/i.test(getEnv('PRAISONAI_BACKEND') ?? '')) return;
  saidBuiltIn = true;
  void Logger.warnAlways(
    'PRAISONAI_BACKEND=ai-sdk does not change an Agent on an OpenAI model: it keeps its built-in client. ' +
    "To use the AI SDK, pass a model object: llm: openai('gpt-6-luna'), with openai from '@ai-sdk/openai'."
  );
}

const toldAboutTemperature = new WeakSet<object>();

/** Said once for each agent: the answers get worse, and nothing else shows why. */
function warnAboutReasoning(agent: Agent, model: string): void {
  if (toldAboutTemperature.has(agent)) return;
  toldAboutTemperature.add(agent);
  void Logger.warnAlways(
    `Agent ${agent.name}: ${model} takes a temperature only without reasoning, so its reasoning is off. ` +
    "Leave out `temperature` to let it reason, or set reasoningEffort: 'off' to keep it so."
  );
}

type ResolvedRetryConfig = Required<Omit<AgentRetryConfig, 'shouldRetry'>> & Pick<AgentRetryConfig, 'shouldRetry'>;

function resolveRetryConfig(retry: boolean | AgentRetryConfig | undefined): ResolvedRetryConfig | undefined {
  if (retry === undefined || retry === false) return undefined;
  const cfg = retry === true ? {} : retry;
  return {
    maxRetries: cfg.maxRetries ?? 3,
    baseDelay: cfg.baseDelay ?? 5,
    maxDelay: cfg.maxDelay ?? 120,
    jitterRatio: cfg.jitterRatio ?? 0.5,
    shouldRetry: cfg.shouldRetry,
  };
}

/**
 * An `outputPydantic` value as JSON Schema: any schema that a tool takes too.
 * Anything else is reported as not honoured and ignored.
 */
function toJsonSchema(schema: any): Record<string, any> | undefined {
  if (isSchemaObject(schema) || looksLikeJsonSchema(schema)) return jsonSchemaOf(schema);
  notYetHonoured('Agent.chat', 'outputPydantic', 'Pass a JSON Schema, an object with toJSONSchema(), or a zod schema.');
  return undefined;
}

/**
 * An AI agent: give it instructions, and tools if it needs them, then ask it something.
 *
 * ```typescript
 * const getWeather = (city: string) => `Sunny in ${city}`;
 * const agent = new Agent({ instructions: 'You report the weather', tools: [getWeather] });
 * const answer = await agent.start('Weather in Paris?', { temperature: 0 });
 * for await (const text of agent.stream('And tomorrow?')) process.stdout.write(text);
 * ```
 *
 * It remembers the conversation: use one Agent for each person. {@link AgentOptions} are the options
 * of the agent, {@link RunOptions} those of one call.
 */
export class Agent {
  private instructions: string;
  public name: string;
  /**
   * Python parity: `Agent.role` (`role or "Assistant"`). Python always
   * materialises role/goal/backstory and exposes them via `to_dict()` and
   * `__repr__`; TypeScript used to read them once to build `instructions` and
   * then drop them, so `agent.role` was `undefined` where Python said
   * `"Assistant"`, and anything deriving text from them (a handoff's tool
   * description) had nothing to read.
   */
  public readonly role: string;
  /** Python parity: `Agent.goal` (`goal or instructions or "Help the user with their tasks"`). */
  public readonly goal: string;
  /** Python parity: `Agent.backstory` (`backstory or instructions or "I am an AI assistant"`). */
  public readonly backstory: string;
  private verbose: boolean;
  /** Resolved from `output` and `verbose`. */
  private _output: AgentOutput;
  /** Role, goal and backstory given next to `instructions`. */
  private _persona?: string;
  private pretty: boolean;
  private llm: string;
  private markdown: boolean;
  private streamEnabled: boolean;
  private _llmService!: OpenAIService;
  /** The OpenAI client; while hooks wait for model calls, one that runs them. */
  private get llmService(): OpenAIService {
    return hookedModel(this, this.llm, this._llmService);
  }
  private tools?: any[];
  private outputSchema?: Record<string, any>;
  private outputSchemaName: string = 'response';
  // Without a prototype: a model may ask for a tool named `toString`.
  private toolFunctions: Record<string, Function> = Object.create(null);
  private approvalManager?: ApprovalManager;
  private maxIterations: number;
  private maxExecutionTime?: number;
  private maxToolCallsPerTurn: number;
  private outputContinuation: boolean | number;
  /** Counts every model call's usage; capped by `maxBudget`/`onBudgetExceeded`. */
  private _budget!: AgentBudget;
  /**
   * Terminal reason for the most recent run (mirrors Python's
   * `Agent.last_stop_reason`). `null` until the agent has run at least once.
   */
  public lastStopReason: StopReason | null = null;
  /** Id of the latest run in the journal, with `durable` (Python `last_durable_run_id`). */
  public declare lastDurableRunId?: string;
  /** Each step of a run is written down before it is acted on. */
  readonly durable: boolean;
  /** The file of `durable`. */
  readonly journalPath?: string;
  /** Whether a run waits for an approval, or ends and goes on later. */
  readonly onApproval: 'wait' | 'suspend';
  /**
   * Text the agent last produced, for {@link Agent.getResult}. `null` until the
   * agent has completed a turn; set by {@link Agent.runTurn}, which every
   * public entry point (start, chat, execute, stream, streamEvents) goes
   * through.
   */
  private _lastResult: string | null = null;
  private dbAdapter?: DbAdapter;
  // Made when first read: Cloudflare Workers allow no random values while a module loads, and an agent may be made there.
  private _sessionId?: string;
  private _runId?: string;
  /** Given a `sessionId` and no `db`: the conversation is kept in files. */
  /** `'say'`: kept in files without being asked to, so the user is told where. */
  private _sessionFiles: boolean | 'say';
  /** Set when no name was given. It differs in every process, so nothing saved may depend on it. */
  private _generatedName?: string;
  private readonly attribution: boolean;
  /** No `runId` was given: each recorded turn is a run of its own. */
  private _ownRunId: boolean;
  private _runRecorded = false;
  private messages: Array<{ role: string; content: string | null; tool_calls?: any[]; tool_call_id?: string; name?: string }> = [];
  private dbInitialized: boolean = false;
  /** The restore in flight, so turns that start together restore once. */
  private _dbRestore?: Promise<void>;
  /** Set once the saved session could not be read, so the next turn tries again: ids of the rows saved since that are in `messages`. */
  private _savedUnrestored?: Set<string>;
  /** Time of the last saved answer. */
  private _lastSavedAt = 0;
  private historyLimit: number;
  private autoRestore: boolean;
  private autoPersist: boolean;
  private cache: boolean;
  private cacheTTL: number;
  private responseCache: Map<string, { response: string; stopReason?: StopReason; timestamp: number }> = new Map();
  private toolCallListeners?: Set<(name: string, args: Record<string, unknown>) => void>;
  /** The `telemetry` option. */
  readonly telemetryEnabled?: boolean;
  private signal?: AbortSignal;
  
  // AI SDK backend support
  private _backend: LLMProvider | null = null;
  private _backendPromise: Promise<BackendResolutionResult> | null = null;
  /** The model object passed as `llm`/`model`, used instead of resolving a backend. */
  private _modelObject?: LLMProvider;
  /** The model object as it was given, for the agent that the built-in `runtime` makes. */
  private declare _modelInput?: AgentModelInput;
  private _backendSource: 'ai-sdk' | 'native' | 'custom' | 'legacy' = 'legacy';
  private _useAISDKBackend: boolean = false;
  // Per-agent credentials. When a bare claude-*/gemini-* name routes to the
  // AI-SDK backend, this key must reach resolveBackend() too -- otherwise the
  // caller who passed apiKey (and no provider env var) authenticates on the
  // OpenAI path but not on the one their model actually takes.
  private _apiKey?: string;
  private _baseURL?: string;
  private _fetch?: typeof fetch;
  /** `_fetch` without this agent's own body fields, for another agent that uses its credentials. */
  private _plainFetch?: typeof fetch;
  /** The caller's `fetch`, without the headers of `auth`. */
  private _ownFetch?: typeof fetch;
  /** Set while the agent asks another provider than the one its key and address are for. */
  private declare _home?: Home;
  /** True when the outgoing fetch is wrapped so body extras (seed, reasoning_effort) can be injected. */
  private _fetchWrapped: boolean = false;
  /** Whether the caller chose the model explicitly (AgentTeam only overrides an implicit default). */
  private _llmExplicit: boolean;
  /** `llm.temperature`. Undefined sends none, so the model's own default counts, as in Python. */
  private defaultTemperature?: number;
  private defaultMaxTokens?: number;
  /** Python `task_name`/`task_description`/`task_id` of the most recent turn. */
  private _taskContext?: TaskContext;
  /** Resolved from `backend`/`runOn`: the managed runtime the whole agent runs on. */
  private _managedBackend?: ManagedBackendLike;
  /** Resolved from `toolsRunOn`: where this agent's tool calls execute. */
  private _toolPlace?: ToolPlaceLike;
  // Private names stay those of 1.13.0, or are ones that a subclass is not likely to have for itself.
  /** Resolved from `reflection`: the self-critique loop's settings. */
  private _reflectionConfig?: ReflectionConfig;
  /** Resolved from `templates`: system/prompt/response wrappers. */
  private _templates?: TemplateConfig;
  /** Resolved from `toolSearch`: progressive tool disclosure settings. */
  private _toolSearchConfig?: ToolSearchConfig;
  /** Tool names the configured `toolsets` resolved to (validated in the constructor). */
  private _toolsetToolNames: string[] = [];
  /** Resolved from `learn`, or `undefined` when off. */
  private _learnConfig?: Learning;
  /** Resolved from `toolConfig`: timeout, retry, output budget, global-tool lookup. */
  private _toolConfig?: ToolConfig;
  /** Resolved from `autonomy`: how much the agent may do without asking. */
  private _autonomyConfig?: AutonomyConfig;
  /** Spots the model repeating itself, so a loop costs 3 calls rather than the whole budget. */
  private _doomLoop?: DoomLoopTracker;
  /** The files before each run, once `autonomy.snapshot` saved some. */
  private _fileHistory?: FileHistory;
  /** Where the state of `runGoal()` is kept. */
  private _goalStore?: GoalStore;
  /** Resolved from `selfImprove`: the post-task skill review. */
  private _selfImprove?: SelfImproveConfig;
  /** Skills the most recent review turn proposed. */
  public lastSkillProposals: SkillProposal[] = [];
  /** Resolved from `messageSteering`: the live-guidance queue, or `undefined` when off. */
  private _messageSteering?: MessageSteeringProtocol;
  /** Resolved from `sandbox`: where `executeCode()` runs, or `undefined` when unset. */
  private _sandboxConfig?: AgentSandboxConfig;
  /** Runners cached per sandbox type: a fresh one per call would restart a container each time. */
  private _sandboxRunners?: Map<string, SandboxRunner>;
  /** Resolves once, on the first turn: the subscription credentials `auth` names. */
  private _authPromise?: Promise<void>;
  /** Resolved from `runtime`: the runtime each turn is delegated to. */
  private _runtime?: ResolvedAgentRuntime;
  /** Every critique made during the most recent turn (Python `display_self_reflection`). */
  public lastReflections: ReflectionRound[] = [];

  // ---- Python-parity options: wired ----
  /** Python parity: handoffs (Optional[List[Union['Agent', 'Handoff']]]). Registered as transfer tools. */
  readonly handoffs: Handoff[] = [];
  /** Python parity: planning (Optional[Union[bool, str, 'PlanningConfig']]). */
  readonly planning: boolean | string | PlanningAgentConfig;
  /** The plan produced for the most recent turn when `planning` is enabled. */
  public lastPlan: Plan | null = null;
  /** How the most recent run of several turns ended, also when it was cancelled. */
  public lastAutonomyResult: AutonomyResult | null = null;
  /** Python parity: reasoning_effort (Optional[str]). */
  readonly reasoningEffort?: string;
  private _llmConfig?: LLMConfig;
  /** Resolved from `memory`. A file, database or server is opened on the first turn. */
  private _memorySource?: AgentMemory;
  /** Resolved from `knowledge`. Its sources are loaded on the first turn. */
  private _knowledgeInput?: ResolvedKnowledge;
  private _rag?: Promise<RAG>;
  private guardrails: Guardrail[] = [];
  private maxGuardrailRetries: number = 0;
  private rules?: RulesManager;
  /** Instruction files of the project; `null` once it is known that there are none, or that none are wanted. */
  private _projectInstructions?: ProjectInstructions | null;
  private _instructionFiles?: ProjectInstructionsConfig;
  private hooks?: HooksManager;
  private contextManager?: ContextManager;
  /** Set with `context`, and once the provider refused a request as too long. */
  private _window?: ConversationWindow;
  private _skillsInput?: SkillsInput;
  private _webInput?: WebInput;
  private _toolsLoading?: Promise<void>;
  private _skillsPrompt?: string;
  private _skillsLoading?: Promise<void>;
  private retryConfig?: ResolvedRetryConfig;

  // ---- Python-parity options: accepted with a parity notice ----
  /** Python parity: auth (Optional[str]). */
  readonly auth?: string;
  /** Python parity: toolsets (Optional[List[str]]). */
  readonly toolsets?: string[];
  /** Python parity: reflection (Optional[Union[bool, str, 'ReflectionConfig']]). */
  readonly reflection?: boolean | string | Record<string, unknown>;
  /** Python parity: autonomy (Optional[Union[bool, str, Dict[str, Any], 'AutonomyConfig']]). */
  readonly autonomy?: boolean | string | Record<string, unknown>;
  /** Python parity: templates (Optional[Union[Dict[str, Any], 'TemplateConfig']]). */
  readonly templates?: Record<string, unknown>;
  /** Python parity: self_improve (Optional[Union[bool, str, 'SkillReviewProtocol']]). */
  readonly selfImprove: boolean | string | Record<string, unknown>;
  /** Python parity: tool_config (Optional[Union[bool, 'ToolConfig']]). */
  readonly toolConfig?: boolean | Record<string, unknown>;
  /** Python parity: learn (Optional[Union[bool, str, Dict[str, Any], 'LearnConfig']]). */
  readonly learn?: boolean | string | Record<string, unknown>;
  /** Python parity: backend (Optional[Any]). */
  readonly backend?: unknown;
  /** Python parity: run_on (Optional[Union['ManagedRuntime', str]]). */
  readonly runOn?: string | ManagedBackendLike | Record<string, unknown>;
  /** Python parity: tools_run_on (Optional[Union['ToolPlace', str, Any]]). */
  readonly toolsRunOn?: string | ToolPlaceLike | Record<string, unknown>;
  /** Python parity: runtime (Optional[Union[bool, str, Dict[str, Any], 'AgentRuntimeConfig', 'RuntimeConfig']]). */
  readonly runtime?: boolean | string | Record<string, unknown> | AgentRuntimeProtocol | RuntimeConfig;
  /** Python parity: tool_search (Optional[Union[bool, str, Dict[str, Any], 'ToolSearchConfig']]). */
  readonly toolSearch: boolean | string | Record<string, unknown>;
  /** Python parity: message_steering (Optional[Union[bool, 'MessageSteeringProtocol']]). */
  readonly messageSteering: boolean | Record<string, unknown>;
  /** Python parity: sandbox (Optional[Union[bool, 'SandboxConfig']]). */
  readonly sandbox?: boolean | string | Record<string, unknown>;

  constructor(config: AgentOptions) {
    config = withOutputSettings(config);
    const parts: string[] = [];
    if (config.role) parts.push(`You are a ${config.role}.`);
    if (config.goal) parts.push(`Your goal is: ${config.goal}`);
    if (config.backstory) parts.push(`Background: ${config.backstory}`);
    const persona = parts.join('\n');
    // Build instructions from either simple or advanced mode
    if (config.instructions) {
      this.instructions = config.instructions;
      if (persona) this._persona = persona;
    } else if (persona) {
      this.instructions = persona;
    } else {
      this.instructions = 'You are a helpful AI assistant.';
    }

    // Python parity (agent.py: the `if instructions:` / `else` branches). Kept
    // as stored fields, not just constructor locals, so `agent.role` reads back
    // the same value Python reports.
    this.role = config.role || 'Assistant';
    if (config.instructions) {
      this.goal = config.goal || config.instructions;
      this.backstory = config.backstory || config.instructions;
    } else {
      this.goal = config.goal || 'Help the user with their tasks';
      this.backstory = config.backstory || 'I am an AI assistant';
    }

    this.name = config.name || (this._generatedName = `Agent_${Math.random().toString(36).substr(2, 9)}`);
    this._output = resolveOutput(config.output, config.verbose);
    this.verbose = this._output.logs !== 'none';
    this.pretty = config.pretty ?? getEnv('PRAISON_PRETTY') === 'true';
    // `model` is the canonical name (Python parity); `llm` may be a string or an
    // LLMConfig whose apiKey/baseURL/temperature/maxTokens are honoured too.
    // Either may also be a model object, which then answers every turn itself.
    const fromModel = resolveModelInput('model', config.model, () => this.modelObjectSettings());
    const fromLlm = resolveModelInput('llm', config.llm, () => this.modelObjectSettings());
    const llmConfig: LLMConfig | undefined = fromModel.config ?? fromLlm.config;
    const llmName = fromLlm.name;
    this._modelObject = fromModel.name ? fromModel.provider : fromLlm.provider;
    if (this._modelObject) setHidden(this, { _modelInput: fromModel.name ? fromModel.object : fromLlm.object });
    // Python parity (`Agent._resolve_default_model`): an unnamed model is
    // resolved from whichever provider credential is actually present, so a
    // user holding only ANTHROPIC_API_KEY gets a Claude model rather than an
    // OpenAI default that cannot authenticate.
    // `auth` is validated before the model is chosen: an unknown subscription
    // provider must fail here, not at request time where the surrounding
    // error handling would turn it into API-key billing (Python agent.py:2093).
    if (config.auth !== undefined) assertAuthProviderRegistered(config.auth);
    // A subscription seat is tied to one vendor, so an unnamed model must not
    // default to OpenAI and ship the provider's OAuth token to the wrong
    // endpoint (Python `_AUTH_DEFAULT_MODELS`).
    const authModel = config.auth !== undefined && llmName === undefined && config.model === undefined
      ? authDefaultModel(config.auth)
      : undefined;
    this.llm = fromModel.name || llmName || authModel || resolveDefaultModel();
    // auth= pins the vendor too, so it counts as an explicit choice.
    this._llmExplicit = config.model !== undefined || config.llm !== undefined || config.auth !== undefined;
    this.defaultTemperature = llmConfig?.temperature;
    this.defaultMaxTokens = llmConfig?.maxTokens;
    setHidden(this, { _llmConfig: llmConfig });
    this.markdown = config.markdown ?? true;
    this.streamEnabled = config.stream ?? true;
    // NOTE: this.tools is rebuilt below from a snapshot of config.tools —
    // aliasing the caller's array while definitions are pushed into it
    // corrupted the list (raw functions + duplicate definitions were sent to
    // the API).
    this.tools = undefined;
    this.outputSchema = config.outputSchema;
    this.outputSchemaName = config.outputSchemaName || 'response';
    this.approvalManager = resolveApprovalOption(config.approval);
    this.maxIterations = config.maxIterations ?? 20;
    this.maxExecutionTime = resolveTimeLimit(config.maxExecutionTime);
    this.maxToolCallsPerTurn = config.maxToolCallsPerTurn ?? 10;
    this.outputContinuation = config.outputContinuation ?? true;
    this._budget = resolveBudget(this.name, config.maxBudget, config.onBudgetExceeded ?? 'stop');
    this.dbAdapter = config.db;
    // JavaScript may pass a number, and 0 is one.
    const sessionId = String(config.sessionId ?? '');
    this._sessionId = sessionId || undefined;
    this._sessionFiles = !!sessionId && !config.db && (config.autoPersist === undefined ? 'say' : true);
    this._runId = config.runId || undefined;
    this.attribution = config.attribution ?? false;
    this._ownRunId = !config.runId;
    this.historyLimit = config.historyLimit ?? 100;
    this.autoRestore = config.autoRestore ?? true;
    this.autoPersist = config.autoPersist ?? true;
    this.cache = config.cache ?? false;
    this.cacheTTL = config.cacheTTL ?? 3600;
    this.telemetryEnabled = config.telemetry;
    this.signal = config.signal;
    this.durable = config.durable ?? false;
    this.journalPath = config.journalPath;
    this.onApproval = config.onApproval ?? 'wait';

    // Python-parity options with a non-null Python default.
    this.planning = config.planning ?? false;
    this.selfImprove = config.selfImprove ?? false;
    this.toolSearch = config.toolSearch ?? false;
    this.messageSteering = config.messageSteering ?? false;
    this.auth = config.auth;
    this.toolsets = config.toolsets;
    this.reflection = config.reflection;
    this.autonomy = config.autonomy;
    this.templates = config.templates;
    this.toolConfig = config.toolConfig;
    this.learn = config.learn;
    this.backend = config.backend;
    this.runOn = config.runOn;
    this.toolsRunOn = config.toolsRunOn;
    this.runtime = config.runtime;
    this.sandbox = config.sandbox;
    this.reasoningEffort = config.reasoningEffort;

    // Per-agent credentials, resolved before the model so configureModel()
    // (also used by AgentTeam's default model) sees them.
    // (Plain assignments, not `??`: an LLMConfig fallback is not a default the
    // parity checker should read as one.)
    const { apiKey, baseURL } = connectionOf(config);
    setHidden(this, { _apiKey: apiKey, _baseURL: baseURL });
    if (this._apiKey === undefined) this._apiKey = llmConfig?.apiKey;
    if (this._baseURL === undefined) this._baseURL = llmConfig?.baseURL;
    this._plainFetch = this._ownFetch = config.fetch;
    this.wrapFetch();
    this.retryConfig = resolveRetryConfig(config.retry);
    this.configureModel(this.llm);

    // Configure logging
    Logger.agentMade(this.verbose);
    Logger.setPretty(this.pretty);

    // Process tools array - handle both tool definitions and functions.
    if (config.tools) {
      const processed = this.processToolInputs(config.tools, []);
      if (processed.length > 0) {
        (this.tools ??= []).push(...processed);
      }
    }

    // Register directly provided tool functions if any
    if (config.toolFunctions) {
      for (const [name, func] of Object.entries(config.toolFunctions)) {
        const described = this.tools?.find((tool) => tool.type === 'function' && tool.function?.name === name);
        // Next to a flat definition, a function that takes the values themselves got them too.
        const named = !described || wasFlat(described) ? namedFunctionTool(name, func) : undefined;
        this.registerToolFunction(name, named?.run ?? func);
        if (named && !described) (this.tools ??= []).push(named.definition);
      }
    }
    for (const tool of pluginTools) {
      if (!this.hasToolDefinition(tool.name)) (this.tools ??= []).push(...this.processToolInputs([tool], []));
    }

    this.initialiseParityOptions(config);
    registerScopedAgent(this);
  }

  private get sessionId(): string { return this._sessionId ??= this.generateSessionId(); }
  private set sessionId(id: string) { this._sessionId = id; }
  private get runId(): string { return this._runId ??= randomUUID(); }
  private set runId(id: string) { this._runId = id; }

  private ids(): { agentId: string; runId: string; sessionId: string } {
    return { agentId: this.name, runId: this.runId, sessionId: this.sessionId };
  }

  private attributedFetch(): typeof fetch | undefined {
    return this.attribution ? fetchWithAttribution(this._plainFetch, () => this.ids()) : this._plainFetch;
  }

  private modelObjectSettings() {
    return {
      maxTokens: () => this.defaultMaxTokens,
      headers: () => this.attribution ? attributionHeaders(this.ids()) : undefined,
    };
  }

  /** @internal The clients of a copy are those of the original, which send the ids of the original. */
  attributeOwnRequests(): void {
    if (!this.attribution) return;
    if (this._modelObject && isAISDKModelObject(this._modelInput)) {
      this._modelObject = resolveModelInput('model', this._modelInput, () => this.modelObjectSettings()).provider;
    }
    this.wrapFetch();
    this.configureModel(this.llm);
  }

  private wrapFetch(): void {
    const base = this.attributedFetch();
    this._fetch = wrapFetchWithBodyExtras(base, (model) => this.requestExtras(model));
    this._fetchWrapped = this._fetch !== undefined;
    if (!this._fetchWrapped) this._fetch = this._plainFetch;
  }

  /**
   * Point the agent at `modelName`: pick the provider path (OpenAI-compatible
   * vs AI SDK) and rebuild the OpenAI service. Used by the constructor and by
   * {@link Agent.applyDefaultModel}.
   */
  private configureModel(modelName: string): void {
    this.llm = modelName;
    // Parse model string to extract provider and model ID.
    //
    // This was a private copy of the parsing rule that defaulted EVERY
    // slash-less name to OpenAI -- so `new Agent({ llm:
    // 'claude-3-5-sonnet-latest' })` sent an OpenAI-format request, with
    // OpenAI-format tools, to the OpenAI endpoint. Not a dropped tool: the
    // whole call went to the wrong vendor, surfacing as model-not-found or
    // as a confusing bill. parseModelString already infers anthropic from a
    // `claude-` prefix and google from `gemini-`, so there is one rule now
    // rather than two that disagree.
    //
    // A custom baseURL is the exception, deliberately: pointing at an
    // OpenAI-compatible proxy that serves `claude-*` is a real deployment,
    // and prefix inference would route it away from the endpoint the caller
    // explicitly asked for.
    const hasCustomEndpoint = this._baseURL !== undefined && this._baseURL !== '';
    const parsed = hasCustomEndpoint && !modelName.includes('/')
      ? { providerId: 'openai', modelId: modelName }
      : parseModelString(modelName);
    const providerId = parsed.providerId;
    const modelId = parsed.modelId;

    // For OpenAI, use OpenAIService directly for backward compatibility
    // For other providers, we'll use the AI SDK backend via getBackend()
    this._useAISDKBackend = providerId !== 'openai';
    this._backend = null;
    this._backendPromise = null;
    if (this._modelObject) {
      this._useAISDKBackend = true;
      this._backend = this.meteredProvider(this.withoutOwnRetries(this._modelObject), modelName);
      this._backendSource = 'custom';
    }
    this._llmService = this.openAIService(modelId);
  }

  /** An OpenAIService on this agent's credentials, counted and capped by the budget. */
  private openAIService(modelId: string): OpenAIService {
    const budget = this._budget;
    const service = new OpenAIService(modelId, {
      apiKey: this._apiKey,
      baseURL: this._baseURL,
      api: this._llmConfig?.api,
      fetch: this._fetch,
      ...(this.retryConfig ? { maxRetries: 0 } : {}),
      // Each turn reads the finish reason of its own calls (`lastStopReason`).
      onFinish: () => {},
      onUsage: (usage) => budget.add(modelId, usage),
      beforeRequest: ensureSharedBudget,
      onUncounted: noteUncounted,
      warnUncounted: budget.capped,
    });
    // Usage arrives through onUsage; the proxy only refuses and settles.
    return budget.capped ? budget.meter(service, modelId, { readUsage: false }) : service;
  }

  /** With `retry` set the agent counts the tries, so a client must not add its own. */
  private withoutOwnRetries(provider: LLMProvider): LLMProvider {
    return (this.retryConfig && provider.withMaxRetries?.(0)) || provider;
  }

  /** Count a provider's calls, and cap them by `maxBudget` when set. */
  private meteredProvider(provider: LLMProvider, model: string): LLMProvider {
    const metered = this._budget.meter(provider, billedName(model));
    return withModelSettings(metered, () => this.modelSettings());
  }

  /**
   * Adopt `model` when the agent was constructed without an explicit
   * `llm`/`model` (Python parity: AgentTeam's `llm`/`model` is the default for
   * member agents). Returns whether the model was applied.
   */
  applyDefaultModel(model: string): boolean {
    if (this._llmExplicit) return false;
    this.configureModel(model);
    return true;
  }

  /**
   * Push the OpenAI definition of each tool into `sink` and register what it runs.
   * The input list is only read, so it may be the caller's own. With `functions` the tools belong to one turn.
   */
  private processToolInputs(tools: AgentTools, sink: any[], functions?: Record<string, Function>): any[] {
    for (const { name, definition, run, tool } of normalizeTools(tools)) {
      if (run) {
        if (tool) toolObjects.set(run, tool);
        if (functions) functions[name] = run;
        else this.registerToolFunction(name, run);
      }
      sink.push(definition);
    }
    return sink;
  }

  // ---------------------------------------------------------------------------
  // Python-parity option wiring
  // ---------------------------------------------------------------------------

  private initialiseParityOptions(config: AgentOptions): void {
    // Accepted for signature parity but not yet honoured: say so, once, rather
    // than silently dropping the setting.
    // The ledger in utils/parity-notice.ts is the single list; see it for why.
    const accepted: Array<[string, unknown]> = unhonouredFor('Agent.__init__')
      .map((name) => [name, (config as unknown as Record<string, unknown>)[name]] as [string, unknown]);
    for (const [name, value] of accepted) {
      if (value !== undefined && value !== false) notYetHonoured('Agent', name);
    }

    if (this.attribution && this._modelObject && (config.runtime || !isAISDKModelObject(this._modelInput))) {
      hasNoEffect('Agent', 'attribution', 'This model object makes its own requests, so it has to send the headers itself.');
    }

    if (this._modelObject && this._baseURL && !config.runtime) {
      hasNoEffect('Agent', 'baseURL', "The model object asks its own server. Give it the address: openai('gpt-6-luna', { baseURL }).");
    }
    if (this._modelObject && config.fetch && !config.runtime && !this._llmConfig?.fallbackModels?.length) {
      hasNoEffect('Agent', 'fetch', 'The model object sends its own requests. Give it to the object: createOpenAI({ fetch }).');
    }

    // Where does this run? Resolved before anything else is built so a
    // contradiction fails at the call site, with the parameter name the caller
    // actually wanted, instead of surfacing later as tools mysteriously
    // running on the wrong machine (Python `resolve_placement`).
    const placement = resolvePlacement({
      owner: 'Agent',
      runOn: config.runOn,
      toolsRunOn: config.toolsRunOn,
      backend: config.backend,
      defaults: {
        name: config.name, instructions: this.instructions, model: this._llmExplicit ? this.llm : undefined,
        hasTools: Boolean(this.tools?.length),
      },
    });
    this._managedBackend = placement.backend;
    this._toolPlace = placement.toolPlace;
    this._runtime = resolveAgentRuntime(config.runtime);
    if (this._runtime && this._managedBackend) {
      throw new TypeError(
        'Agent(runtime, backend/runOn) sets where the loop runs twice. A runtime and a managed ' +
        'backend both take the whole turn; pass one or the other.'
      );
    }
    if (this._runtime) {
      for (const name of ['maxBudget', 'maxIterations', 'planning', 'reflection', 'learn', 'context', 'toolSearch', 'retry'] as const) {
        if (config[name] !== undefined && config[name] !== false) hasNoEffect('Agent', name, 'The `runtime` runs the whole turn.');
      }
    }
    if (this._managedBackend) {
      const { maxTokens, fallbackModels } = this._llmConfig ?? {};
      const given = { reflection: config.reflection, maxBudget: config.maxBudget, maxTokens, fallbackModels: fallbackModels?.length || undefined };
      for (const [name, value] of Object.entries(given)) {
        if (value !== undefined && value !== false) hasNoEffect('Agent', name, 'The `backend` runs the whole turn.');
      }
    }
    this._reflectionConfig = resolveReflection(config.reflection);
    this._templates = resolveTemplates(config.templates);
    this._toolSearchConfig = resolveToolSearch(config.toolSearch);
    // Resolved (and validated) here rather than on first use: an unknown
    // toolset name is a typo, and it must not survive until the first turn.
    this._toolsetToolNames = resolveToolsetToolNames(config.toolsets ?? [], this.llm);
    // Autonomy decides which tool calls need a human, so it shapes the
    // approval gate (Python bridges `full_auto` to an auto-approve backend).
    this._autonomyConfig = resolveAutonomy(config.autonomy);
    if (this.durable || this.onApproval !== 'wait') this.checkDurable();
    if (this._autonomyConfig?.enabled) {
      if (!this.approvalManager) {
        // `full_auto` never prompts, so it needs no handler; the other levels
        // do, and a manager without one would stall every call until timeout.
        this.approvalManager = this._autonomyConfig.level === 'full_auto'
          ? new ApprovalManager()
          : createDefaultApprovalManager();
      }
      this._doomLoop = new DoomLoopTracker(this._autonomyConfig.doomLoopThreshold);
      const { defaultTools } = this._autonomyConfig;
      if (defaultTools.length) (this.tools ??= []).push(...this.processToolInputs(defaultTools as AgentTools, []));
      this.maxIterations = config.maxIterations ?? this._autonomyConfig.maxIterations;
    }
    this._messageSteering = resolveMessageSteering(config.messageSteering);
    this._sandboxConfig = resolveSandbox(config.sandbox);
    if (this.selfImprove !== false) this._selfImprove = resolveSelfImprove(config.selfImprove, (message) => { void Logger.warn(`Agent ${this.name}: ${message}`); });
    this._toolConfig = resolveToolConfig(config.toolConfig);
    // `parallel` decides here whether the calls of a round overlap. On the
    // OpenAI-compatible path the model is told as well (`parallel_tool_calls`).
    const learn = resolveLearnConfig(config.learn, (message) => { void Logger.warn(`Agent ${this.name}: ${message}`); });

    this.attachHandoffs(config.handoffs);
    this.attachMemory(config.memory, learn);
    this.attachKnowledge(config.knowledge);
    this.attachGuardrails(config.guardrails);
    this.maxGuardrailRetries = Math.max(0, config.maxGuardrailRetries ?? this.maxGuardrailRetries);
    this.attachRules(config.rules);
    this.hooks = resolveAgentHooks(config.hooks, this.name);
    this.attachContext(config.context);
    this._webInput = config.web === false ? undefined : config.web;
    if (config.skills !== undefined) this._skillsInput = config.skills;

    checkModelSettings(this._llmConfig, config);
    if (this._llmConfig?.api && this._useAISDKBackend) {
      notYetHonoured('Agent', 'llm.api', 'Only OpenAI models, and models of a server at your `baseURL`, have a choice.');
    }
    if (config.reasoningEffort !== undefined && !this._useAISDKBackend && !this._fetchWrapped) {
      notYetHonoured('Agent', 'reasoningEffort', 'No fetch implementation is available to carry it.');
    }

    // The list of options is only loaded for a key that looks wrong. A subclass may have its own.
    const looksWrong = (key: string) => (config as Record<string, unknown>)[key] !== undefined
      && !KEPT_ELSEWHERE.test(key) && (key === 'messages' || !Object.prototype.hasOwnProperty.call(this, key));
    if (this.constructor === Agent && (typeof config.rules === 'string' || Object.keys(config).some(looksWrong))) {
      void import('./features/unknown-options').then(({ reportUnknownOptions }) => reportUnknownOptions(config), () => undefined);
    }
  }

  private modelSettings(): ModelSettings {
    // Nemotron on NVIDIA NIM is switched in the request body; see requestExtras().
    const effort = nvidiaNimReasoningKwargs(this.llm, this.reasoningEffort) ? undefined : this.reasoningEffort;
    return modelSettingsOf(this._llmConfig, effort, currentTurnSeed(this));
  }

  /** Extra JSON body fields for OpenAI-compatible requests (see wrapFetchWithBodyExtras). */
  private requestExtras(model = this.llm): Record<string, unknown> {
    // These refuse OpenAI's field names, and Bedrock signs the body as it is.
    if (this._useAISDKBackend && /^(anthropic|claude|amazon-bedrock|bedrock|aws)$/.test(parseModelString(this.llm).providerId)) return {};
    const extras: Record<string, unknown> = {};
    // Most agents set none of it, and this is asked for each request.
    if (!this._llmConfig && !this._toolConfig && this.reasoningEffort === undefined && this.defaultMaxTokens === undefined
      && currentTurnSeed(this) === undefined) return extras;
    const bare = model.split('/').pop() ?? model;
    const nimReasoning = nvidiaNimReasoningKwargs(this.llm, this.reasoningEffort);
    const { reasoningEffort, ...sampling } = this.modelSettings();
    if (nimReasoning) extras.chat_template_kwargs = nimReasoning;
    // The other clients write the sampling settings, the seed and the token limit themselves, in the vendor's words.
    const more = this._useAISDKBackend ? {} : { ...this._llmConfig, ...sampling };
    Object.assign(extras, openaiSettings(model, { ...more, reasoningEffort }));
    if (this.defaultMaxTokens !== undefined && !this._useAISDKBackend) {
      if (/^(gpt-5|gpt-6|o1|o3|o4)(?:$|[.-])/i.test(bare)) {
        extras.max_completion_tokens = this.defaultMaxTokens;
      } else {
        extras.max_tokens = this.defaultMaxTokens;
      }
    }
    if (this._toolConfig?.parallel !== undefined) extras.parallel_tool_calls = this._toolConfig.parallel;
    return extras;
  }

  private attachHandoffs(handoffs?: (Agent | Handoff)[]): void {
    if (!handoffs || handoffs.length === 0) return;
    for (const entry of handoffs) {
      // Python names the tool transfer_to_<agent>; a Handoff object keeps its own name.
      // Both forms go through defaultHandoffToolName so a bare Agent and an
      // explicit Handoff for the same target cannot disagree about the name
      // the model sees.
      const given = isHandoff(entry);
      if (!given && typeof entry?.chat !== 'function') {
        throw new TypeError(`handoffs[${handoffs.indexOf(entry)}] is no Agent and no handoff(). Give the agent itself, or handoff({ agent }).`);
      }
      const h = given ? entry : new Handoff({ agent: entry as any });
      this.handoffs.push(h);
      const def = h.getToolDefinition();
      const transfer = async (args: Record<string, unknown>) => this.executeHandoff(h, args);
      handoffTools.set(transfer, h);
      this.registerToolFunction(def.name, transfer);
      if (!this.hasToolDefinition(def.name)) {
        this.tools = this.tools || [];
        this.tools.push({
          type: 'function',
          function: { name: def.name, description: def.description, parameters: def.parameters },
        });
      }
    }
  }

  /** Python `Handoff.to_tool_function`. `turn` is the run whose model asked for the handoff. */
  private async executeHandoff(
    h: Handoff,
    args: Record<string, unknown>,
    turn?: ToolTurn,
    signal?: AbortSignal,
  ): Promise<string> {
    const context = {
      messages: turn?.scope?.history ? [...turn.scope.history] : this.getHistory(),
      lastMessage: turn?.prompt ?? String(args.reason ?? ''),
      metadata: args,
      ...(h.inputType ? { input: args } : {}),
      sourceAgent: this as Agent,
      handoffChain: turn?.scope?.handoffChain ?? ambientHandoffChain(),
      signal,
      madeByModel: true,
    };
    if (!h.shouldTrigger(context)) {
      return `Handoff to ${h.targetAgent.name} was not triggered: its condition returned false.`;
    }
    return (await h.execute(context)).response;
  }

  private attachMemory(memory: AgentOptions['memory'], learn: LearnConfig | undefined): void {
    const { store, source, userId, autoMemory, learn: learnsToo, unused } = resolveMemory(memory);
    if (store || source) this._memorySource = { store, source, userId, autoMemory };
    if (learnsToo && this.learn === undefined) learn = resolveLearnConfig(true);
    if (learn) this._learnConfig = { config: learn, userId, generatedName: this._generatedName, turnsSinceNudge: 0, toolCalls: 0 };
    if (unused?.length) notYetHonoured('Agent', 'memory', `Not used here: ${unused.join(', ')}. See the Agent options \`learn\`, \`db\` and \`sessionId\`.`);
  }

  private attachKnowledge(knowledge: AgentOptions['knowledge']): void {
    // The texts go to the server this agent talks to, not to another one that the environment has a key for.
    this._knowledgeInput = resolveKnowledgeInput(knowledge, {
      embeddings: (own) => this.embeddingSettings(own),
      ask: async (prompt, model, signal) => {
        await this.ensureAuthCredentials();
        return this.completeOnce([{ role: 'user', content: prompt }], { model, signal });
      },
    });
  }

  /** Load the knowledge sources, once. */
  private async ensureKnowledgeLoaded(): Promise<void> {
    if (this._knowledgeInput) await (await import('./features/knowledge-search')).loadKnowledge(this._knowledgeInput);
  }

  private attachGuardrails(input: AgentGuardrailInput | undefined): void {
    if (input === undefined || input === false) return;
    if (input === true) {
      notYetHonoured('Agent', 'guardrails', '`true` selects no criteria in TypeScript; pass a function, a Guardrail, a GuardrailConfig or a criteria string.');
      return;
    }
    const { entries, maxRetries } = expandGuardrails<AgentGuardrailEntry>(input);
    this.maxGuardrailRetries = maxRetries;
    entries.forEach(({ entry, onFail }, i) => {
      if (typeof entry === 'string') {
        let judge: Promise<LLMGuardrail> | undefined;
        const name = `llm_guardrail_${i + 1}`;
        const ask = (prompt: string, options?: { signal?: AbortSignal }) => this.completeOnce([{ role: 'user', content: prompt }], options);
        this.guardrails.push(new Guardrail({ name, description: entry, onFail, check: async (content, context) => {
          judge ??= import('../guardrails/llm-guardrail').then((m) => new m.LLMGuardrail({ name, criteria: entry, complete: ask }));
          return (await judge).run(content, context);
        } }));
      } else if (entry instanceof Guardrail) {
        this.guardrails.push(entry);
      } else if (typeof entry === 'function') {
        this.guardrails.push(new Guardrail({ name: entry.name || `guardrail_${i + 1}`, onFail, check: entry as GuardrailConfig['check'] }));
      } else {
        this.guardrails.push(new Guardrail(entry as GuardrailConfig));
      }
    });
  }

  private attachRules(rules: AgentOptions['rules']): void {
    // `null`: no instruction files. `undefined`: read them on the first turn.
    this._projectInstructions = rules === false || /^(false|0|no|off)$/i.test(getEnv('PRAISONAI_INSTRUCTION_FILES') ?? '') ? null : undefined;
    if (rules === undefined || rules === false) return;
    if (rules instanceof RulesManager) { this.rules = rules; return; }
    if (rules === true) { this.rules = new RulesManager({ rules: createSafetyRules() }); return; }
    if (Array.isArray(rules)) { this.rules = new RulesManager({ rules }); return; }
    const { instructionFiles: wanted, files, charBudget, workspacePath, ...outputRules } = rules;
    if (wanted ?? (files || charBudget !== undefined || workspacePath)) {
      this._projectInstructions = undefined;
      this._instructionFiles = { files, charBudget, workspacePath };
    } else if (wanted === false) {
      this._projectInstructions = null;
    }
    if (Object.keys(outputRules).length === 0 && Object.keys(rules).length > 0) return;
    this.rules = new RulesManager(outputRules);
  }

  /** Read the instruction files of the project once. Only Node has them, and only there is the reader loaded. */
  private async ensureProjectInstructions(): Promise<void> {
    if (this._projectInstructions !== undefined) return;
    const onNode = typeof process !== 'undefined' && Boolean(process.versions?.node) && typeof document === 'undefined';
    try {
      // A runtime or a managed backend reads the files of the project itself.
      if (!onNode || this._runtime || this._managedBackend) throw new Error('there is no project folder to read here');
      instructionFiles ??= await loadNodeOnly<typeof import('./project-instructions')>('agent/project-instructions');
      this._projectInstructions = instructionFiles.loadProjectInstructions(this._instructionFiles) ?? null;
    } catch (error) {
      this._projectInstructions = null;
      const say = this._instructionFiles ? Logger.warnAlways : Logger.debug;
      void say.call(Logger, `Agent ${this.name}: no instruction files are used: ${(error as Error)?.message ?? error}`);
    }
  }

  private attachContext(context: AgentOptions['context']): void {
    if (context === undefined || context === false) return;
    this._window = new ConversationWindow();
    if (context instanceof ContextManager) { this.contextManager = context; return; }
    // Python CONTEXT_PRESETS.
    const presets: Record<string, ContextManagerConfig> = { sliding_window: {}, truncate: {}, summarize: { strategy: 'summarize' } };
    const settings = context === true ? {} : typeof context === 'string' ? presets[context] : context;
    if (!settings) {
      notYetHonoured('Agent', 'context', `Preset "${context}" is not available; pass true, a ContextManagerConfig or a ContextManager.`);
      return;
    }
    this.contextManager = new ContextManager(settings);
    this.contextManager.followsModel = settings.maxTokens === undefined;
    this.contextManager.addSystem(this.instructions);
  }

  /**
   * Apply the subscription credentials behind `auth` to the transport
   * (Python injects them into the LLM client). Resolved once and cached: the
   * provider may read a keychain or refresh a token, and doing that per turn
   * would be both slow and rude.
   */
  private async ensureAuthCredentials(): Promise<void> {
    if (this.auth === undefined) return;
    if (!this._authPromise) {
      this._authPromise = (async () => {
        const credentials = await resolveAgentAuth(this.auth as string);
        if (credentials.apiKey !== undefined) this._apiKey = credentials.apiKey;
        if (credentials.baseURL !== undefined) this._baseURL = credentials.baseURL;
        if (credentials.headers) {
          this._fetch = withAuthHeaders(this._fetch, credentials.headers);
          this._plainFetch = withAuthHeaders(this._plainFetch, credentials.headers);
        }
        // Rebuild the transport so the resolved key, endpoint and headers are
        // the ones the request actually carries.
        this.configureModel(this.llm);
      })();
    }
    await this._authPromise;
  }

  /** Whether tools of `web` or `toolsets` wait to be attached, or were. */
  private get hasConfiguredTools(): boolean {
    return this._toolsLoading !== undefined || this._webInput !== undefined || this._toolsetToolNames.length > 0;
  }

  /** Attach the `web` and `toolsets` tools once. A turn that starts meanwhile waits for them. */
  private loadConfiguredTools(): Promise<void> | undefined {
    if (!this.hasConfiguredTools) return undefined;
    return (this._toolsLoading ??= this.ensureToolsetTools().catch((error) => {
      this._toolsLoading = undefined;
      throw error;
    }));
  }

  private async ensureToolsetTools(): Promise<void> {
    const web = this._webInput;
    attachedTools ??= await import('./features/attached-tools');
    // Each is tried once: what fails now would fail again on every turn.
    this._webInput = undefined;
    if (web !== undefined) await attachedTools.attachWebSearch(web, this.ownerOfAttachedTools());
    const toolsets = this._toolsetToolNames;
    this._toolsetToolNames = [];
    await attachedTools.attachToolsets(toolsets, this.ownerOfAttachedTools());
  }

  private ownerOfAttachedTools(): ToolOwner {
    return {
      name: this.name,
      names: () => new Set(this.getFlatToolDefinitions().map((tool) => tool.name)),
      add: (tools) => { this.processToolInputs(tools, (this.tools ??= [])); },
    };
  }

  /** Turn `skills` into a list for the prompt and the tools to read them, once. A turn that starts meanwhile waits. */
  private ensureSkills(): Promise<void> | undefined {
    const input = this._skillsInput;
    if (input === undefined) return undefined;
    return (this._skillsLoading ??= (async () => {
      try {
        attachedTools ??= await import('./features/attached-tools');
        this._skillsPrompt = await attachedTools.attachSkills(input, this.ownerOfAttachedTools());
      } catch (error) {
        this._skillsLoading = undefined;
        throw error;
      }
    })());
  }

  /** Draft the plan for `prompt` and keep it as `lastPlan`. */
  private async draftPlan(prompt: string, signal?: AbortSignal, options?: AgentChatOptions): Promise<Plan> {
    this._budget.ensureAvailable();
    const { draftPlan } = await import('./features/draft-plan');
    return (this.lastPlan = await draftPlan(this, prompt, signal, runMarkOf(options)?.silent ? 'never' : this.outputOf(options).print, options));
  }

  /** The ContextManager attached via `context`, if any. */
  getContextManager(): ContextManager | undefined {
    return this.contextManager;
  }

  /** The HooksManager attached via `hooks`, if any. */
  getHooks(): HooksManager | undefined {
    return this.hooks;
  }

  /** The memory store attached via `memory`, if any (a file or database is opened on the first turn). */
  getMemory(): AgentMemoryStore | undefined {
    return this._memorySource?.store;
  }

  /** The knowledge base attached via `knowledge`, if any. */
  getKnowledge(): KnowledgeBase | undefined;
  getKnowledge<T extends AgentKnowledgeStore>(): T | undefined;
  getKnowledge(): AgentKnowledgeStore | undefined {
    return this._knowledgeInput?.store;
  }

  /** The agent's knowledge as a `RAG`: search, answers with citations, streaming. */
  async rag(): Promise<RAG> {
    const knowledge = this._knowledgeInput?.store;
    if (!knowledge) throw new Error('No knowledge configured. Add knowledge: [...] to the Agent.');
    await this.ensureKnowledgeLoaded();
    this._rag ??= import('./features/rag-answers').then((m) => m.agentRAG(knowledge, (prompt, { systemPrompt, signal }) =>
      this.completeOnce([...(systemPrompt ? [{ role: 'system', content: systemPrompt }] : []), { role: 'user', content: prompt }], { signal })));
    return this._rag;
  }

  /** Answer a question from the knowledge: `{ answer, citations, contextUsed }` (Python `query`). */
  async query(question: string, options?: RAGQueryOptions): Promise<RAGResult> {
    return (await this.rag()).query(question, options);
  }

  /** The same as `query()` (Python `rag_query`). */
  ragQuery(question: string, options?: RAGQueryOptions): Promise<RAGResult> {
    return this.query(question, options);
  }

  /** Find what the knowledge says, without asking the model. Give the result to `chatWithContext()`. */
  async retrieve(query: string, options?: RAGQueryOptions): Promise<ContextPack> {
    return (await this.rag()).retrieve(query, options);
  }

  /** Chat about texts found earlier; `citationsMode: 'append'` (default) lists their sources under the answer. */
  async chatWithContext(
    message: string, context: ContextPack, options: AgentChatOptions & { citationsMode?: 'append' | 'hidden' | 'none'; signal?: AbortSignal } = {},
  ): Promise<string> {
    const { citationsMode = 'append', signal, ...chatOptions } = options;
    const { promptWithContext, withSources } = await import('./features/rag-answers');
    const answer = await this.chat(promptWithContext(message, context), undefined, signal, chatOptions);
    return citationsMode === 'append' && typeof answer === 'string' ? withSources(answer, context) : answer;
  }

  /** The guardrails attached via `guardrails`. */
  getGuardrails(): readonly Guardrail[] {
    return this.guardrails;
  }

  /**
   * The `taskName`/`taskDescription`/`taskId` of the most recent turn, or
   * `undefined` when the caller named none (Python threads the same triple
   * into `display_interaction` and the interaction callbacks).
   */
  getTaskContext(): TaskContext | undefined {
    return this._taskContext;
  }

  /**
   * The continuous-learning store behind `learn`, or `undefined` when the
   * option was not set. Read it to inspect or approve what was learned.
   */
  getLearnManager(): LearnManager | undefined {
    return this._learnConfig?.manager;
  }

  /** Open the store behind `learn`, once. */
  private async ensureLearnManager(): Promise<void> {
    if (this._learnConfig) await (await import('./features/learning')).openLearning(this._learnConfig, this.name);
  }

  /**
   * The managed runtime this agent's turns are handed to, resolved from
   * `backend` or `runOn`. `undefined` means the loop runs here.
   */
  getManagedBackend(): ManagedBackendLike | undefined {
    return this._managedBackend;
  }

  /** Where this agent's tool calls run, resolved from `toolsRunOn`. */
  getToolPlace(): ToolPlaceLike | undefined {
    return this._toolPlace;
  }

  /**
   * Put this agent's tools somewhere, sharing ONE place with other agents.
   *
   * A team-wide `toolsRunOn` means one sandbox for the whole team, not one per
   * member -- separate instances would multiply the cost and lose any state
   * tools leave for each other. An agent that declared its OWN toolsRunOn keeps
   * it: an explicit choice on the member is more specific than the team's
   * default, and silently overriding it would be the surprising direction.
   */
  adoptToolPlace(place: ToolPlaceLike): boolean {
    if (this._toolPlace) return false;
    this._toolPlace = place;
    return true;
  }

  /**
   * Take a team's autonomy settings, unless this agent declared its own.
   *
   * Python's AgentTeam propagates autonomy to members that have none of their
   * own; this is that. A member's explicit setting wins, because an autonomy
   * level is a permission boundary -- silently widening one an agent declared
   * for itself is the direction that causes harm.
   */
  adoptAutonomy(config: AutonomyConfig): boolean {
    if (this._autonomyConfig) return false;
    this._autonomyConfig = config;
    // A propagated level must create the same gate the constructor would, or a
    // team-wide `suggest` would be recorded and never prompt -- the opposite of
    // what a permission boundary is for. This mirrors the constructor exactly:
    // an enabled level that is not `full_auto` needs an approval manager (with a
    // prompt handler) so calls actually pause, and the doom-loop guard rides
    // along.
    if (config.enabled) {
      if (!this.approvalManager) {
        this.approvalManager = config.level === 'full_auto' ? new ApprovalManager() : createDefaultApprovalManager();
      }
      this._doomLoop = new DoomLoopTracker(config.doomLoopThreshold);
    }
    return true;
  }

  /**
   * Queue live guidance for the next turn (Python `Agent.steer`). Returns the
   * message id, or `''` when steering is off or the queue is full.
   */
  steer(message: string, priority: number = SteeringPriority.NORMAL): string {
    return this._messageSteering?.queueMessage(message, priority) ?? '';
  }

  /** Whether a sandbox is configured (Python `Agent.has_sandbox`). */
  get hasSandbox(): boolean {
    return this._sandboxConfig !== undefined;
  }

  /** The resolved `sandbox` settings, or `undefined` when the option was not set. */
  getSandboxConfig(): AgentSandboxConfig | undefined {
    return this._sandboxConfig;
  }

  /**
   * Run code in the agent's sandbox (Python `Agent.execute_code`).
   *
   * The code is analysed before it runs and the warnings are attached to the
   * result under `metadata.securityWarnings`, so a caller can act on them
   * rather than having them logged and lost.
   *
   * @param code - The source to run.
   * @param options.language - `python` (default), `bash`, `javascript`, ...
   * @param options.checkSecurity - Run the static pre-check (default true).
   * @param options.runIn - Where to run THIS call: a sandbox type, a config,
   *   or `true` for the default subprocess sandbox. Overrides the agent's.
   */
  async executeCode(code: string, options: ExecuteCodeOptions = {}): Promise<SandboxResult> {
    const { executeCodeInSandbox } = await import('./features/sandbox');
    return executeCodeInSandbox({
      code,
      options,
      defaultConfig: this._sandboxConfig,
      runners: (this._sandboxRunners ??= new Map()),
      agentName: this.name,
      onWarning: (message) => {
        if (this.verbose) void Logger.warn(`Security warnings for code execution:\n${message}`);
      },
    });
  }

  /** End what the sandbox keeps between calls with `persistFiles` (Python `Agent.sandbox_cleanup`). */
  async sandboxCleanup(): Promise<void> {
    await Promise.all([...(this._sandboxRunners?.values() ?? [])].map((runner) => runner.close?.()));
  }

  /** The steering queue behind `messageSteering`, or `undefined` when off. */
  getMessageSteering(): MessageSteeringProtocol | undefined {
    return this._messageSteering;
  }

  /** The runtime each turn is delegated to, resolved from `runtime`. */
  getRuntime(): ResolvedAgentRuntime | undefined {
    return this._runtime;
  }

  /** The resolved `autonomy` settings, or `undefined` when the option was not set. */
  getAutonomy(): AutonomyConfig | undefined {
    return this._autonomyConfig;
  }

  /** The rules manager attached via `rules`, if any. */
  getRules(): RulesManager | undefined {
    return this.rules;
  }

  private getFlatToolDefinitions(tools: any[] | undefined = this.tools): ToolDefinition[] {
    return flatTools(tools);
  }

  /** The way to this agent's own model, looked up for each request: a tool may add a hook or switch the model. */
  private portToOwnModel(): ModelPort {
    return {
      schemaWithTools: () => !this._useAISDKBackend && this.llmService.isOpenAI,
      ask: async (request) => (this._useAISDKBackend
        ? providerPort(await this.getBackend(), { checksSchemas: this._backendSource === 'ai-sdk' })
        : servicePort(this.llmService, this.outputSchemaName)).ask(request),
    };
  }

  /**
   * Generate a unique session ID based on current hour, agent name, and random suffix
   */
  private generateSessionId(): string {
    const now = new Date();
    const hourStr = now.toISOString().slice(0, 13).replace(/[-T:]/g, '');
    const hash = this.name ? this.name.slice(0, 6) : 'agent';
    const randomSuffix = randomUUID().slice(0, 8);
    return `${hourStr}-${hash}-${randomSuffix}`;
  }

  /** Python parity: a session id alone keeps the conversation (`_init_session_store`). */
  private async openSessionFiles(): Promise<void> {
    if (!this._sessionFiles || this.dbAdapter || !(this.autoRestore || this.autoPersist)) return;
    this.dbAdapter = (await import('../session/file-store')).sessionFiles(this._sessionFiles === 'say', this.autoPersist);
  }

  /**
   * Initialize DB session - restore history on first chat (lazy). Most agents have none, and nothing to wait for.
   */
  private initDbSession(): Promise<void> | undefined {
    if (!this._dbRestore && (this.dbInitialized || !(this.dbAdapter ? this.autoRestore : this._sessionFiles))) return undefined;
    return (this._dbRestore ??= this.restoreDbSession().then(() => {
      if (this._savedUnrestored) this._dbRestore = undefined;
    }));
  }

  private async restoreDbSession(): Promise<void> {
    await this.openSessionFiles();
    if (this.dbInitialized || !this.dbAdapter || !this.autoRestore) return;
    const saved = this._savedUnrestored;
    
    try {
      // Restore previous messages from DB
      let history = await this.dbAdapter.getMessages(this.sessionId, this.historyLimit);
      let limited = history.length >= this.historyLimit;
      if (this.historyLimit > 0 && limited && history.some(isBranchMessage)) {
        const chat = (await this.dbAdapter.getMessages(this.sessionId)).filter((m) => !isBranchMessage(m));
        limited = chat.length > this.historyLimit;
        history = chat.slice(-this.historyLimit);
      }
      // dbInitialized: setHistory() was called while the rows were being read.
      if (history.length > 0 && !this.dbInitialized) {
        // Turns taken since a failed read are in memory, and may be saved as well.
        const first = saved ? history.findIndex(m => saved.has(m.id)) : -1;
        const split = first < 0 ? history.length : first;
        this.messages = [
          ...restoredMessages(history.slice(0, split), limited),
          ...(saved ? this.messages : []),
          ...restoredMessages(history.slice(split).filter(m => !saved!.has(m.id))),
        ];
        Logger.debug(`Restored ${history.length} messages from session ${this.sessionId}`);
      }
    } catch (error) {
      // Said once, not with every try, until it could be read.
      if (!saved) Logger.warnAlways(`Agent ${this.name}: the saved chat ${this.sessionId} could not be read. Until it can, replies are given without it; the next try is made with the next turn:`, error);
      // dbInitialized: setHistory() was called meanwhile, so there is nothing left to restore.
      if (!this.dbInitialized) this._savedUnrestored ??= new Set();
      return;
    }
    
    this._savedUnrestored = undefined;
    this.dbInitialized = true;
  }

  /**
   * The cache key for one turn. `previousResult` is part of it because it is
   * substituted for `{{previous}}` in the prompt before the model sees it, so
   * the same raw prompt with a different chained context is a DIFFERENT model
   * input and must not share a cache entry. Omitting it let `execute(task,
   * contextA)` return the response computed for `execute(task, contextB)`.
   * The same goes for the options: one question about two pictures is two turns.
   * `history` is what a workflow branch said before, when the turn is part of one.
   */
  private cacheKeyFor(prompt: string, previousResult?: string, options?: object, history?: readonly any[]): string | undefined {
    try {
      // Two schemas can look the same but for what their functions return, and two tools can have one name.
      const { outputPydantic: schema } = (options ?? {}) as AgentChatOptions;
      if (schema) options = { ...options, outputPydantic: toJsonSchema(schema) };
      return JSON.stringify([this.llm, this.sessionId, previousResult ?? '', prompt, history ?? null, options ?? {}],
        (_, value) => (typeof value === 'function' ? `${value.name}()${functionId(value)}` : Array.isArray(value) && value.length === 0 ? undefined : value));
    } catch {
      return undefined; // options that cannot be compared: ask the model
    }
  }

  /**
   * Get cached response if available and not expired
   */
  private getCachedResponse(cacheKey: string) {
    const cached = this.responseCache.get(cacheKey);
    
    if (cached) {
      const age = (Date.now() - cached.timestamp) / 1000;
      if (age < this.cacheTTL) {
        Logger.debug('Cache hit for prompt');
        return cached;
      }
      // Expired, remove it
      this.responseCache.delete(cacheKey);
    }
    return null;
  }

  /**
   * Cache a response
   */
  private cacheResponse(cacheKey: string, response: string, stopReason?: StopReason): void {
    const now = Date.now();
    // Oldest first, so the expired answers are at the front: drop them, or the
    // cache of a long-lived agent only ever grows.
    this.responseCache.delete(cacheKey);
    for (const [key, { timestamp }] of this.responseCache) {
      if ((now - timestamp) / 1000 < this.cacheTTL) break;
      this.responseCache.delete(key);
    }
    this.responseCache.set(cacheKey, { response, stopReason, timestamp: now });
  }

  /**
   * The system messages for one turn: exactly one, or none at all when
   * `templates.useSystemPrompt` is false (Python `use_system_prompt=False`
   * sends no system message rather than an empty one).
   */
  private systemMessages(extraSystem: string[] = []): Array<{ role: string; content: string }> {
    if (this._templates && this._templates.useSystemPrompt === false) return [];
    return [{ role: 'system', content: this.createSystemPrompt(extraSystem) }];
  }

  private createSystemPrompt(extraSystem: string[] = []): string {
    // `templates.system` replaces the instructions as the system prompt,
    // with {instructions}/{role}/{goal}/{backstory}/{name} substituted.
    let prompt = applySystemTemplate(this._templates, {
      instructions: this.instructions,
      name: this.name,
      role: this.role,
      goal: this.goal,
      backstory: this.backstory,
    });
    // A template says itself where they go.
    if (this._persona && !this._templates?.system) prompt = `${prompt}\n\n${this._persona}`;
    if (this.handoffs.length > 0) {
      prompt = promptWithHandoffInstructions(prompt, this.handoffs);
    }
    if (this._projectInstructions?.prompt) prompt += `\n\n${this._projectInstructions.prompt}`;
    if (this._skillsPrompt) {
      prompt += `\n\n${this._skillsPrompt}`;
    }
    for (const block of extraSystem) {
      prompt += `\n\n${block}`;
    }
    if (this.markdown) {
      prompt += '\nPlease format your response in markdown.';
    }
    return prompt;
  }

  /**
   * Register a tool function that can be called by the model
   * @param name Function name
   * @param fn Function implementation
   */
  registerToolFunction(name: string, fn: Function): void {
    this.toolFunctions[name] = fn;
    Logger.debug(`Registered tool function: ${name}`);
  }
  
  /**
   * Check if a tool definition exists for the given function name
   * @param name Function name
   * @returns True if a tool definition exists
   */
  private hasToolDefinition(name: string): boolean {
    if (!this.tools) return false;
    
    return this.tools.some(tool => {
      if (tool.type === 'function' && tool.function) {
        return tool.function.name === name;
      }
      return false;
    });
  }
  
  /** Who is asked before a tool runs: the agent's own `approval`, or the chat bot whose turn it is. A bot looks whether an agent has this. */
  private get toolGate(): ApprovalManager | undefined {
    return this.approvalManager ?? turnApproval()?.gate;
  }

  /** Whether this agent can write down its runs, or an error that says why not. With `resume` or `'suspend'`, also go on with one. */
  private checkDurable(resume = false): void {
    const suspends = this.onApproval === 'suspend';
    if (!suspends && this.onApproval !== 'wait') throw new TypeError(`onApproval is 'wait' or 'suspend', not ${JSON.stringify(this.onApproval)}.`);
    if (suspends && !this.durable) throw new TypeError("onApproval: 'suspend' needs durable: true, to go on with the run later.");
    if (suspends && this.journalPath === ':memory:') throw new TypeError("onApproval: 'suspend' does not work with journalPath ':memory:', which ends with the program.");
    if ((resume || suspends) && (this.planning || (this._autonomyConfig?.enabled && this._autonomyConfig.mode === 'iterative'))) {
      throw new TypeError(`${suspends ? "onApproval: 'suspend'" : 'resumeRunId'} does not work with planning or autonomy in mode 'iterative', the one of 'full_auto'.`);
    }
    if (!isOnNode()) throw new Error('durable needs Node.js: it writes a file.');
    if (this._managedBackend || this._runtime) throw new TypeError('durable does not work with backend, runOn or runtime, which run the tools themselves.');
  }

  /** What running this agent's tools needs of it (loop/tool-calls.ts). */
  private hostOfToolCalls(): ToolHost {
    return {
      agent: this,
      functions: this.toolFunctions,
      register: (name, run) => this.registerToolFunction(name, run),
      handOff: (handoff, args, turn, signal) => this.executeHandoff(handoff, args, turn, signal),
      maxCalls: this.maxToolCallsPerTurn,
      approval: this.toolGate,
      suspends: this.onApproval === 'suspend',
      autonomyLevel: this._autonomyConfig?.enabled ? this._autonomyConfig.level : undefined,
      config: this._toolConfig,
      place: this._toolPlace,
    };
  }

  /** Run the tool calls of one model reply: one answer for each, in their order. */
  private processToolCalls(
    toolCalls: any[], signal?: AbortSignal, onEvent?: (event: AgentEvent) => void, turn?: ToolTurn,
  ): Promise<ToolAnswer[]> {
    return runToolCalls(this.hostOfToolCalls(), toolCalls, { turn, signal, onEvent, pictures: true });
  }

  /**
   * Run one turn and return the response. The turn joins the agent's
   * conversation, exactly as with {@link Agent.chat}.
   *
   * @param prompt - The task to run. Optional (Python parity: `start(prompt=None)`):
   *   when omitted, the agent's own `instructions` become the task, so
   *   `new Agent({ instructions: 'Summarise AI news' }).start()` works with no
   *   argument. Falls back to `'Hello'` only if there are no instructions
   *   either.
   * @param previousResult - Prior agent output to chain into this turn; or the
   *   options of this call: `agent.start('Hi', { seed: 7, signal })`.
   * @param onToken - Token sink; defaults to stdout.
   * @param signal - Cancels the run.
   * @param onEvent - Structured events, for callers that need to SEE tool
   *   activity rather than infer it from prose. Optional and additive: every
   *   existing caller passes four arguments and gets exactly the behaviour it
   *   had before.
   * @param options - Per-call options (see {@link AgentChatOptions}). AgentTeam
   *   uses this to carry a Task's `tools` and `outputJson` into the run.
   *
   * @example
   * const Person = z.object({ name: z.string(), age: z.number() });
   * const person = await agent.start('Ada Lovelace, 36', { output: Person });
   * person.age + 1; // a number, already checked
   */
  async start(
    prompt?: string,
    previousResult?: string | AgentStreamOptions,
    onToken?: (token: string) => void,
    signal?: AbortSignal,
    onEvent?: (event: AgentEvent) => void,
    options?: AgentChatOptions,
  ): Promise<string>;
  /** With a schema as `output`, the checked value: `(await agent.start('Ada Lovelace, 36', { output: Person })).age`. */
  async start<TSchema extends Schema>(prompt: string | undefined, options: AgentAnswerOptions<TSchema>): Promise<Infer<TSchema>>;
  /** A plain JSON Schema has no type of its own: write it, `agent.start<Person>(...)`, or get `unknown`. */
  async start<TAnswer = unknown, TJson extends JsonSchema = JsonSchema>(prompt: string | undefined, options: AgentAnswerOptions<TJson>): Promise<Written<TAnswer>>;
  /** What the run did, and how it ended: `agent.start('Hi', { returnOutcome: true })`. */
  async start<TAnswer = string, TYes extends true = true>(prompt: string | undefined, options: WithOutcome<AgentRunOptions, TYes>): Promise<Ended<TAnswer>>;
  async start<TSchema extends Schema, TYes extends true = true>(prompt: string | undefined, options: WithOutcome<AgentAnswerOptions<TSchema>, TYes>): Promise<Ended<Infer<TSchema>>>;
  async start<TAnswer = unknown, TJson extends JsonSchema = JsonSchema, TYes extends true = true>(prompt: string | undefined, options: WithOutcome<AgentAnswerOptions<TJson>, TYes>): Promise<Ended<Written<TAnswer>>>;
  /** Options that say only at run time what they ask for, such as a variable of the type `AgentRunOptions`. */
  async start<TMaybe extends boolean>(prompt: string | undefined, options: MaybeOutcome<TMaybe>): Promise<string | EndedRun>;
  /** What `chat` takes too, for `agent[method](...)`. */
  async start(prompt: string, previousResult?: string | AgentStreamOptions): Promise<string>;
  // The first one again: the last overload is the one that `ReturnType` and error messages speak of.
  async start(
    prompt?: string,
    previousResult?: string | AgentStreamOptions,
    onToken?: (token: string) => void,
    signal?: AbortSignal,
    onEvent?: (event: AgentEvent) => void,
    options?: AgentChatOptions,
  ): Promise<string>;
  async start(
    prompt?: string,
    previousResult?: string | AgentRunOptions | AgentAnswerOptions<unknown> | WithOutcome<AgentAnswerOptions<unknown>>,
    onToken?: (token: string) => void,
    signal?: AbortSignal,
    onEvent?: (event: AgentEvent) => void,
    options?: AgentRunOptions,
  ): Promise<any> {
    [previousResult, signal, options] = readRunOptions<AgentRunOptions>(previousResult as string | AgentRunOptions, signal, options, ['errorsAsNull']);
    if (options?.returnOutcome) {
      // Not `this.start`: that of a subclass has already done its part.
      return this.runForOutcome(options, (own) => Agent.prototype.start.call(this, prompt, previousResult as string | undefined, onToken, signal, onEvent, own));
    }
    if (givesSchema(options)) options = await readOutputSchema(options!, this._templates);
    const typed = typedOutputOf(options);
    // Python parity (execution_mixin.py: `if prompt is None: prompt =
    // self.instructions or "Hello"`). An agent whose instructions ALREADY
    // describe the job should not have to repeat them as a prompt.
    const [task, turnOptions] = readPromptParts(this.resolveStartPrompt(prompt), options as AgentChatOptions | undefined);
    const run = async (own = turnOptions) => {
      return this.savingFiles(() => this.startRun(task, previousResult, onToken, signal, onEvent, own));
    };
    // The events of a cached run are gone, and a task or a handoff is not part of this conversation.
    const answer = !this.cache || onEvent || runScopeOf(options) || options?.resumeRunId !== undefined
      ? await run()
      : await this.fromCache(this.cacheKeyFor(task, previousResult, turnOptions), run, task, turnOptions, onToken);
    return typed ? typed.read(answer) : answer;
  }

  /**
   * {@link Agent.start} for programs: it prints nothing, whatever the `output` of the
   * agent says, and does not stream unless `stream: true` asks for it. An answer that
   * `output` saves in a file is still saved, and errors are logged to stderr. A preset
   * given to this call (`{ output: 'verbose' }`) does print, and so does an agent that is
   * handed work, as its own `output` says. Python parity: `Agent.run`.
   *
   * @example
   * const answer = await agent.run('What is 2 + 2?');
   *
   * @example What happened, instead of an exception
   * const run = await agent.run('Book the room', { returnOutcome: true });
   * if (run.succeeded) console.log(run.output, run.usage.cost);
   * else console.log(run.reason, run.error, run.steps);
   */
  async run<TSchema extends Schema>(prompt: string | undefined, options: AgentAnswerOptions<TSchema>): Promise<Infer<TSchema>>;
  async run<TAnswer = unknown, TJson extends JsonSchema = JsonSchema>(prompt: string | undefined, options: AgentAnswerOptions<TJson>): Promise<Written<TAnswer>>;
  /** What the run did, and how it ended: `agent.run('Hi', { returnOutcome: true })`. */
  async run<TAnswer = string, TYes extends true = true>(prompt: string | undefined, options: WithOutcome<AgentRunOptions, TYes>): Promise<Ended<TAnswer>>;
  async run<TSchema extends Schema, TYes extends true = true>(prompt: string | undefined, options: WithOutcome<AgentAnswerOptions<TSchema>, TYes>): Promise<Ended<Infer<TSchema>>>;
  async run<TAnswer = unknown, TJson extends JsonSchema = JsonSchema, TYes extends true = true>(prompt: string | undefined, options: WithOutcome<AgentAnswerOptions<TJson>, TYes>): Promise<Ended<Written<TAnswer>>>;
  async run(prompt?: string, options?: AgentStreamOptions): Promise<string>;
  async run(prompt: string | undefined, options: AgentRunOptions): Promise<string | EndedRun>;
  async run(prompt?: string, options?: AgentRunOptions | AgentAnswerOptions<unknown> | WithOutcome<AgentAnswerOptions<unknown>>): Promise<any> {
    const output: unknown = options?.output;
    const silent = output !== true && typeof output !== 'string';
    return this.start(prompt, withRunMark({ ...options, stream: options?.stream ?? false }, { silent }) as AgentStreamOptions);
  }

  /**
   * Answer a question of a run that ended with `'suspended'`, see `onApproval`. It is only written down, here or in
   * another process: the tool runs when `start(task, { resumeRunId: runId })` goes on with the run. The first answer
   * counts; another one, or one for a run that has ended, throws an error with the code `APPROVAL_NOT_OPEN`.
   *
   * @param id - the `id` of one of the `pendingApprovals`
   * @example
   * await agent.resolveApproval(runId, id, { approved: false, reason: 'Too expensive. Look for another one.' });
   */
  async resolveApproval(runId: string, id: string, answer: ApprovalResolution): Promise<void> {
    if (!isOnNode()) throw new Error('resolveApproval() needs Node.js: it writes a file.');
    const { resolveApproval } = await loadNodeOnly<typeof import('./loop/suspend')>('agent/loop/suspend');
    return resolveApproval(this.journalPath, runId, id, answer);
  }

  /** `run`, and what it did and how it ended in place of its answer or its error. */
  private async runForOutcome<T>(options: { returnOutcome?: boolean; errorsAsNull?: boolean }, run: (options: any) => Promise<T>): Promise<EndedRun<T>> {
    const { returnOutcome: _, errorsAsNull: _null, ...own } = options;
    const { recordRun } = await import('./loop/record');
    return recordRun(this._budget, (log) => run(withRunMark(own, { log, turns: log.turns })));
  }

  /** One turn; or several, when `autonomy` works until the task is done or `planning` takes it step by step. */
  private async startRun(
    prompt: string,
    previousResult: string | undefined,
    onToken: ((token: string) => void) | undefined,
    signal: AbortSignal | undefined,
    onEvent: ((event: AgentEvent) => void) | undefined,
    options?: AgentChatOptions,
  ): Promise<string> {
    if (options?.resumeRunId !== undefined || this.onApproval === 'suspend') this.checkDurable(true);
    const iterative = this._autonomyConfig?.enabled && this._autonomyConfig.mode === 'iterative';
    if (!(iterative || this.planning) || runScopeOf(options) || runStepOf(options) || this._managedBackend || this._runtime) {
      return this.runRecorded(prompt, previousResult, onToken, signal, onEvent, options);
    }
    const task = previousResult ? prompt.replace('{{previous}}', () => previousResult) : prompt;
    const host = this.runHost(options, onToken, onEvent);
    // The time limit is for all turns together.
    return this.runAndNoteEnd(signal, {}, (own, bounded) => bounded(() => (iterative
      ? this.startAutonomous(host, task, own, options)
      : this.startPlanned(host, task, own, onToken, onEvent, options))));
  }

  /**
   * `run` under the signal it was given and the time limit. Notes how it ended,
   * also when another run of this agent ends meanwhile, in `notes` and as `lastStopReason`.
   */
  private async runAndNoteEnd(signal: AbortSignal | undefined, notes: TurnNotes, run: Parameters<typeof runTurnUntil<string>>[3]): Promise<string> {
    let own: AbortSignal | undefined;
    this.lastStopReason = null;
    try {
      const answer = await runTurnUntil<string>(this.name, signal ?? this.signal, this.maxExecutionTime, (given, bounded) => run(own = given, bounded));
      // Without a turn of its own it is what the last of several turns said.
      notes.stopReason = notes.turn?.stopReason ?? notes.stopReason ?? this.lastStopReason ?? 'completed';
      return answer;
    } catch (error) {
      const stopped = notes.turn ? notes.turn.stopReason : notes.stopReason ?? this.lastStopReason;
      if (own?.aborted) notes.stopReason = ranOutOfTime(own.reason) ? 'timeout' : 'cancelled';
      // The model call itself was fine, or never made: a guardrail, rule, hook or reflection ended the run.
      else notes.stopReason = !stopped || stopped === 'completed' ? 'error' : stopped;
      throw nameAgent(error, this.ids());
    } finally {
      this.lastStopReason = notes.stopReason!;
    }
  }

  private async startPlanned(
    host: RunHost,
    task: string,
    signal: AbortSignal | undefined,
    onToken: ((token: string) => void) | undefined,
    onEvent: ((event: AgentEvent) => void) | undefined,
    options?: AgentChatOptions,
  ): Promise<string> {
    const { runPlanned } = await import('./planned-run');
    // The plan is part of the first saved run, as with `chat()`.
    await this.initDbSession();
    let saved = this.dbAdapter && this.autoPersist ? await this.startRecordedRun(this.dbAdapter) : undefined;
    const takeSaved = () => {
      const taken = saved;
      saved = undefined;
      return taken;
    };
    return Logger.duringRun(this.outputOf(options).logs, () => runPlanned(
      {
        ...host,
        // Only the answer has to fit an output schema.
        turn: (text, answer, turnSignal) => this.runRecorded(text, undefined, onToken, turnSignal, onEvent,
          withRunStep(options, { planned: true, draft: !answer, toolRounds: [], saved: takeSaved })),
      },
      task,
      {
        signal,
        maxSteps: (typeof this.planning === 'object' && this.planning.maxSteps) || 10,
        plan: async (planSignal) => {
          await this.ensureAuthCredentials();
          return this.draftPlan(task, planSignal, options);
        },
      },
    )).catch(async (error) => {
      // There was no first turn to end it.
      await takeSaved()?.failed(error);
      throw error;
    });
  }

  /** This agent as a run of several turns sees it. */
  private runHost(options?: AgentChatOptions, onToken?: (token: string) => void, onEvent?: (event: AgentEvent) => void): RunHost {
    const run = {};
    return {
      name: this.name,
      instructions: this.instructions,
      signal: this.signal,
      turn: (prompt, step, signal) => this.runRecorded(prompt, undefined, onToken, signal, onEvent, withRunStep(options, Object.assign(step, { run }))),
      ask: (prompt, asked) => this.completeOnce([{ role: 'user', content: prompt }], asked),
      usage: () => this.costSummary,
      forget: () => this.clearHistory(false),
    };
  }

  /** What a run of several turns takes from this agent. */
  private runInternals(): RunInternals {
    this.lastAutonomyResult = null;
    this._doomLoop?.reset();
    const onEnd = (result: AutonomyResult) => {
      this.lastAutonomyResult = result;
      // The last turn completed, and the run did not.
      if (result.success || this.lastStopReason !== 'completed') return;
      const { completionReason: why } = result;
      this.lastStopReason = why === 'error' || why === 'cancelled' || why === 'timeout' ? why : 'max_steps';
    };
    return { config: this._autonomyConfig, onEnd };
  }

  private async startAutonomous(host: RunHost, task: string, signal?: AbortSignal, options?: AgentChatOptions): Promise<string> {
    const { runAutonomousLoop } = await import('./autonomous-run');
    return Logger.duringRun(this.outputOf(options).logs, async () => {
      // Kept here: another run of this agent may end meanwhile.
      let last: string | undefined;
      const turn: RunHost['turn'] = async (...args) => (last = await host.turn(...args));
      const result = await runAutonomousLoop({ ...host, turn }, task, { signal }, { ...this.runInternals(), throwErrors: true });
      if (result.success) return result.output;
      await Logger.warnAlways(`Agent ${this.name}: stopped before the task was done (${result.completionReason}, ${result.iterations} turns). See agent.lastAutonomyResult.`);
      const ended = runMarkOf(options)?.turns?.slice(-1)[0];
      if (ended?.stopReason === 'completed') ended.stopReason = 'max_steps';
      return last ?? result.output;
    });
  }

  /**
   * Work on a task over several turns until it is done (Python's
   * `run_autonomous_async`). It is done when the answer says so, when the model
   * used its tools and then stopped, or, with `completionPromise`, only when the
   * answer contains `<promise>TEXT</promise>`.
   *
   * A run that ends in another way (limit of turns, time, money, a loop, an
   * error) resolves with `success: false` and a `completionReason`. A cancelled
   * one rejects; `lastAutonomyResult` then says how far it got. So does one that
   * waits for a person, with `onApproval: 'suspend'`.
   *
   * @example
   * const agent = new Agent({ instructions: 'You fix bugs', tools, autonomy: 'full_auto' });
   * const result = await agent.runAutonomous('Make the tests pass', { completionPromise: 'DONE', maxIterations: 10 });
   * console.log(result.success, result.completionReason, result.output);
   */
  async runAutonomous(prompt: string, options: RunAutonomousOptions = {}): Promise<AutonomyResult> {
    if (!this._autonomyConfig?.enabled) {
      throw new Error("Autonomy must be enabled to use runAutonomous(). Create the agent with autonomy: true, 'full_auto' or { ... }.");
    }
    const { runAutonomousLoop } = await import('./autonomous-run');
    return this.savingFiles(() => // once, so that one run is one undo
      Logger.duringRun(this.outputOf().logs, () => runAutonomousLoop(this.runHost(), prompt, options, this.runInternals())));
  }

  /**
   * Work on a task until an independent judge finds `goal` met (Python's
   * `run_goal_async`), at most `maxTurns` turns. Called again for the same goal,
   * a run that stopped earlier goes on; with `db` and a `sessionId` also in
   * another process, unless `autoPersist` is false.
   *
   * @example
   * const result = await agent.runGoal('Write the release notes', 'notes.md covers every change', {
   *   criteria: { verification: 'the answer lists each change', constraints: ['no invented changes'] },
   * });
   */
  async runGoal(task: string, goal: string, options: RunGoalOptions = {}): Promise<AutonomyResult> {
    const { memoryGoalStore, runGoalLoop, sessionGoalStore } = await import('../goal/loop');
    await this.openSessionFiles();
    this._goalStore ??= this.dbAdapter && this.autoPersist ? sessionGoalStore(this.dbAdapter, this.sessionId) : memoryGoalStore();
    return Logger.duringRun(this.outputOf().logs, () => runGoalLoop(this.runHost(), task, goal, options, { ...this.runInternals(), store: this._goalStore }));
  }

  /**
   * Answer, let a judge score the answer, and improve it until `threshold` is
   * reached (Python's `run_until_async`), at most `maxIterations` times.
   *
   * @example
   * const result = await agent.runUntil('Explain closures', { criteria: 'Clear to a beginner, with an example', threshold: 8 });
   * console.log(result.success, result.bestScore, result.bestOutput);
   */
  async runUntil(prompt: string, options: RunUntilOptions = {}): Promise<EvaluationLoopResult> {
    const { runEvaluationLoop } = await import('../eval/loop');
    return Logger.duringRun(this.outputOf().logs, () => runEvaluationLoop(this.runHost(), prompt, options));
  }

  /**
   * The task for a `start()` call that named no prompt: the agent's own
   * instructions, else `'Hello'`. An explicit prompt always wins -- including
   * an explicit empty string, which is a caller's choice, not an omission.
   */
  private resolveStartPrompt(prompt?: string): string {
    if (prompt !== undefined && prompt !== null) return prompt;
    return this.instructions || 'Hello';
  }

  /**
   * One turn of the agent's conversation: restore the saved session, run the
   * turn, then keep it in history and in the session. Every public entry point
   * -- start(), chat(), stream(), streamEvents() -- goes through here, so they
   * all remember the same conversation. A turn that fails or is cancelled is
   * not kept.
   *
   * A run marked with a `RunScope` (a team task, a handoff) is not part of this
   * agent's conversation and leaves no trace in it.
   */
  private runRecorded(
    prompt: string,
    previousResult: string | undefined,
    onToken: ((token: string) => void) | undefined,
    signal: AbortSignal | undefined,
    onEvent: ((event: AgentEvent) => void) | undefined,
    options?: AgentChatOptions,
  ): Promise<string> {
    [prompt, options] = readPromptParts(prompt, options);
    const run = (own = options) => runWithHooks(this, prompt, signal ?? this.signal, (asked) =>
      this.runAndRecord(asked, previousResult, onToken, signal, onEvent, own));
    if (options?.resumeRunId !== undefined) this.checkDurable(true);
    else if (!this.durable) return run();
    return this.runInJournal(previousResult ? prompt.replace('{{previous}}', () => previousResult) : prompt, options, run, signal ?? this.signal);
  }

  private async runInJournal(
    prompt: string, options: AgentChatOptions | undefined, run: (options?: AgentChatOptions) => Promise<string>, signal: AbortSignal | undefined,
  ): Promise<string> {
    durableRuns ??= await loadNodeOnly<typeof import('./loop/durable')>('agent/loop/durable');
    return durableRuns.runDurably(this, prompt, options, run, signal);
  }

  private async runAndRecord(
    prompt: string,
    previousResult: string | undefined,
    onToken: ((token: string) => void) | undefined,
    signal: AbortSignal | undefined,
    onEvent: ((event: AgentEvent) => void) | undefined,
    options?: AgentChatOptions,
  ): Promise<string> {
    const scope = runScopeOf(options);
    if (scope && !scope.branch) return this.runTurn(prompt, previousResult, onToken, signal, onEvent, options);
    const restoring = this.initDbSession();
    if (restoring) await restoring;
    const askedAt = Date.now();
    const { durable, log } = runMarkOf(options) ?? {};

    // runTurn() replays this.messages AND appends the prompt itself, so the
    // user message goes into history only AFTER the call — pushing it first
    // sent every prompt to the model twice.
    const toolRounds: any[] = scope?.toolRounds ?? runStepOf(options)?.toolRounds ?? [];
    const saved = runStepOf(options)?.saved?.() ?? (this.dbAdapter && this.autoPersist ? await this.startRecordedRun(this.dbAdapter, durable) : undefined);
    const before = durable?.resumed && saved && !scope ? await durable.savedAnswer(this.dbAdapter!, this.sessionId) : undefined;
    if (before !== undefined) {
      // Cut off between its last row and its end: the turn is in the history, and only the run was open.
      await saved!.keep([], 0, 0);
      log?.turns.push({ prompt, answer: before, stopReason: 'completed', calls: [], cached: true });
      this.lastStopReason = 'completed';
      if (before) onToken?.(before);
      return (this._lastResult = before);
    }
    let response: string;
    try {
      response = await this.runTurn(prompt, previousResult, onToken, signal, saved ? saved.watch(onEvent) : onEvent, options, toolRounds);
    } catch (error) {
      await saved?.failed(error);
      throw error;
    }
    const kept = [{ role: 'user', content: prompt }, ...toolRounds, { role: 'assistant', content: response }];
    if (!scope) this.messages.push(...kept);

    if (saved) {
      // Rows are read back by time. Of turns that overlap, the later answer's question
      // is dated after the earlier answer, so that each pair stays together. No two
      // rows share a time: not every store keeps such rows in the order they came.
      const questionAt = Math.max(askedAt, this._lastSavedAt + 1);
      const answerAt = (this._lastSavedAt = Math.max(Date.now(), questionAt + toolRounds.length + 1));
      await saved.keep(
        kept, questionAt, answerAt,
        scope ? undefined : this._savedUnrestored,
        durable && ((at) => durable.rowId(at === kept.length - 1 ? 'answer' : at)),
        scope?.branch ? { branch: true } : undefined,
      );
    }
    return response;
  }

  /** The next turn is saved under an id of its own, unless the agent was given a `runId`. */
  private async startRecordedRun(db: DbAdapter, durable?: DurableRun) {
    if (this._ownRunId && (durable || this._runRecorded)) this.runId = durable?.runId ?? randomUUID();
    this._runRecorded = true;
    const run = {
      agent: this, id: this.runId, given: !this._ownRunId || durable?.resumed, sessionId: this.sessionId, agentName: this.name, model: this.llm,
      usage: () => this._budget.summary(),
    };
    return (await import('./loop/saved-turn')).openSavedTurn(db, run);
  }

  /**
   * Call `listener` for every tool the model asks for, in any run of this agent.
   * Returns a function that stops it.
   *
   * @example
   * const called: string[] = [];
   * agent.onToolCall((name) => called.push(name));
   */
  onToolCall(listener: (name: string, args: Record<string, unknown>) => void): () => void {
    (this.toolCallListeners ??= new Set()).add(listener);
    return () => { this.toolCallListeners?.delete(listener); };
  }

  /**
   * One complete turn: resolve per-call options and retrieval (prepareTurn),
   * run the model with retry (runTurnOnce), then apply rules, guardrails,
   * hooks, context and memory (finishTurn).
   */
  private async runTurn(
    prompt: string,
    previousResult: string | undefined,
    onToken: ((token: string) => void) | undefined,
    signal: AbortSignal | undefined,
    onEvent: ((event: AgentEvent) => void) | undefined,
    options?: AgentChatOptions,
    toolRounds?: any[],
  ): Promise<string> {
    if (countsUsage(this.telemetryEnabled)) (await import('../telemetry/agent-usage')).countAgentRuns();
    if (this.toolCallListeners?.size) {
      const next = onEvent;
      onEvent = (event) => {
        if (event.type === 'tool_call') this.toolCallListeners?.forEach((listener) => listener(event.name, event.args));
        next?.(event);
      };
    }
    const notes: TurnNotes = {};
    const { log, turns } = runMarkOf(options) ?? {};
    if (log) onEvent = log.begin(notes, prompt, onEvent);
    else turns?.push(notes);
    let over = false;
    if (onEvent) {
      const next = onEvent;
      // What a tool or a hook that did not look at the signal still does after a cancelled turn is not told.
      onEvent = (event) => { if (!over) next(event); };
    }
    const answering = this.runAndNoteEnd(signal, notes, async (own, bounded) => {
      const output = this.outputOf(options);
      const printer = !onToken && output.print ? answerPrinter() : undefined;
      const run = (events = onEvent) => {
        const traced = tracedTurn(this, prompt, events, own, (sink) =>
          bounded(() => this.runTurnUnrecorded(prompt, previousResult, onToken, own, sink, options, toolRounds, printer, notes)));
        return printer ? traced.finally(() => printer.end()) : traced;
      };
      const agent = { name: this.name, model: this.llm, budget: this._budget, meter: log?.meter };
      // Who takes the tokens prints the answer.
      const answer = await Logger.duringRun(onToken ? Logger.withoutAnswers(output.logs) : output.logs, () =>
        output.report || output.file ? runWithOutput(output, agent, onEvent, !onToken, run) : run());
      // The one place that sets it, so that `getResult()` is right for every entry
      // point. A turn that throws leaves the previous answer in place.
      return (this._lastResult = notes.answer = answer);
    });
    return onEvent ? answering.finally(() => { over = true; }) : answering;
  }

  /** What this turn prints. */
  private outputOf(options?: AgentChatOptions): AgentOutput {
    if (runMarkOf(options)?.silent) return { logs: 'none', print: false, file: this._output.file };
    return options?.output === undefined || givesSchema(options) ? this._output : resolveOutput(options.output);
  }

  /** {@link Agent.runTurn} without its bookkeeping, for which it notes what the model said. */
  private async runTurnUnrecorded(
    prompt: string,
    previousResult: string | undefined,
    onToken: ((token: string) => void) | undefined,
    signal: AbortSignal | undefined,
    onEvent: ((event: AgentEvent) => void) | undefined,
    options?: AgentChatOptions,
    toolRounds?: any[],
    printer?: ReturnType<typeof answerPrinter>,
    notes: TurnNotes = {},
  ): Promise<string> {
    // Steering guidance is folded in first, exactly where Python injects it at
    // the top of `chat()` -- before the backend/runtime branches, so a turn
    // that runs elsewhere is steered too.
    const steering = steeringNotesFor(this._messageSteering?.drain() ?? []);
    if (steering) prompt = `${prompt}\n\n${steering}`;

    // A managed backend or a runtime makes the model calls and runs the tools, so the local
    // turn machinery is skipped (Python `chat_mixin.py`, `unified_execution_mixin`).
    if (this._managedBackend || this._runtime) {
      // Said here, not on the agent, where another run may write at the same time.
      notes.stopReason = 'completed';
      const { turnOnBackend, turnOnRuntime } = await import('./loop/delegated-turn');
      const turn = { prompt, previousResult, onToken, onEvent, signal, options, notes };
      return this._managedBackend ? turnOnBackend(this, this._managedBackend, turn) : turnOnRuntime(this, this._runtime!, turn);
    }
    const turn = notes.turn = await this.prepareTurn(prompt, previousResult, options, signal);
    if (runMarkOf(options)?.log) turn.replies = [];
    turn.print = printer && ((answer) => {
      printer.end(); // on lines of its own
      printer.write(answer);
      printer.end();
    });
    if (signal?.aborted) throw cancelledOr(undefined, signal);
    const durable = runMarkOf(options)?.durable;
    if (durable) turn.durable = await durable.begin(signal);
    // Token sink: when a caller (e.g. stream()) supplies onToken, tokens go
    // there instead of the terminal; `output` and `verbose` say what else is printed.
    const sink = onToken ?? printer?.write;
    const countingSink = (token: string) => {
      if (!sink || signal?.aborted) return;
      turn.transcript.noteEmitted(token);
      sink(token);
    };
    // A cancelled run is not a transient failure.
    const mayRepeat = () => !signal?.aborted && turn.transcript.canRepeatModelCall();
    // A request that is too long is made shorter first; pictures are left out when that is not enough.
    const askOf = (agent: this) => withPictures(
      () => ConversationWindow.attempt(
        () => withTurnSeed(agent, turn.seed, () => agent.runTurnOnce(turn, countingSink, signal, onEvent)),
        turn.transcript,
        mayRepeat,
        (from, to) => Logger.warn(`Agent ${this.name}: the request was too long for ${agent.llm}. Trying again with less of the conversation (about ${from} -> ${to} tokens).`),
      ),
      turn.transcript,
      () => agent.llm,
      mayRepeat,
      // A provider can quote a key in its error.
      async (error) => Logger.warn(`Agent ${this.name}: ${agent.llm} refused the pictures that a tool returned, and got the text only. If it cannot read pictures, use a model that can.`, (await import('../observability/redact')).redactError(error)),
    );
    // Asks for the answer; again, shorter or of another model when that fails. A tool that ran does not run again.
    const ask = async () => (this.retryConfig || this._llmConfig?.fallbackModels
      ? (await import('./loop/try-again')).untilAnswered(this, askOf, mayRepeat, signal) : askOf(this));
    // Guardrail retry: a rejected answer goes back to the model with the
    // reason appended to THIS conversation, so it patches its previous answer
    // rather than the caller restarting the task. Bounded by
    // maxGuardrailRetries (3 with guardrails, as in Python; 0 without).
    for (let attempt = 0; ; attempt++) {
      turn.restMissing = undefined;
      const response = await ask();
      let reflected = response;
      const step = runStepOf(options);
      // An answer to a schema keeps nothing but the JSON. Any other says itself what it says.
      if (step) step.said = turn.answerSchema && `${turn.transcript.answer}\n${response}`;
      try {
        const fitted = turn.answerSchema && !turn.answerFits ? await this.fitAnswer(turn, response) : response;
        reflected = this._reflectionConfig ? await this.applyReflection(turn, fitted, signal) : fitted;
        // Reflection rewrites as free text. What no longer fits the schema is not an improvement.
        const said = reflected;
        if (turn.answerSchema && reflected !== fitted) reflected = await this.fitAnswer(turn, reflected).catch(() => fitted);
        if (step?.said && turn.rewritten) step.said = said;
        if (reflected !== fitted) {
          printer?.end();
          if (onEvent && turn.transcript.withdrawAnswer()) {
            onEvent({ type: 'retry', reason: turn.reflections[0]?.reflection ?? '', text: turn.transcript.shownText });
            countingSink(reflected);
          } else turn.print?.(reflected);
        }
        const final = await this.finishTurn(turn.userPrompt, reflected, turn, signal, typedOutputOf(options));
        toolRounds?.push(...turn.transcript.toolRounds());
        if (turn.transcript.accepted !== undefined) this._window ??= new ConversationWindow();
        this._window?.commit(turn.transcript);
        return final;
      } catch (e) {
        if (signal?.aborted) throw cancelledOr(e, signal, reflected);
        if (!(e instanceof GuardrailRetry) || attempt >= this.maxGuardrailRetries) {
          // Budget spent (or never granted): report it the way this agent
          // always has, so callers and existing tests see the same error.
          throw this.notAskedAgain(e);
        }
        turn.transcript.withdrawAnswer();
        printer?.end();
        onEvent?.({ type: 'retry', reason: e.feedback, text: turn.transcript.shownText });
        turn.transcript.reject(reflected, e.feedback);
        // A forced tool has had its round: correcting the answer must not run it again.
        turn.toolChoice = roundToolChoice(turn.toolChoice, 2, undefined);
      }
    }
  }

  /** The error of a turn whose answer was rejected for the last time. */
  private notAskedAgain(error: unknown): unknown {
    if (!(error instanceof GuardrailRetry)) return error;
    return (error as { cause?: unknown }).cause || new Error(error.toBlockedMessage(this.name));
  }

  private async fitAnswer(turn: Pick<PreparedTurn, 'answerSchema' | 'answerDecoded' | 'stopReason'>, answer: string): Promise<string> {
    typedOutput ??= await import('./loop/typed-output');
    return typedOutput.fitAnswer(turn, answer);
  }

  /** The text of one answer to a question outside the main turn; see `askAside`. */
  private async completeOnce(messages: LoopMessage[], request: Omit<SideRequest, 'messages'> = {}, replies?: PreparedTurn['replies']): Promise<string> {
    const { askAside } = await import('./loop/side-requests');
    const reply = await askAside(this, { messages, ...request });
    replies?.push(reply);
    return reply.text;
  }

  /** The call that condenses old turns. It is not begun when the budget has no room for it and the turn itself. */
  private askForSummary(content: string, turnMessages: any[], signal?: AbortSignal): Promise<string> {
    const messages = [{ role: 'user', content }];
    this._budget.ensureAffordable(billedName(this.llm), [...messages, ...turnMessages], this.defaultMaxTokens);
    return this.completeOnce(messages, { signal });
  }

  /** With `reflection`: the answer after the model has criticised and improved it. */
  private async applyReflection(turn: PreparedTurn, response: string, signal = this.signal): Promise<string> {
    const config = this._reflectionConfig;
    if (!config) return response;
    this.lastReflections = turn.reflections = [];
    const improved = await reflectOn(config, this.name, turn, response, signal, (messages, schema) =>
      // The answer that it writes again is a step of the run; the critique, which has a schema, is not.
      this.completeOnce(messages, { model: config.llm, schema, temperature: turn.temperature, signal }, schema ? undefined : turn.replies));
    this.lastReflections = turn.reflections;
    return improved;
  }

  /** The schema that the model is given for the answer of a call, and the one that the answer is checked against. */
  private schemasOf(opts: AgentChatOptions): Pick<PreparedTurn, 'outputSchema' | 'answerSchema' | 'watchObject'> {
    const typed = typedOutputOf(opts);
    if (typed) return { outputSchema: typed.json, answerSchema: typed, watchObject: typed.watchObject };
    const outputSchema = opts.outputJson ?? (opts.outputPydantic ? toJsonSchema(opts.outputPydantic) : undefined) ?? this.outputSchema;
    // A zod schema that converted for `outputPydantic` still checks the answer itself.
    const answerSchema = !opts.outputJson && opts.outputPydantic && outputSchema && outputSchema !== this.outputSchema
      ? opts.outputPydantic as Record<string, any>
      : outputSchema;
    return { outputSchema, answerSchema };
  }

  /** Load what the agent was given and every turn needs. */
  private async loadWhatTurnsNeed(): Promise<void> {
    if (this.auth !== undefined) await this.ensureAuthCredentials();
    if (this._projectInstructions === undefined) await this.ensureProjectInstructions();
    if (this._skillsInput !== undefined) await this.ensureSkills();
    await this.loadConfiguredTools();
  }

  /** Whether there is nothing to load, as with most agents after their first turn. */
  private get hasWhatTurnsNeed(): boolean {
    return this.auth === undefined && this._projectInstructions !== undefined && this._skillsInput === undefined && !this.hasConfiguredTools;
  }

  /** Everything that comes before the first model call: see `loop/prepare.ts`. */
  private async prepareTurn(prompt: string, previousResult: string | undefined, options?: AgentChatOptions, signal?: AbortSignal): Promise<PreparedTurn> {
    const turn = await prepareTurn({
      agent: this,
      knowledge: this._knowledgeInput,
      memory: this._memorySource,
      learning: this._learnConfig,
      templates: this._templates,
      toolSearch: this._toolSearchConfig,
      doomLoop: this._doomLoop,
      sendsSeed: this._useAISDKBackend || this._fetchWrapped,
      begin: (task) => { this._taskContext = task; },
      ready: () => (this.hasWhatTurnsNeed ? undefined : this.loadWhatTurnsNeed()),
      projectInstructions: () => this._projectInstructions,
      draftPlan: this.planning ? (asked, own) => this.draftPlan(asked, own, options) : undefined,
      defaults: () => ({
        temperature: this.defaultTemperature, streaming: this.streamEnabled, tools: this.tools, functions: this.toolFunctions, history: this.messages,
      }),
      define: (tools, functions) => this.processToolInputs(tools, [], functions),
      schemasOf: (opts) => this.schemasOf(opts),
    }, prompt, previousResult, options, signal);
    if (!this._useAISDKBackend) {
      warnAboutAISDKSetting();
      if (this.reasoningEffort === undefined
        && temperatureStopsReasoning(this.llm, turn.temperature, Boolean(turn.tools) && this._llmConfig?.api !== 'responses')) {
        warnAboutReasoning(this, this.llm);
      }
    }
    if (this._window) await followModel(this.contextManager, this.llm);
    return turn;
  }

  /** Everything that comes after the last one: see `loop/finish.ts`. */
  private finishTurn(
    prompt: string, response: string, turn: Pick<PreparedTurn, 'task' | 'toolsUsed'> & { toolCalls?: number }, signal: AbortSignal | undefined,
    typed?: TypedOutput,
  ): Promise<string> {
    return finishTurn({
      agent: this,
      templates: this._templates,
      rules: this.rules,
      guardrails: this.guardrails,
      context: this.contextManager,
      memory: this._memorySource,
      learning: this._learnConfig,
      selfImprove: this._selfImprove,
      ask: (content, model, own) => this.completeOnce([{ role: 'user', content }], { model, signal: own }),
      askWithTool: (asked, tool, own) => this.askWithSingleTool(asked, tool, own),
      proposed: (proposals) => { this.lastSkillProposals = proposals; },
    }, prompt, response, turn, signal, typed);
  }

  /**
   * One isolated model call offering exactly one tool, and nothing else.
   * Used by the skill review, whose whole guarantee is that it never runs
   * with the agent's own toolset.
   */
  private async askWithSingleTool(prompt: string, tool: unknown, signal?: AbortSignal): Promise<RawSkillToolCall[]> {
    const { askAside } = await import('./loop/side-requests');
    const { toolCalls } = await askAside(this, { messages: [{ role: 'user', content: prompt }], tools: [tool], toolChoice: 'auto', signal });
    return (toolCalls ?? []) as RawSkillToolCall[];
  }

  /** One attempt at a turn: the conversation as it stands now, and the loop that answers it. */
  private async runTurnOnce(
    turn: PreparedTurn,
    onToken: (token: string) => void,
    signal: AbortSignal | undefined,
    onEvent: ((event: AgentEvent) => void) | undefined,
  ): Promise<string> {
    if (Logger.debugging) await Logger.debug(`Agent ${this.name} starting with prompt: ${turn.prompt}`);
    const { transcript, tools } = turn;
    const history = turn.scope?.history ?? this.messages;
    try {
      if (!transcript.history) {
        transcript.history = history;
        this._window?.resume(transcript);
      }
      const messages: any[] = [
        ...this.systemMessages(turn.extraSystem),
        ...replayedMessages(history, transcript.sentFrom),
        { role: 'user', content: turn.promptContent },
      ];
      const roundsDone = transcript.begin(messages) || (turn.durable?.restore(messages, turn.replies) ?? 0);
      const fitContext = () => {
        this._window?.fit(transcript, this.contextManager, tools);
        return this._window?.summarize(transcript, this.contextManager, (content) => this.askForSummary(content, messages, signal), signal);
      };
      const fitting = fitContext();
      if (fitting) await fitting;
      if (!roundsDone) this._budget.ensureAffordable(billedName(this.llm), messages, this.defaultMaxTokens);

      // Until the run ends, so that callers can tell a completed run from a truncated one.
      this.lastStopReason = turn.stopReason = null;
      const end = await runLoop({
        port: leavingOutPictures(this.portToOwnModel(), transcript, () => this.llm),
        messages,
        tools,
        toolChoice: turn.toolChoice,
        schema: turn.outputSchema,
        ownWords: turn.ownWords,
        temperature: turn.temperature,
        signal,
        onToken: turn.streaming ? onToken : undefined,
        watchObject: turn.streaming ? turn.watchObject : undefined,
        roundsDone,
        maxRounds: this.maxIterations,
        repeats: turn.repeats,
        replies: turn.replies,
        unanswered: turn.durable?.takeUnanswered(),
        runTools: (calls) => {
          const run = () => this.processToolCalls(calls, signal, onEvent, turn);
          return turn.durable ? turn.durable.decided(messages[messages.length - 1].content, calls).then(run) : run();
        },
        addResults: (results) => addToolResults(messages, results as ToolAnswer[]),
        afterRound: fitContext,
        rest: async (...cut) => (await import('./loop/continuation')).withRest(this, turn, ...cut),
      });
      turn.answerFits = end.fits;
      turn.answerDecoded = end.decoded;
      this.lastStopReason = turn.stopReason = end.stopReason;
      // OpenAI's service prints itself what it does not stream.
      if (this._useAISDKBackend && (!turn.streaming || turn.outputSchema)) turn.print?.(end.text);
      if (end.atLimit) {
        void Logger.warn(`Agent ${this.name} may not call more tools in this run (maxIterations ${this.maxIterations}); it answers with what it has.`);
        if (!end.text) {
          throw new Error(
            `Agent ${this.name}: reached maximum tool-call iterations (${this.maxIterations}) without a final answer. ` +
            'Increase maxIterations in the agent config if the task legitimately needs more tool round-trips.'
          );
        }
      }
      return end.text;
    } catch (error) {
      // Preserve a more specific reason (e.g. 'max_steps') if already set.
      // `runTurn` says how a stopped run ended: this may be what it left behind.
      if (!signal?.aborted) {
        this.lastStopReason = turn.stopReason ??= isSuspended(error) ? 'suspended'
          : (error as { code?: unknown } | undefined)?.code === 'REFUSED' ? 'content_filtered' : 'error';
      }
      const { providerId: provider, modelId: model } = parseModelString(this.llm);
      if ((error as { modelName?: string } | undefined)?.modelName === 'unknown') nameModel(error, { provider, model });
      await logErrorOnce('Error in agent execution', error, signal);
      throw error;
    }
  }

  /**
   * Stream the agent's response token-by-token as an async iterable of plain
   * strings — mirrors Python's `Agent.iter_stream()`, which yields bare `str`.
   * This lets any host (browser, webview, React Native, server) render an
   * answer as it arrives, instead of only receiving the final string.
   *
   * Backpressure is free (the loop pulls) and cancellation is a single path:
   * breaking out of the `for await` runs the iterator's `return()`, which
   * detaches the token sink so no further tokens are queued.
   *
   * When the underlying execution path does not stream (e.g. `stream: false`),
   * and for a structured answer, whose streamed text is only a draft, the full
   * response from the terminal `finish` event is yielded as a single token, so
   * callers always receive the answer.
   *
   * Text that was yielded cannot be taken back. So with reflection, or with
   * guardrails that may send an answer back, each answer is held until it is final;
   * {@link Agent.streamEvents} shows it live and says when it is withdrawn.
   *
   * @param prompt - The user prompt to send to the agent.
   * @param opts - Optional {@link AgentStreamOptions} (e.g. `previousResult`).
   * @returns An async iterable of plain text tokens.
   * @example
   * ```typescript
   * for await (const token of agent.stream("Tell me a story")) {
   *   process.stdout.write(token);
   * }
   * ```
   */
  stream(prompt: string, opts?: AgentStreamOptions): AsyncIterable<string>;
  /** With a schema as `output`, the checked answer as JSON text, in one piece. {@link Agent.streamEvents} also gives its value. */
  stream<TSchema extends Schema | JsonSchema>(prompt: string, opts: AgentAnswerOptions<TSchema>): AsyncIterable<string>;
  async *stream(prompt: string, given?: AgentStreamOptions | AgentAnswerOptions<unknown>): AsyncIterable<string> {
    const opts = given as AgentStreamOptions | undefined;
    let sawDelta = false;
    const structured = this.answersInSchema(opts);
    const events = this.streamEvents(prompt, givesSchema(opts) ? withRunMark(opts, { whole: true }) : opts);
    for await (const event of !structured && this.answersMayChange(opts) ? settledEvents(events) : events) {
      if (event.type === 'text') {
        if (structured) continue;
        sawDelta = true;
        yield event.delta;
      } else if (event.type === 'finish') {
        // Non-streaming paths yield only a finish event; surface its text so
        // stream() never silently drops a successful response.
        if (!sawDelta && event.text) {
          yield event.text;
        }
      } else if (event.type === 'error') {
        throw event.error;
      }
    }
  }

  /** Whether an answer that was already streamed may be replaced by another. */
  private answersMayChange(opts?: AgentChatOptions): boolean {
    return this._reflectionConfig !== undefined
      || this.answersInSchema(opts)
      || (this.maxGuardrailRetries > 0 && this.guardrails.some((g) => g.onFail === 'block'));
  }

  private answersInSchema(opts?: AgentChatOptions): boolean {
    return !runStepOf(opts)?.draft && Boolean(givesSchema(opts) || (opts?.outputJson ?? opts?.outputPydantic ?? this.outputSchema));
  }

  /**
   * Stream structured {@link AgentEvent}s (text deltas, finish, error) — the
   * TypeScript analogue of Python's `stream_emitter` channel. Prefer
   * {@link Agent.stream} when you only need the text tokens.
   *
   * @param prompt - The user prompt to send to the agent.
   * @param opts - Optional {@link AgentStreamOptions} (e.g. `previousResult`).
   * @returns An async iterable of {@link AgentEvent}s: zero or more `text`
   * deltas followed by a single terminal `finish` (or `error`) event.
   * @example
   * ```typescript
   * for await (const event of agent.streamEvents("Hi")) {
   *   if (event.type === 'text') process.stdout.write(event.delta);
   *   else if (event.type === 'finish') console.log('\n', event.text);
   * }
   * ```
   */
  streamEvents(prompt: string, opts?: AgentStreamOptions): AsyncIterable<AgentEvent>;
  /**
   * With a schema as `output`, the `finish` event also has the checked value, as `event.output`. Before
   * it, `partial` events have what is written so far, as `event.partial`: nothing of that is checked.
   *
   * @example
   * ```typescript
   * for await (const event of agent.streamEvents('Plan a day in Paris', { output: Plan })) {
   *   if (event.type === 'partial') show(event.partial.stops ?? []);  // still growing, not checked
   *   if (event.type === 'finish') save(event.output);                // checked against the schema
   * }
   * ```
   */
  streamEvents<TSchema extends Schema>(prompt: string, opts: AgentAnswerOptions<TSchema>): AsyncIterable<AgentAnswerEvent<Infer<TSchema>, InputOf<TSchema>>>;
  streamEvents<TAnswer = unknown, TJson extends JsonSchema = JsonSchema>(prompt: string, opts: AgentAnswerOptions<TJson>): AsyncIterable<AgentAnswerEvent<Written<TAnswer>>>;
  streamEvents(prompt: string, opts?: AgentStreamOptions): AsyncIterable<AgentEvent>;
  async *streamEvents(prompt: string, given?: AgentStreamOptions | AgentAnswerOptions<unknown>): AsyncIterable<AgentEvent> {
    let opts = given as AgentStreamOptions | undefined;
    checkRunOptions(given, ['errorsAsNull', 'returnOutcome']);
    let queue: AgentEvent[] = [];
    let notify: (() => void) | null = null;
    let done = false;
    let cancelled = false;

    // Own controller so breaking the consumer's `for await` (which runs the
    // iterator's `return()`, landing in the finally below) aborts the upstream
    // provider request — otherwise tokens keep generating and billing after
    // the consumer stopped reading. A caller-supplied `opts.signal` is chained
    // in: aborting it aborts ours, so both paths stop the same request.
    const controller = linkAbortSignal(opts?.signal ?? this.signal);

    const wake = () => { const n = notify; notify = null; n?.(); };
    const provisional = this.answersMayChange(opts);
    const onToken = (token: string) => {
      if (cancelled) return;
      queue.push(provisional ? { type: 'text', delta: token, provisional } : { type: 'text', delta: token });
      wake();
    };
    // Structured events share the SAME queue as the text, which is what keeps
    // a tool call in its true position. A separate channel would let it arrive
    // before the sentence that introduced it, or after the one reporting its
    // result -- and a reader cannot tell a reordered transcript from a model
    // that genuinely said things in that order.
    const onEvent = (event: AgentEvent) => {
      if (cancelled) return;
      queue.push(event);
      wake();
    };

    // Of several that nobody has read yet, the last says it all: a slow reader gets fewer, not more to do.
    const onPartial = (partial: unknown) => {
      if (controller.signal.aborted) return;
      if (queue[queue.length - 1]?.type === 'partial') queue.pop();
      onEvent({ type: 'partial', partial });
    };

    const run = this.savingFiles(async (): Promise<{ text: string; output?: unknown }> => {
      if (givesSchema(opts)) {
        opts = await readOutputSchema(opts!, this._templates);
        if (!runMarkOf(opts)?.whole) (opts.output as unknown as TypedOutput).onPartial = onPartial;
      }
      const text = await this.runRecorded(prompt, opts?.previousResult, onToken, controller.signal, onEvent, opts);
      const typed = typedOutputOf(opts);
      return typed ? { text, output: await typed.read(text) } : { text };
    })
      .catch((error) => ({
        error: error instanceof Error ? error : new Error(String(error)),
      }))
      .finally(() => { done = true; wake(); });

    try {
      while (!done || queue.length > 0) {
        if (queue.length === 0) {
          await new Promise<void>((resolve) => { notify = resolve; });
          continue;
        }
        // Taken as a whole: shift() on a long backlog (a slow reader) costs
        // time for every event still waiting.
        const waiting = queue;
        queue = [];
        for (const event of waiting) yield event;
      }

      const result = await run;
      if ('error' in result) {
        yield { type: 'error', error: result.error };
        return;
      }
      yield { type: 'finish', ...result };
    } finally {
      // Breaking the consumer's loop lands here: stop feeding the sink and
      // abort the in-flight request so the provider stops generating (and
      // billing) rather than running to completion detached.
      cancelled = true;
      controller.unlink();
      if (!controller.signal.aborted) {
        controller.abort();
        // Not reading on is a choice, not a failure to report.
        expectAbort(controller.signal.reason);
      }
    }
  }

  /**
   * Send one message and return the reply, keeping conversation history.
   *
   * Rejects if the turn fails. Python's `Agent.chat` instead reports the error
   * and returns `None`; pass `{ errorsAsNull: true }` in `options` for that
   * contract, which changes the return type to `string | null` and nothing
   * else. See {@link AgentChatCallOptions.errorsAsNull} for what stays fatal.
   *
   * @param prompt - The user message.
   * @param previousResult - Substituted for `{{previous}}` in the prompt.
   * @param signal - Turn-scoped abort signal (Python parity: cancel_token).
   * @param options - Per-call options mirroring Python's `Agent.chat` keyword
   *   arguments (temperature, tools, outputJson, stream, toolChoice, seed, ...),
   *   plus the chat-only `errorsAsNull`.
   */
  // The default overload is declared first for two reasons that happen to
  // align. TypeScript resolves overloads top-down, so an existing caller keeps
  // `Promise<string>`; a call whose object literal carries `errorsAsNull: true`
  // fails this overload's excess-property check and falls through to the null
  // one below. The signature-parity extractor also reads the FIRST overload
  // (ts_extract.mjs, matches[0]) and flattens a param typed as a plain,
  // same-file interface -- so `options` must name `AgentChatOptions` directly
  // here, not `AgentChatCallOptions` and not an intersection, or Python's chat
  // keywords (temperature, tools, seed, ...) stop being seen and the gate fails.
  async chat(
    prompt: string,
    previousResult?: string,
    signal?: AbortSignal,
    options?: AgentChatOptions,
  ): Promise<string>;
  /** The same with pictures: `agent.chat([{ type: 'text', text: 'What is this?' }, createImagePart(url)])`. */
  async chat(
    prompt: AgentPromptParts,
    previousResult?: string,
    signal?: AbortSignal,
    options?: AgentChatOptions,
  ): Promise<string>;
  /** The same with the options right after the prompt: `agent.chat('Hi', { seed: 7 })`. */
  async chat(prompt: string | AgentPromptParts, options: AgentStreamOptions & { errorsAsNull: true }): Promise<string | null>;
  async chat(prompt: string | AgentPromptParts, options: AgentStreamOptions): Promise<string>;
  /** With a schema as `output`, the checked value: `(await agent.chat('Ada Lovelace, 36', { output: Person })).age`. */
  async chat<TSchema extends Schema>(prompt: string | AgentPromptParts, options: AgentAnswerOptions<TSchema> & { errorsAsNull: true }): Promise<Infer<TSchema> | null>;
  async chat<TSchema extends Schema>(prompt: string | AgentPromptParts, options: AgentAnswerOptions<TSchema>): Promise<Infer<TSchema>>;
  /** A plain JSON Schema has no type of its own: write it, `agent.chat<Person>(...)`, or get `unknown`. */
  async chat<TAnswer = unknown, TJson extends JsonSchema = JsonSchema>(prompt: string | AgentPromptParts, options: AgentAnswerOptions<TJson> & { errorsAsNull: true }): Promise<Written<TAnswer> | null>;
  async chat<TAnswer = unknown, TJson extends JsonSchema = JsonSchema>(prompt: string | AgentPromptParts, options: AgentAnswerOptions<TJson>): Promise<Written<TAnswer>>;
  /** What the run did, and how it ended: `agent.chat('Hi', { returnOutcome: true })`. */
  async chat<TAnswer = string, TYes extends true = true>(prompt: string | AgentPromptParts, options: WithOutcome<AgentRunOptions, TYes>): Promise<Ended<TAnswer>>;
  async chat<TSchema extends Schema, TYes extends true = true>(prompt: string | AgentPromptParts, options: WithOutcome<AgentAnswerOptions<TSchema>, TYes>): Promise<Ended<Infer<TSchema>>>;
  async chat<TAnswer = unknown, TJson extends JsonSchema = JsonSchema, TYes extends true = true>(prompt: string | AgentPromptParts, options: WithOutcome<AgentAnswerOptions<TJson>, TYes>): Promise<Ended<Written<TAnswer>>>;
  /** Options that say only at run time what they ask for, such as a variable of the type `AgentRunOptions`. */
  async chat<TMaybe extends boolean>(prompt: string | AgentPromptParts, options: MaybeOutcome<TMaybe>): Promise<string | EndedRun>;
  /** What `start` takes too, for `agent[method](...)`. */
  async chat(prompt: string, previousResult?: string | AgentStreamOptions): Promise<string>;
  // `errorsAsNull: false` is the default contract spelled out -- still a
  // rejection, still `Promise<string>`. It needs its own overload because the
  // one above types `options` as AgentChatOptions, which does not know the key.
  async chat(
    prompt: string,
    previousResult: string | undefined,
    signal: AbortSignal | undefined,
    options: AgentChatCallOptions & { errorsAsNull: false },
  ): Promise<string>;
  async chat<TAnswer = string, TYes extends true = true>(
    prompt: string | AgentPromptParts,
    previousResult: string | undefined,
    signal: AbortSignal | undefined,
    options: WithOutcome<AgentRunOptions, TYes>,
  ): Promise<Ended<TAnswer>>;
  async chat<TMaybe extends boolean>(
    prompt: string | AgentPromptParts,
    previousResult: string | undefined,
    signal: AbortSignal | undefined,
    options: MaybeOutcome<TMaybe>,
  ): Promise<string | EndedRun>;
  async chat(
    prompt: string,
    previousResult: string | undefined,
    signal: AbortSignal | undefined,
    options: AgentChatCallOptions & { errorsAsNull: true },
  ): Promise<string | null>;
  async chat(
    prompt: string | AgentPromptParts,
    previousResult?: string | AgentRunOptions | AgentChatCallOptions | AgentAnswerOptions<unknown> | WithOutcome<AgentAnswerOptions<unknown>>,
    signal?: AbortSignal,
    options?: AgentRunOptions & { errorsAsNull?: boolean },
  ): Promise<any> {
    [previousResult, signal, options] = readRunOptions<AgentRunOptions & { errorsAsNull?: boolean }>(previousResult as string | AgentChatCallOptions, signal, options);
    if (options?.returnOutcome) {
      return this.runForOutcome(options, (own) => Agent.prototype.chat.call(this, prompt as string, previousResult as string | undefined, signal, own));
    }
    if (givesSchema(options)) options = await readOutputSchema(options!, this._templates);
    const typed = typedOutputOf(options);
    try {
      const answer = await this.chatOrThrow(prompt as string, previousResult, signal, options as AgentChatCallOptions | undefined);
      return typed ? await typed.read(answer) : answer;
    } catch (error) {
      // Default: reject, as this SDK always has. Only a caller that asked for
      // Python's contract (`errorsAsNull`) gets `null`, and only for the
      // errors Python itself swallows.
      if (!options?.errorsAsNull) throw error;
      if (isTerminalChatError(error, signal ?? this.signal)) throw error;
      // Python calls display_error here; the failure must stay audible.
      await logErrorOnce('Error in LLM chat', error);
      return null;
    }
  }

  /** {@link Agent.chat}'s body: always rejects on failure. */
  private async chatOrThrow(
    prompt: string,
    previousResult?: string,
    signal?: AbortSignal,
    options?: AgentChatCallOptions,
  ): Promise<string> {
    [prompt, options] = readPromptParts(prompt, options);
    // Not this agent's conversation: its cached answers do not apply either.
    const scope = runScopeOf(options);
    if (scope && !scope.branch) return this.runRecorded(prompt, previousResult, undefined, signal, undefined, options);
    // Lazy init: restore history on first chat (like Python SDK)
    const restoring = this.initDbSession();
    if (restoring) await restoring;

    // Check cache first. previousResult is part of the key: it is substituted
    // into the prompt before the model sees it, so a different chained context
    // is a different call and must miss the cache.
    const run = (own = options) => this.savingFiles(() => this.runRecorded(prompt, previousResult, undefined, signal, undefined, own));
    if (!this.cache || options?.resumeRunId !== undefined) return run();
    return this.fromCache(this.cacheKeyFor(prompt, previousResult, options, scope?.history), run, prompt, options);
  }

  /** Whether a cached answer fits the schema that holds for this call, if there is one. */
  private async fitsSchema(answer: string, options: AgentChatOptions = {}): Promise<boolean> {
    const { answerSchema } = this.schemasOf(options);
    if (!answerSchema) return true;
    typedOutput ??= await import('./loop/typed-output');
    return new typedOutput.TypedOutput(answerSchema, this._templates).accepts(answer);
  }

  /** The cached answer, or the one of `run`, which is then cached. */
  private async fromCache(
    key: string | undefined, run: (options?: AgentChatOptions) => Promise<string>, prompt: string, options?: AgentChatOptions, onToken?: (token: string) => void,
  ): Promise<string> {
    if (key === undefined) return run();
    const typed = typedOutputOf(options);
    const { response: cached, stopReason = 'completed' } = this.getCachedResponse(key) ?? {};
    // Two schemas with one JSON form share a key, and may still check different things.
    if (cached && await (typed ? typed.accepts(cached) : this.fitsSchema(cached, options))) {
      // A served cache hit is still what the agent produced this turn, so
      // getResult() must reflect it -- runTurn (which records _lastResult) is
      // skipped on this path, so record it here.
      onToken?.(cached);
      this.lastStopReason = stopReason;
      // Nothing was done, so there is no run in the journal either.
      if (this.durable) this.lastDurableRunId = undefined;
      runMarkOf(options)?.log?.turns.push({ prompt, answer: cached, stopReason, calls: [], cached: true });
      return (this._lastResult = cached);
    }
    // Not `lastStopReason`: another run of this agent may end meanwhile.
    const { turns = [] } = runMarkOf(options) ?? {};
    const response = await run(withRunMark(options, { turns }));
    const last = turns[turns.length - 1];
    // The next try may get the rest.
    if (!last?.turn?.restMissing) this.cacheResponse(key, response, last?.stopReason);
    return response;
  }

  /**
   * Run a task on this agent.
   *
   * Python parity: `praisonaiagents/agent/execution_mixin.py` (`Agent.execute`)
   * takes a TASK -- `task.description` if the argument has one, else
   * `str(task)` -- and runs it through `chat()`. This method does the same, so
   * a port of `agent.execute(task)` behaves the way the Python it came from
   * behaves.
   *
   * The forms, precisely:
   *
   * - `execute()` -- no task named: runs the agent's own `instructions`, the
   *   same fallback {@link Agent.start} uses for `start()`. Unchanged.
   * - `execute(task)` where `task` is a string: runs that string as the task.
   * - `execute(task)` where `task` is task-like (anything with a string
   *   `description`, e.g. a {@link Task}): runs `task.description`.
   * - `execute(task)` with any other value: runs `String(task)`, matching
   *   Python's `str(task)` fallback.
   * - `context` (second argument) is prior output to chain in: it is
   *   substituted for the `{{previous}}` placeholder in the resolved prompt,
   *   exactly as {@link Agent.chat}'s `previousResult` is. An array is joined
   *   with blank lines. Python accepts `context` on `execute()` and ignores
   *   it; honouring it here is additive, and no Python program can tell.
   *
   * BREAKING (v2): before this, the single argument was the previous result
   * and the agent always ran its own `instructions`, so `execute(taskText)`
   * discarded `taskText` unless the instructions contained `{{previous}}`.
   * That chaining call is now written `execute(undefined, previousResult)`,
   * which reproduces the old behaviour exactly.
   *
   * @param task - The task to run, or omitted to run the agent's instructions.
   * @param context - Prior output, substituted for `{{previous}}`.
   * @returns The agent's response. Rejects on failure (see {@link Agent.chat}
   *   for the `errorsAsNull` opt-in to Python's return-null contract).
   */
  async execute(task?: AgentExecuteTask | null, context?: string | string[] | null): Promise<string> {
    return this.chat(resolveExecutePrompt(task, this.instructions), joinContext(context));
  }

  /**
   * Get the session ID for this agent
   */
  getSessionId(): string {
    return this.sessionId;
  }

  /**
   * Get the run ID for this agent
   */
  getRunId(): string {
    return this.runId;
  }

  /**
   * The text this agent produced on its most recent completed turn.
   *
   * `null` until the agent has run. A turn that throws (or is cancelled)
   * leaves the previous value in place -- the field records the last result
   * there WAS, not the last attempt. Streaming runs are included: the value is
   * the full assembled response, recorded when the run completes.
   *
   * There is no Python counterpart -- Python callers keep the return value of
   * `chat()`/`start()`. This exists for hosts that hand an `Agent` to one
   * component and read its output from another; before this it was hard-coded
   * to `null` and so could never do that.
   *
   * @returns The last response text, or `null` if the agent has not produced one.
   */
  getResult(): string | null {
    return this._lastResult;
  }

  /**
   * Tokens, cost in USD and model calls of this agent so far, over all its
   * runs (Python's `cost_summary`). Counted from the usage each provider
   * reports, also for plans, critiques, summaries and guardrails given as text.
   */
  get costSummary(): AgentCostSummary {
    return this._budget.summary();
  }

  /** `costSummary.cost`: USD spent by this agent so far (Python's `total_cost`). */
  get totalCost(): number {
    return this._budget.totalCost;
  }

  /** `costSummary` for each model, and the last calls: what the reports of a team are made of. */
  get usageDetails(): AgentUsageDetails {
    return this._budget.details();
  }

  getInstructions(): string {
    return this.instructions;
  }

  /**
   * Get the full conversation history, including tool context.
   *
   * The returned messages carry `tool_calls` and `tool_call_id`, so persisting
   * this output is a lossless way to save a chat — a tool-calling conversation
   * survives the round-trip through {@link Agent.setHistory}. The array and its
   * messages are copied on read: mutating the result does not change the
   * agent's state.
   *
   * @returns A copy of the conversation history.
   */
  getHistory(): AgentMessage[] {
    return this.messages.map(m => this.copyMessage(m));
  }

  /**
   * Restore a previously saved conversation so the model regains its memory of
   * it. Without this, reopening a saved chat renders the transcript on screen
   * while the model behaves as though the conversation never happened.
   *
   * Input is validated because it comes from disk, and disk contents outlive
   * the code that wrote them. A malformed history accepted here would fail on
   * the *next* model call, far from the code that loaded it, so it is refused
   * loudly and immediately:
   *
   * - a non-array input, or a message that is not an object, is rejected
   * - an unknown `role` is rejected
   * - a `tool` message whose `tool_call_id` matches no preceding `tool_calls`
   *   entry is rejected (an orphaned tool result is a 400 from every provider)
   *
   * What is left of a tool round that was cut in two, or filtered, is left out:
   * results at the very start, and calls that lack a result.
   *
   * `system` messages: a leading `system` message is accepted and stripped.
   * `start()` prepends the agent's own instructions as the system prompt on
   * every run, so keeping a restored one would double it. Any non-leading
   * `system` message is rejected as malformed.
   *
   * The input is copied on write, mirroring {@link Agent.getHistory}'s copy on
   * read: mutating the array you pass in does not change the agent's state.
   *
   * @param messages The conversation to restore, e.g. from `getHistory()`.
   * @throws {Error} If the history is malformed (see rules above).
   */
  setHistory(messages: readonly AgentMessage[]): void {
    if (!Array.isArray(messages)) {
      throw new Error('setHistory: expected an array of messages');
    }

    const validRoles = new Set(['system', 'user', 'assistant', 'tool']);
    const knownToolCallIds = new Set<string>();
    const restored: Array<{ role: string; content: string | null; tool_calls?: any[]; tool_call_id?: string; name?: string }> = [];

    for (let i = 0; i < messages.length; i++) {
      const msg = messages[i];
      if (typeof msg !== 'object' || msg === null || Array.isArray(msg)) {
        throw new Error(`setHistory: message at index ${i} is not an object`);
      }
      if (!validRoles.has(msg.role)) {
        throw new Error(`setHistory: message at index ${i} has unknown role "${msg.role}"`);
      }
      if (msg.role === 'system') {
        // A leading system message is redundant with the instructions start()
        // prepends, so strip it. Anywhere else it is malformed.
        if (i === 0) continue;
        throw new Error(`setHistory: unexpected system message at index ${i} (only a leading system message is allowed)`);
      }
      if (msg.role === 'tool') {
        if (restored.length === 0) continue;
        if (!msg.tool_call_id || !knownToolCallIds.has(msg.tool_call_id)) {
          throw new Error(`setHistory: tool message at index ${i} has orphaned tool_call_id "${msg.tool_call_id}" (no preceding assistant tool call matches it)`);
        }
      }
      if (Array.isArray(msg.tool_calls)) {
        for (const call of msg.tool_calls) {
          if (call && typeof call.id === 'string') {
            knownToolCallIds.add(call.id);
          }
        }
      }
      restored.push(this.copyMessage(msg));
    }

    this.messages = completeToolRounds(restored);
    // The history given here is the conversation: a later restore must not replace it.
    this.dbInitialized = true;
    this._savedUnrestored = undefined;
    // Replacing the conversation invalidates any cached answers keyed by prompt
    // alone: a repeat prompt must be re-evaluated against the restored history,
    // not served the previous conversation's response.
    this.responseCache.clear();
  }

  /**
   * Deep-copy a single message so neither getHistory() nor setHistory() shares
   * the caller's mutable references (tool_calls is an array of objects).
   */
  private copyMessage(m: AgentMessage | { role: string; content: string | null; tool_calls?: any[]; tool_call_id?: string; name?: string }): any {
    const copy: any = { role: m.role, content: m.content };
    if (m.tool_calls) {
      // Whole: Gemini wants the signature back that it put on a call.
      copy.tool_calls = m.tool_calls.map((c: any) => ({ ...c, function: c.function && { ...c.function } }));
    }
    if (m.tool_call_id) {
      copy.tool_call_id = m.tool_call_id;
    }
    // Preserve the tool name so a restored tool result keeps a non-empty
    // toolName when converted for the AI SDK backend (adapter.ts toAISDKPrompt).
    if (m.name) {
      copy.name = m.name;
    }
    return copy;
  }

  /**
   * Clear conversation history (in memory and optionally in DB)
   */
  async clearHistory(clearDb: boolean = true): Promise<void> {
    this.messages = [];
    if (clearDb) await this.openSessionFiles();
    if (this._savedUnrestored) {
      // The next turn would try the failed read again and bring the old chat back.
      this._savedUnrestored = undefined;
      this.dbInitialized = true;
    }
    if (clearDb && this.dbAdapter) {
      try {
        await this.dbAdapter.deleteMessages(this.sessionId);
        Logger.debug(`Cleared history for session ${this.sessionId}`);
      } catch (error) {
        Logger.warnAlways(`Agent ${this.name}: the saved chat ${this.sessionId} could not be cleared:`, error);
      }
    }
  }

  /**
   * Clear response cache
   */
  clearCache(): void {
    this.responseCache.clear();
  }

  /**
   * The client for this agent's model: a built-in one where there is one, else the AI SDK
   * Lazy initialization - backend is only resolved on first use
   */
  async getBackend(): Promise<LLMProvider> {
    if (this._backend) {
      return hookedModel(this, this.llm, tracedProvider(this._backend));
    }
    if (this._home) {
      const { isNameOnOwnServer } = await import('../llm/backend-resolver');
      // Only here is it known that what is before the slash is no provider: such a model is one more on the caller's server.
      const home = this._home;
      if (home?.baseURL && home.providers.includes('openai') && !this._baseURL && isNameOnOwnServer(this.llm, home.baseURL)) pointAtModel(this, this.llm, home);
    }

    const loading = (this._backendPromise ??= (async () => {
      const { resolveBackend } = await import('../llm/backend-resolver');
      // Forward the per-agent apiKey/baseURL so a bare claude-*/gemini-*
      // that now routes here can authenticate on the same key the caller
      // gave the constructor -- not only via a provider env var. `this._fetch`
      // is the wrapped fetch that carries `auth` provider headers (user
      // agent, beta flags); without forwarding it, a subscription route on
      // the AI SDK path would omit the headers the provider requires.
      const config = (this._apiKey || this._baseURL || this._fetch || this.defaultMaxTokens)
        ? {
            ...(this._apiKey ? { apiKey: this._apiKey } : {}),
            ...(this._baseURL ? { baseUrl: this._baseURL } : {}),
            ...(this._fetch ? { fetch: this._fetch } : {}),
            ...(this.defaultMaxTokens ? { maxTokens: this.defaultMaxTokens } : {}),
          }
        : undefined;
      const result = await resolveBackend(this.llm, { config });
      const provider = this.meteredProvider(this.withoutOwnRetries(result.provider), this.llm);
      Logger.debug(`Agent ${this.name} using ${result.source} backend for ${this.llm}`);
      return { ...result, provider };
    })());
    const result = await loading;
    // After a `switchModel()` meanwhile this model is only for the request that asked for it.
    if (this._backendPromise === loading) {
      this._backend = result.provider;
      this._backendSource = result.source;
    }
    return hookedModel(this, this.llm, tracedProvider(result.provider));
  }

  /**
   * Get the backend source (ai-sdk, native, custom, or legacy)
   */
  getBackendSource(): 'ai-sdk' | 'native' | 'custom' | 'legacy' {
    return this._backendSource;
  }

  /**
   * Embed text: OpenAI models with the built-in client, others with the AI SDK.
   * The agent's key and address are used for the embedding models of its own provider,
   * unless `setEmbeddingConfig()` has a key or an address.
   * 
   * @param text - Text to embed (string or array of strings)
   * @param options - Embedding options
   * @returns Embedding vector(s)
   * 
   * @example Single text
   * ```typescript
   * const embedding = await agent.embed("Hello world");
   * ```
   * 
   * @example Multiple texts
   * ```typescript
   * const embeddings = await agent.embed(["Hello", "World"]);
   * ```
   */
  async embed(text: string | string[], options?: { model?: string }): Promise<number[] | number[][]> {
    const [settings, { embed, embedMany }] = await Promise.all([this.embeddingSettings({ model: options?.model }), import('../llm/embeddings')]);
    return Array.isArray(text) ? (await embedMany(text, settings)).embeddings : (await embed(text, settings)).embedding;
  }

  /** `own`, with this agent's key and server where they fit and nothing else is set. */
  private async embeddingSettings(own: EmbeddingOptions): Promise<EmbeddingOptions> {
    const [{ settingsOfAgent }, { isNameOnOwnServer }] = await Promise.all([import('../embeddings'), import('../llm/backend-resolver')]);
    await this.ensureAuthCredentials();
    return settingsOfAgent({
      provider: this._useAISDKBackend && !isNameOnOwnServer(this.llm, this._baseURL || undefined) ? parseModelString(this.llm).providerId : 'openai',
      apiKey: this._apiKey, baseUrl: this._baseURL, fetch: this._plainFetch,
    }, own);
  }

  /**
   * Get the model string for this agent
   */
  getModel(): string {
    return this.llm;
  }

  /**
   * Ask another model from the next request on. The conversation is kept; the
   * key, the address and the headers are used only for the provider they were
   * given for, also when the agent comes back to it.
   * Python parity: `Agent.switch_model`.
   */
  switchModel(newModel: string): void {
    pointAtModel(this, newModel);
    this._llmExplicit = true;
  }

  /** `autonomy: { snapshot: true }`: the files before each run. */
  private async fileHistory(): Promise<FileHistory | undefined> {
    const { enabled, snapshot, snapshotDir } = this._autonomyConfig ?? {};
    if (!enabled || !snapshot) return undefined;
    const { FileHistory } = await loadNodeOnly<typeof import('../snapshot/file-history')>('snapshot/file-history');
    return (this._fileHistory ??= new FileHistory(undefined, snapshotDir));
  }

  /** A run between the two states of the files that {@link undo} compares. */
  private savingFiles<T>(run: () => Promise<T>): Promise<T> {
    return this._autonomyConfig?.snapshot ? this.betweenSnapshots(run) : run();
  }

  private async betweenSnapshots<T>(run: () => Promise<T>): Promise<T> {
    const failed = (error: any) => void Logger.warnAlways(`Agent ${this.name}: the files could not be saved, so this run cannot be undone: ${error?.message ?? error}`);
    const files = await this.fileHistory().catch(failed);
    const saved = await files?.begin().catch(failed);
    try {
      return await run();
    } finally {
      if (files && saved) await files.end(saved).catch(failed);
    }
  }

  private async fileChange<T>(run: (files: FileHistory) => Promise<T>, otherwise: T): Promise<T> {
    try {
      const files = await this.fileHistory();
      if (files) return await run(files);
      Logger.warnAlways(`Agent ${this.name}: undo(), redo() and diff() need autonomy: { snapshot: true }, which saves the files before each run.`);
    } catch (error) {
      Logger.warnAlways(`Agent ${this.name}: the files could not be read or put back: ${(error as Error)?.message ?? error}`);
    }
    return otherwise;
  }

  /**
   * Take back what changed in the project's files during the last run, also when
   * somebody else changed it meanwhile. Files that were changed after the run stay
   * as they are, and a warning names those that the run had changed too. False when
   * there is no run, or nothing of it could be taken back. Needs
   * `autonomy: { snapshot: true }` and git; files that `.gitignore` names are left
   * alone. Python parity: `Agent.undo`, which puts every file back.
   */
  undo(): Promise<boolean> {
    return this.fileChange((files) => files.undo(), false);
  }

  /** Bring back what the last {@link Agent.undo} took away, except files changed since. Python parity: `Agent.redo`. */
  redo(): Promise<boolean> {
    return this.fileChange((files) => files.redo(), false);
  }

  /** The files changed since before the first run that can still be undone. Python parity: `Agent.diff`. */
  diff(): Promise<FileDiff[]> {
    return this.fileChange((files) => files.diff(), []);
  }

  /**
   * This agent as a tool for the `tools` of another agent. It is given only the
   * input the other agent writes, and neither conversation is mixed into the other.
   * Python parity: `Agent.as_tool`; the default name is `invoke_<agent name>`.
   */
  asTool(description?: string, toolName?: string): AgentAsTool {
    return agentAsTool(this, description, toolName);
  }
}

// AgentTeam and its aliases live in ./team, and are re-exported from
// `./index` (`praisonai`, `praisonai/agent`) -- NOT from here.
//
// They used to be re-exported from this file too, for the `./simple` and
// `./agent/simple` specifiers. That cost 19.7kB on every phone. `src/mobile.ts`
// -- the webview allowlist -- takes `Agent` from THIS module, and a value
// re-export is a static import: it put ./team and its four helpers
// (team-manager, team-options, team-memory, team-planning) on the graph of a
// bundle that deliberately does not export AgentTeam and has no path that can
// construct one. esbuild cannot drop it: the two modules formed a cycle, and
// the re-export is a side-effect import of a module it cannot prove pure.
//
// TYPES still come from here, because `export type` is erased and costs
// nothing. Only the three classes moved, and only one specifier deep --
// `praisonai/agent` serves them, as does `praisonai` itself.
export type {
  AgentTeamProcess,
  AgentTeamConfig,
  AgentTeamStartOptions,
  AgentTeamStartDictOptions,
  AgentTeamStartOptionsInput,
  PraisonAIAgentsConfig,
  AgentsConfig,
} from './team';
