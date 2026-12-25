import { stopReasonFor } from './finish-reason';
import { cancelledOr, cutObjectError, invalidOutputError } from '../llm/answer-outcome';
import { isSchemaObject, jsonSchemaOf, looksLikeJsonSchema } from '../schema/to-json-schema';
import { functionTool, normalizeTools, parseToolArguments, pluginTools, type AgentTools } from '../tools/agent-tools';
import { OpenAIService } from '../llm/openai-service';
import { isTransientError, requestedDelayMs, wait } from '../llm/retry';
import { timerDelay } from '../utils/timers';
import { setHidden } from '../utils/hidden';
import { Logger } from '../utils/logger';
import { expectAbort, logErrorOnce } from '../utils/log-once';
import type { ChatCompletionTool } from 'openai/resources/chat/completions';
import type { DbAdapter, DbMessage, DbRun } from '../db/types';
import type { LLMProvider, ModelSettings } from '../llm/providers/types';
import type { BackendResolutionResult } from '../llm/backend-resolver';
import { ApprovalManager } from '../ai/tool-approval';
import { askApproval, askBeforePlacing, wasApproved, createDefaultApprovalManager, resolveApprovalOption } from './features/approval-gate';
import { settledEvents, TurnTranscript } from './features/turn-transcript';
import { keepTurn, ranOutOfTime, resolveTimeLimit, runTurnUntil } from './features/turn-end';
import { planToolRound, runToolRound } from './features/tool-round';
import { answerAtLimit, RepeatGuard, roundToolChoice, wrapUpMessage } from './features/step-limit';
import { completeToolRounds, ConversationWindow, followModel, replayedMessages, restoredMessages } from './features/conversation-window';
import { linkAbortSignal } from '../utils/abort-link';
import { connectionOf, getEnv, isOpenAIHost } from '../llm/openaiClientOptions';
import { openaiSettings, withOpenAISettings } from '../llm/openai-settings';
import { resolveDefaultModel } from '../llm/default-model';
import { randomUUID } from '../utils/uuid';
import { ignoresTemperature, parseModelString } from '../llm/model-string';
import { attributionHeaders, fetchWithAttribution } from '../llm/attribution';
import { nvidiaNimReasoningKwargs } from '../llm/providers/ai-sdk/nvidia-nim';
import { hasNoEffect, notYetHonoured, unhonouredFor } from '../utils/parity-notice';
import { Handoff, promptWithHandoffInstructions } from './handoff';
import { ambientHandoffChain } from './handoff-context';
import { agentAsTool, type AgentAsTool } from './features/as-tool';
import { pointAtModel, runWithFallback, type Home } from './features/fallback-models';
import { loadNodeOnly } from './features/node-only';
import type { FileDiff, FileHistory } from '../snapshot/file-history';
import type { ProjectInstructions, ProjectInstructionsConfig } from './project-instructions';
import { currentTurnSeed, registerScopedAgent, runScopeOf, runStepOf, withRunStep, withTurnSeed, type RunScope } from './run-scope';
import type { AutonomyResult, RunAutonomousOptions, RunHost, RunInternals } from './autonomous-run';
import type { GoalStore, RunGoalOptions } from '../goal/loop';
import type { EvaluationLoopResult, RunUntilOptions } from '../eval/loop';
import { resolveMemory, type AgentMemoryConfig, type MemorySource, type MemoryStoreLike } from '../memory/source';
import type { MemoryProtocol } from '../memory/adapters';
import type { KnowledgeBase } from '../knowledge/rag';
import type { RAG, RAGQueryOptions } from '../rag/pipeline';
import type { ContextPack, RAGResult } from '../rag/models';
import { Guardrail, GuardrailRetry, expandGuardrails, type GuardrailSettings, type GuardrailConfig, type GuardrailContext, type GuardrailResult } from '../guardrails';
import { LLMGuardrail } from '../guardrails/llm-guardrail';
import type { HooksManager, HookEvent, HookHandler, HookOptions } from '../hooks/manager';
import { ContextManager, type ContextManagerConfig } from '../context/manager';
import { RulesManager, createSafetyRules, type Rule, type RulesManagerConfig } from '../memory/rules-manager';
import type { SkillsInput } from '../skills';
import type { PlanningAgentConfig, Plan } from '../planning';
import type { LLMConfig } from '../llm';
import type { Task, TaskOutput } from './types';
import {
  buildMultimodalPrompt,
  readPromptParts,
  readRunOptions,
  resolveTaskContext,
  withTaskContext,
  type AgentPromptParts,
  type PromptPart,
  type TaskContext,
} from './features/chat-options';
import { loadSkills, loadToolsetTools, resolveToolsetToolNames } from './features/toolsets';
import {
  resolveKnowledgeInput,
  searchKnowledge,
  warnOfStore,
  type AgentKnowledgeInput,
  type AgentKnowledgeStore,
  type ResolvedKnowledge,
} from './features/knowledge-input';
import type { ConfiguredKnowledge } from './features/knowledge-store';
import type { EmbeddingOptions } from '../llm/embeddings';
import { resolveLearnConfig, type LearnConfig } from './features/learn';
import { resolveModelInput, type AgentModelInput } from './features/model-input';
import { isAISDKModelObject } from '../llm/providers/ai-sdk/model-object-types';
import { checkModelSettings, modelSettingsOf, withModelSettings } from './features/model-settings';
import { executeWithToolConfig, resolveToolConfig, truncateToolOutput, type ToolConfig } from './features/tool-config';
import {
  resolveAgentRuntime,
  runTurnOnRuntime,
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
import {
  resolveSelfImprove,
  runSkillReviewTurn,
  type RawSkillToolCall,
  type SelfImproveConfig,
  type SkillProposal,
} from './features/self-improve';
import {
  doomLoopMessage,
  DoomLoopTracker,
  levelApproves,
  resolveAutonomy,
  type AutonomyConfig,
} from './features/autonomy';
import type { ToolContext } from '../tools/decorator';
import { resolveBudget, type AgentBudget, type AgentCostSummary, type AgentUsageDetails, type BudgetExceededAction } from './features/budget';
// Type-only: the learn stores import fs/os/path at their top level, and a
// value import would put them on this file's graph, which the webview gate
// rejects. The manager is constructed on first use instead.
import type { LearnManager } from '../memory/learn';
import { traced, tracedProvider, tracedTurn } from '../trace/active';
import { countsUsage } from '../telemetry/switch';
import type { RunRecorder } from '../db/run-recorder';
import {
  beforeTool, completeHooks, hookedModel, resolveAgentHooks, runToolWithHooks, runWithHooks, startHooks,
  type HookedCall, type HookedChunk, type PythonHookEvent,
} from './features/agent-hooks';
import { resolveToolSearch, resolveUnderlyingCall } from './features/tool-search-option';
import type { ToolSearchAssembly } from './features/tool-search';
import type { HooksConfig, OutputConfig, ToolSearchConfig } from '../config';
import { resolveOutput, runWithOutput, withOutputSettings, type AgentOutput } from './features/output';
import {
  applyPromptTemplate,
  applyResponseTemplate,
  applySystemTemplate,
  responseTemplateIsWrapper,
  resolveTemplates,
  type TemplateConfig,
} from './features/templates';
import {
  runReflectionLoop,
  resolveReflection,
  type ReflectionConfig,
  type ReflectionRound,
} from './features/reflection';
import {
  delegateToBackend,
  resolvePlacement,
  type BackendDelegationOptions,
  type ManagedBackendLike,
  type ToolPlaceLike,
} from './features/placement';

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
    end: () => { if (open) writeTokenToStdout('\n'); },
  };
}

/**
 * Terminal reason for the most recent agent run, mirroring Python's
 * `Agent.last_stop_reason`. Lets callers distinguish a completed run from a
 * truncated one instead of both looking identical.
 */
export type StopReason =
  | 'completed'
  | 'max_steps'
  | 'cancelled'
  /** `maxExecutionTime` was used up. */
  | 'timeout'
  | 'error'
  /** The model's token limit cut the answer; the text is what there was. */
  | 'length_truncated'
  /** The provider withheld all or part of the answer. */
  | 'content_filtered';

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

/** Options for `new Agent({ ... })`. All of them are optional. */
export interface SimpleAgentConfig {
  /**
   * Agent instructions/system prompt. Optional: when omitted the prompt is
   * built from role/goal/backstory, else a default assistant prompt is used.
   * Python parity: instructions (Optional[str]).
   */
  instructions?: string;
  /** Agent name (auto-generated if not provided) */
  name?: string;
  /**
   * Print the answer while it arrives. Default: on a terminal only. `true` also prints when
   * the output goes to a pipe or a file; `false` never writes to stdout and hides warnings.
   */
  verbose?: boolean;
  /**
   * What to print: "silent", "verbose", "status" (tool calls), "trace" (with times), "debug"
   * (with tokens and cost), "editor" (numbered steps), "json" (one JSON object per line), a file
   * name to save each answer to, or an OutputConfig. Wins over `verbose`.
   * @remarks Python parity: output (Optional[Union[bool, str, 'OutputConfig']]).
   */
  output?: boolean | string | OutputConfig;
  /** Enable pretty output formatting */
  pretty?: boolean;
  /** 
   * LLM model to use. Accepts:
   * - Model name: "gpt-6-luna", "claude-3-sonnet"
   * - Provider/model: "openai/gpt-6-luna", "anthropic/claude-3"
   * Default: "gpt-6-luna"
   * Also accepts an LLMConfig object ({ model, temperature, maxTokens,
   * apiKey, baseURL }), an AI SDK model object such as openai("gpt-6-luna"), or a
   * model object that answers by itself (any LLMProvider, such as
   * ScriptedModel). Python parity: llm (Optional[Union[str, Any]]).
   */
  llm?: AgentModelInput;
  /**
   * Canonical model name as documented by the Python SDK. `llm` remains
   * accepted; when both are given `model` wins. Takes the same values as `llm`.
   * Python parity: model (Optional[Union[str, Any]]).
   */
  model?: AgentModelInput;
  /**
   * API key for the LLM provider. Mirrors Python's per-agent `api_key`
   * (agent/agent.py). Falls back to OPENAI_API_KEY when omitted.
   */
  apiKey?: string;
  /**
   * Base URL for the LLM provider. Mirrors Python's per-agent `base_url`
   * (agent/agent.py). Useful for OpenAI-compatible endpoints.
   */
  baseURL?: string;
  /**
   * Custom fetch implementation. Lets a host route provider egress through
   * native code (e.g. a Tauri command), keeping the API key out of the JS
   * heap and avoiding CORS for embedded webviews. Implies browser support.
   */
  fetch?: typeof fetch;
  /** Enable markdown formatting in responses */
  markdown?: boolean;
  /** Enable streaming responses (default: true) */
  stream?: boolean;
  /**
   * Tools available to the agent.
   * Plain functions, `tool()` and `createTool()` tools, AI SDK tools, MCP tools
   * or OpenAI tool definitions, in a list; or a named set, `{ weather: tool }`.
   * Anything else throws.
   */
  tools?: AgentTools;
  /**
   * JSON Schema for structured output (mirrors Python's output_json /
   * output_pydantic). When set, responses are constrained via OpenAI's
   * response_format json_schema and the raw JSON string is returned.
   */
  outputSchema?: Record<string, any>;
  /** Name for the outputSchema (default: "response") */
  outputSchemaName?: string;
  /** Map of tool function implementations */
  toolFunctions?: Record<string, Function>;
  /**
   * Human-in-the-loop approval gate for tool calls (mirrors Python's
   * `approval`). When `true`, every tool call is answered by the backend set
   * with `setApprovalBackend()`, or by a y/n prompt on the terminal; with
   * neither, the call is refused. Pass an `ApprovalManager` instance to use
   * custom handlers / auto-approve-deny rules (e.g. a UI responder). Denied
   * calls are reported back to the model as the tool result rather than
   * throwing, so it can course-correct. Any other value throws. Default: off.
   */
  approval?: boolean | ApprovalManager;
  /**
   * Maximum number of tool-call round-trips (default: 20, matching Python's
   * `ExecutionConfig.max_iter`). When they are used up, the model is asked once
   * more, without tools, for the best answer it can give, and the run ends with
   * `lastStopReason = 'max_steps'`. It throws only when there is no text at all.
   */
  maxIterations?: number;
  /**
   * Seconds one run may take, with its model calls, retries, tools and handoffs
   * (Python's `ExecutionConfig.max_execution_time`). The run then ends at once with
   * a `ModelAnswerError` whose code is `TIME_LIMIT`, and `lastStopReason` is
   * `'timeout'`. It is not tried again. Unset or `0` means no limit.
   */
  maxExecutionTime?: number;
  /**
   * Maximum number of tool calls executed within a single round-trip
   * (default: 10, matching Python's `ExecutionConfig.max_tool_calls_per_turn`).
   * Calls beyond this cap are not run, and the model is told so.
   */
  maxToolCallsPerTurn?: number;
  /**
   * Maximum USD this agent may spend on model calls over its lifetime
   * (Python's `ExecutionConfig.max_budget`). Cost comes from provider-reported
   * token usage priced with `MODEL_PRICING` (unknown models use its `default`
   * entry). Unset or `0` means no budget.
   */
  maxBudget?: number;
  /**
   * What happens once `maxBudget` is reached (Python's
   * `ExecutionConfig.on_budget_exceeded`, default `'stop'`): `'stop'` throws
   * `BudgetExceededError` and refuses every later model call on this agent, and
   * before that a turn whose estimated cost would reach it (its messages, and an
   * answer of `maxTokens`, or 1024 tokens). A call that was paid for and crossed it
   * leaves its answer in the error's `partialText`.
   * `'warn'` logs, and a function is called with `(totalCost, maxBudget)`.
   */
  onBudgetExceeded?: BudgetExceededAction;
  /** Database adapter for persistence */
  db?: DbAdapter;
  /**
   * Session ID for conversation persistence (auto-generated if not provided).
   * Without a `db`, an agent that is given one keeps its conversation in a file
   * below `~/.praisonai`, as in Python; `autoPersist: false` and
   * `autoRestore: false` turn that off.
   */
  sessionId?: string;
  /** Run ID for tracing (auto-generated if not provided). With a `db`, all turns under a given id are one run. */
  runId?: string;
  /**
   * Send the agent's name, run id and session id with each model request, as the
   * headers `X-Agent-Id`, `X-Run-Id` and `X-Session-Id`, for a gateway or proxy
   * of yours (default: false). A model object of your own, other than one of the
   * AI SDK, sends its own headers.
   */
  attribution?: boolean;
  /** Max messages to restore from history (default: 100) */
  historyLimit?: number;
  /** Auto-restore conversation history from db (default: true) */
  autoRestore?: boolean;
  /** Auto-persist messages to db (default: true) */
  autoPersist?: boolean;
  /** Answer a prompt that `chat()` or `start()` was given before from memory, for `cacheTTL` seconds. `stream()` always asks the model. */
  cache?: boolean;
  /** Cache TTL in seconds (default: 3600) */
  cacheTTL?: number;
  /**
   * Count this agent's runs, tool calls, model requests and errors in
   * `getTelemetry()`: names, durations and token counts, never prompts or
   * answers. Default: only after `enableTelemetry()` or with
   * `PRAISONAI_TELEMETRY_ENABLED=true`; `false` leaves this agent out even then.
   */
  telemetry?: boolean;
  
  /**
   * Default abort signal for cancellation. Aborting it stops the underlying
   * provider request (a working Stop button). An explicit signal passed to
   * chat()/start() takes precedence over this. Mirrors Python's
   * interrupt_controller / cancel_token.
   */
  signal?: AbortSignal;

  // ---- Python-parity options (see SIGNATURE_PARITY.md). Each is either
  // wired to an existing TypeScript module or accepted with a parity notice
  // (never silently dropped). ----

  /**
   * Bill a subscription instead of an API key: the name of a provider added with
   * `registerAuthProvider`, e.g. "claude-code". Default: use the API key.
   * @remarks Python parity: auth (Optional[str]).
   */
  auth?: string;
  /**
   * Named groups of built-in tools to add, e.g. `['web']`. An unknown name throws. Default:
   * none.
   * @remarks Python parity: toolsets (Optional[List[str]]).
   */
  toolsets?: string[];
  /**
   * Agents (or Handoff objects) this agent may transfer the conversation to.
   * Each becomes a `transfer_to_<name>` tool and the system prompt lists them.
   * Python parity: handoffs (Optional[List[Union['Agent', 'Handoff']]]).
   */
  handoffs?: (Agent | Handoff)[];
  /**
   * Conversation memory: `true` for an in-memory store, a JSONL file path, a
   * backend (`'sqlite'`, `'sqlite:./memory.db'`, `'mongodb://...'`, `'chroma'`, `'redis'`, `'postgres'`),
   * `'learn'` (a file, and `learn: true`),
   * a config such as `{ backend: 'sqlite', userId: 'ana', autoMemory: true }`,
   * or any store with `search()`/`add()` (Memory, FileMemory, ChromaMemory).
   * Relevant memories are injected into the system prompt on every turn.
   * Python parity: memory (Optional[Union[bool, str, 'MemoryConfig', Any]]).
   */
  memory?: boolean | string | AgentMemoryConfig | AgentMemoryStore | MemoryProtocol;
  /**
   * Retrieval knowledge: a Knowledge or KnowledgeBase (or any object with
   * `search(query)`), `true`, a KnowledgeBaseConfig, or files, folders,
   * web addresses and texts that are loaded on first use. Matching documents are injected into the
   * system prompt. The agent searches everything in the store; to limit it to
   * one user, pass `{ search: (q) => kb.search(q, { userId }) }`.
   * Python parity: knowledge (Optional[Union[bool, str, List[str], 'KnowledgeConfig', 'Knowledge']]).
   */
  knowledge?: AgentKnowledgeInput;
  /**
   * Plan-then-execute. `start()` drafts a plan, runs each step (at most
   * `maxSteps`, 10) and writes one answer from the results; `chat()` and
   * `stream()` answer once, with the plan in the prompt. A string selects the
   * planner model.
   * Python parity: planning (Optional[Union[bool, str, 'PlanningConfig']]).
   */
  planning?: boolean | string | PlanningAgentConfig;
  /**
   * Let the model critique and improve its answer before returning it: `true`, "minimal",
   * "standard", "thorough" or `{ minIterations, maxIterations, llm, prompt }`. Default: off.
   * @remarks Python parity: reflection (Optional[Union[bool, str, 'ReflectionConfig']]).
   */
  reflection?: boolean | string | Record<string, unknown>;
  /**
   * On Node, the instruction files of the project (`AGENTS.md`, `CLAUDE.md`,
   * `.praisonai/rules/*.md`, ...) are put in the system prompt when there are any.
   * `false`, `{ instructionFiles: false }` or the environment variable
   * `PRAISONAI_INSTRUCTION_FILES=false` leaves them out;
   * `{ files, charBudget, workspacePath }` says which files, and how much of them.
   * Output rules are set here too: `true` enables the built-in safety rules, or
   * pass Rule[], a RulesManagerConfig or a RulesManager. Blocking rules throw.
   * Python parity: rules (Optional[Union[bool, 'RulesConfig']]).
   */
  rules?: boolean | Rule[] | (RulesManagerConfig & ProjectInstructionsConfig) | RulesManager;
  /**
   * Output guardrails: a check function, a Guardrail, a GuardrailConfig, a
   * criteria string (validated by an LLM guardrail), Python's config object
   * (`{ validator | llmValidator, maxRetries, onFail }`), or a list of those.
   * Python parity: guardrails (Optional[Union[bool, str, Callable, 'GuardrailConfig']]).
   */
  guardrails?: AgentGuardrailInput;
  /**
   * How many times a rejected answer may be sent back to the model with the
   * guardrail's reason appended, within the same run. Python parity:
   * `GuardrailConfig(max_retries=...)` / `max_guardrail_retries`.
   *
   * Defaults to 3 with `guardrails`, as in Python, and to 0 without. When all
   * are used up the run throws; 0 throws on the first rejection.
   */
  maxGuardrailRetries?: number;
  /**
   * Web search tool: `true` (Tavily when TAVILY_API_KEY is set, otherwise what
   * needs no key), a provider name (tavily, exa, perplexity, parallel, brave,
   * duckduckgo, searxng, auto) or `{ provider, ...providerConfig }`.
   * Python parity: web (Optional[Union[bool, str, 'WebConfig']]).
   */
  web?: boolean | string | AgentWebConfig;
  /**
   * Bounds how much of a long conversation is sent: `true` (the context window
   * of the model), a ContextManagerConfig, a ContextManager, or "sliding_window"
   * / "truncate". At 80% of the limit the oldest turns are left out of the
   * request, down to 60%; getHistory() and the saved chat keep everything.
   * "summarize", or `{ strategy: 'summarize', maxTokens }`, sends a summary in
   * their place. The model of the agent writes it, in one more call each time
   * that turns are left out.
   * Every turn is also recorded; read it back via getContextManager().
   * Python parity: context (Optional[Union[bool, str, Dict[str, Any], 'ContextConfig', 'ContextManager']]).
   */
  context?: boolean | string | ContextManagerConfig | ContextManager;
  /**
   * Which tool calls need approval: "suggest" asks for every call, "auto_edit" lets reads and
   * file edits through, "full_auto" never asks. `true` means "suggest". Default: off.
   * With "full_auto", or `mode: 'iterative'`, `start()` works over several turns until the task
   * is done, like {@link Agent.runAutonomous}; `chat()` and `stream()` stay one turn.
   * @remarks Python parity: autonomy (Optional[Union[bool, str, Dict[str, Any], 'AutonomyConfig']]).
   */
  autonomy?: boolean | string | Record<string, unknown>;
  /**
   * Prompt templates: `{ system, prompt, response, useSystemPrompt }`. Default: none.
   * @remarks Python parity: templates (Optional[Union[Dict[str, Any], 'TemplateConfig']]).
   */
  templates?: Record<string, unknown>;
  /**
   * Lifecycle hooks: a HooksManager, `{ event: handler }` or a list of
   * `{ event, handler }`. When each event fires, and what a handler may change,
   * is described on {@link HookEvent}. A `pre_` handler returning null blocks. One
   * that throws is skipped with a warning, unless it was given with
   * `blockOnFailure: true`: `[{ event: 'pre_tool_call', handler, blockOnFailure: true }]`.
   * Python parity: hooks (Optional[Union[List[Any], Dict[str, Any], 'HooksConfig']]).
   */
  hooks?: AgentHooksInput;
  /**
   * Skills (SKILL.md): skill names, skill directories, loaded skills, discovery
   * options or a SkillManager. The system prompt lists their names and
   * descriptions; the model reads one with the read_skill_file tool when it needs it.
   * Python parity: skills (Optional[Union[List[str], str, Dict[str, Any], 'SkillsConfig']]).
   */
  skills?: SkillsInput;
  /**
   * Review each finished run for a reusable skill: `true` or "inline" before returning,
   * "background" without waiting, or your own policy object. Default: off.
   * @remarks Python parity: self_improve (Optional[Union[bool, str, 'SkillReviewProtocol']]).
   */
  selfImprove?: boolean | string | Record<string, unknown>;
  /**
   * How each tool call runs: `{ timeout, retryPolicy, outputLimit, allowGlobalTools, ... }`,
   * times in seconds. Default: no timeout and no retry.
   * @remarks Python parity: tool_config (Optional[Union[bool, 'ToolConfig']]).
   */
  toolConfig?: boolean | Record<string, unknown>;
  /**
   * Learn from conversations: `true` or "agentic" stores what was learned, "propose" queues it
   * for your review; or a settings object, which needs a `mode`. It is kept under the name of the agent. Default: off.
   * @remarks Python parity: learn (Optional[Union[bool, str, Dict[str, Any], 'LearnConfig']]).
   */
  learn?: boolean | string | Record<string, unknown>;
  /**
   * A managed backend that runs the whole agent, model calls and tools included. Default: run
   * here.
   * @remarks Python parity: backend (Optional[Any]).
   */
  backend?: unknown;
  /**
   * Name of a registered managed runtime that runs the whole agent. Default: run here.
   * @remarks Python parity: run_on (Optional[Union['ManagedRuntime', str]]).
   */
  runOn?: string | ManagedBackendLike | Record<string, unknown>;
  /**
   * Where only the tools run: the name of a registered place. Default: in this process.
   * @remarks Python parity: tools_run_on (Optional[Union['ToolPlace', str, Any]]).
   */
  toolsRunOn?: string | ToolPlaceLike | Record<string, unknown>;
  /**
   * A runtime that runs each turn: `true`, the id of a registered one, a runtime object, or
   * `{ runtime, requiredCapabilities, configOverrides }`. Not together with `backend` or `runOn`. Default:
   * the built-in loop.
   * @remarks Python parity: runtime (Optional[Union[bool, str, Dict[str, Any], 'AgentRuntimeConfig', 'RuntimeConfig']]).
   */
  runtime?: boolean | string | Record<string, unknown> | AgentRuntimeProtocol | RuntimeConfig;
  /**
   * For large tool lists: send the model a search tool instead of every definition. `true`,
   * "auto" or a settings object. Default: off.
   * @remarks Python parity: tool_search (Optional[Union[bool, str, Dict[str, Any], 'ToolSearchConfig']]).
   */
  toolSearch?: boolean | string | Record<string, unknown>;
  /**
   * Allow messages queued from outside to guide the agent: `true` or your own queue object.
   * Default: off.
   * @remarks Python parity: message_steering (Optional[Union[bool, 'MessageSteeringProtocol']]).
   */
  messageSteering?: boolean | Record<string, unknown>;
  /**
   * Where `executeCode()` runs code: `true` for a separate process, `'docker'`, `'e2b'`,
   * `'daytona'` or `'modal'`, or `{ sandboxType, timeout, ... }`. Default: none, and
   * `executeCode()` refuses.
   * @remarks Python parity: sandbox (Optional[Union[bool, 'SandboxConfig']]).
   */
  sandbox?: boolean | string | Record<string, unknown>;
  /**
   * Retry transient provider failures (429, 5xx, lost connections) with jittered
   * exponential backoff, `maxRetries` times in all. `true` uses the Python
   * defaults. Default: the model client itself tries three times, quickly.
   * Python parity: retry (Optional[Union[bool, Dict[str, Any], 'RetryBackoffConfig']]).
   */
  retry?: boolean | AgentRetryConfig;
  /**
   * How much the model thinks before it answers: off | minimal | low | medium |
   * high | xhigh | max. Each model gets it in its own terms; `off` means as
   * little as the model allows. A model that cannot reason ignores it.
   * Python parity: reasoning_effort (Optional[str]).
   */
  reasoningEffort?: 'off' | 'minimal' | 'low' | 'medium' | 'high' | string;

  // Advanced mode (role/goal/backstory) - for compatibility
  /** Agent role (advanced mode) */
  role?: string;
  /** Agent goal (advanced mode) */
  goal?: string;
  /** Agent backstory (advanced mode) */
  backstory?: string;
}

/**
 * A store usable for {@link SimpleAgentConfig.memory}. Both `Memory` and
 * `FileMemory` from src/memory satisfy it.
 */
export interface AgentMemoryStore extends MemoryStoreLike {}

/**
 * A guardrail check as accepted by {@link SimpleAgentConfig.guardrails}. Besides
 * a full GuardrailResult it may return a boolean or Python's `(ok, value)`
 * tuple, where `value` is the replacement content on success or the reason on
 * failure.
 */
export type AgentGuardrailFunction = (
  content: string,
  context?: GuardrailContext
) => GuardrailResult | boolean | [boolean, unknown] | Promise<GuardrailResult | boolean | [boolean, unknown]>;

export type AgentGuardrailEntry = string | AgentGuardrailFunction | Guardrail | GuardrailConfig | GuardrailSettings<AgentGuardrailFunction>;
export type AgentGuardrailInput = boolean | AgentGuardrailEntry | AgentGuardrailEntry[];

/** Hooks as accepted by {@link SimpleAgentConfig.hooks}. */
export type AgentHooksInput =
  | HooksManager
  | Array<{ event: HookEvent | PythonHookEvent; handler: HookHandler } & HookOptions>
  | Partial<Record<HookEvent | PythonHookEvent, HookHandler | HookHandler[]>>
  | HooksConfig;

/** Web search configuration: `provider` plus that provider's own options. */
export interface AgentWebConfig {
  provider?: 'tavily' | 'exa' | 'perplexity' | 'parallel' | 'brave' | 'duckduckgo' | 'searxng' | 'auto' | string;
  /** Same as `provider`: the name in Python's WebConfig. */
  searchProvider?: string;
  /** `false` leaves the search tool out. */
  search?: boolean;
  [option: string]: unknown;
}

/**
 * Retry with jittered exponential backoff. Delays are in seconds and default
 * to Python's RetryBackoffConfig (baseDelay 5, maxDelay 120, jitterRatio 0.5,
 * maxRetries 3).
 */
export interface AgentRetryConfig {
  maxRetries?: number;
  baseDelay?: number;
  maxDelay?: number;
  jitterRatio?: number;
  /** Override the retryable-error test (default: 408, 409, 429, 5xx and lost connections, unless the account is out of credit). */
  shouldRetry?: (error: unknown) => boolean;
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
 * Per-call options for {@link Agent.chat} (and {@link Agent.stream}), mirroring
 * the keyword arguments of Python's `Agent.chat`.
 */
export interface AgentChatOptions {
  /** Python parity: temperature (Optional[float]). Sampling temperature for this call. */
  temperature?: number;
  /** Python parity: tools (Optional[List[Any]]). Tools for this call only (replaces the agent's). */
  tools?: AgentTools;
  /** Python parity: output_json (Optional[Any]). JSON Schema for structured output on this call. */
  outputJson?: Record<string, any>;
  /**
   * Python parity: output_pydantic (Optional[Any]). A JSON Schema, an object
   * with `toJSONSchema()`, or a zod schema (converted via zod-to-json-schema).
   */
  outputPydantic?: Record<string, any>;
  /** Python parity: reasoning_steps (bool). */
  reasoningSteps?: boolean;
  /** Python parity: output (`start(output=...)`). What this call prints: a preset name or a file name, as the agent's `output`. */
  output?: boolean | string;
  /** Python parity: stream (Optional[bool]). Overrides the agent's `stream` for this call. */
  stream?: boolean;
  /** Python parity: task_name (Optional[str]). */
  taskName?: string;
  /** Python parity: task_description (Optional[str]). */
  taskDescription?: string;
  /** Python parity: task_id (Optional[str]). */
  taskId?: string;
  /** Python parity: config (Optional[Dict[str, Any]]). */
  config?: Record<string, unknown>;
  /** Python parity: force_retrieval (bool). Knowledge/memory retrieval already runs whenever a source is configured. */
  forceRetrieval?: boolean;
  /** Python parity: skip_retrieval (bool). Skip knowledge/memory retrieval for this call. */
  skipRetrieval?: boolean;
  /** Python parity: attachments (Optional[List[str]]). */
  attachments?: string[];
  /** Python parity: tool_choice (Optional[str]). "auto" | "none" | "required" | a tool name. */
  toolChoice?: 'auto' | 'none' | 'required' | string;
  /** Python parity: seed (Optional[int]). Forwarded on OpenAI-compatible requests. */
  seed?: number;
}

/**
 * Per-call options for {@link Agent.chat} only.
 *
 * `errorsAsNull` lives here rather than on {@link AgentChatOptions} on purpose:
 * `start()` and `stream()` accept AgentChatOptions and do NOT honour it, and an
 * option that is accepted and ignored is the defect this package keeps a ledger
 * for (see `utils/parity-notice.ts`).
 */
export interface AgentChatCallOptions extends AgentChatOptions {
  /**
   * Opt in to Python's error contract: resolve with `null` instead of
   * rejecting when the turn fails.
   *
   * Python's `Agent.chat` catches `Exception` around the LLM call, reports it
   * through `display_error`, and returns `None`
   * (praisonaiagents/agent/chat_mixin.py, the two
   * `except Exception ... return None` arms at the end of `_chat_impl`), so
   * Python code is written as `result = agent.chat(...)` followed by
   * `if result is None:`. TypeScript rejects instead, which is the better
   * default -- a failure that is ignored is a failure that ships -- so this is
   * opt-in and per call, and the default is unchanged.
   *
   * What is NOT swallowed, matching Python's own re-raises: cancellation
   * (an aborted signal, or an `AbortError`/`InterruptedError`),
   * `ToolExecutionError`, and `BudgetExceededError`. The swallowed error is
   * still reported through {@link Logger}, mirroring Python's `display_error`,
   * so a failed turn is never silent.
   */
  errorsAsNull?: boolean;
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
  | { type: 'finish'; text: string }
  | { type: 'error'; error: Error };

/**
 * Options for {@link Agent.stream} / {@link Agent.streamEvents}. Accepts every
 * {@link AgentChatOptions} member as well (`stream: false` makes the run
 * non-streaming, so only a terminal `finish` event carries the text).
 */
export interface AgentStreamOptions extends AgentChatOptions {
  /** Previous result to substitute for the `{{previous}}` placeholder. */
  previousResult?: string;
  /**
   * Turn-scoped abort signal. Aborting it stops the underlying provider
   * request so no further tokens are generated or billed. Independent of the
   * agent-level `SimpleAgentConfig.signal`: cancel one turn while keeping the
   * agent. Breaking out of the `for await` loop also aborts automatically —
   * the iterator's `return()` is the language's own cancellation signal.
   */
  signal?: AbortSignal;
}

/** Options resolved for one turn (agent defaults merged with per-call options). */
/** What a tool call needs to know of its turn. A turn that a `runtime` runs has no more than this. */
type ToolTurn = Pick<PreparedTurn, 'functions'> & Partial<PreparedTurn>;

interface PreparedTurn {
  /** The prompt actually sent (after {{previous}}, hooks and planning). */
  prompt: string;
  /** The caller's prompt, as recorded in memory/context/hooks. */
  userPrompt: string;
  extraSystem: string[];
  temperature: number | undefined;
  tools?: any[];
  /** What runs each tool: the agent's own, and in front of them those given for this call. */
  functions: Record<string, Function>;
  streaming: boolean;
  outputSchema?: Record<string, any>;
  /** What the answer is checked against. */
  answerSchema?: Record<string, any>;
  /** The provider has checked the answer already. */
  answerFits?: boolean;
  /** The provider has read the answer as JSON and found a string. */
  answerDecoded?: boolean;
  toolChoice?: 'auto' | 'none' | 'required' | { type: 'function'; function: { name: string } };
  seed?: number;
  /**
   * The user message actually sent. A plain string normally; an OpenAI
   * multimodal `content` array when the call carried `attachments`
   * (Python `_build_multimodal_prompt`). `prompt` stays the text, because
   * that -- and only that -- is what goes into history.
   */
  promptContent: string | PromptPart[];
  /** Python `task_name`/`task_description`/`task_id` for this turn. */
  task?: TaskContext;
  /**
   * The tool-search decision for this turn: which tools were sent, and which
   * were held back behind the bridge. `undefined` when `toolSearch` is off.
   */
  toolSearch?: ToolSearchAssembly;
  /** The turn's messages, kept across retries so that no tool runs twice. */
  transcript: TurnTranscript;
  /** The caller's scope, when the run is not part of the agent's own conversation. */
  scope?: RunScope;
  /** The prompt of the current attempt: `prompt`, plus any guardrail feedback. */
  sentPrompt: string;
  /** Tool names used in this run (the skill review's input). */
  toolsUsed: string[];
  /** Notices when the model repeats one call without getting further. */
  repeats: RepeatGuard;
  /** The same for `autonomy`, which notices it sooner. */
  doomLoop?: DoomLoopTracker;
  /** The agent whose turn it is, also while a stand-in asks a fallback model. */
  owner: object;
  /** How this run ended; published as `lastStopReason`. */
  stopReason: StopReason | null;
}

/** The options (and connection names) that an Agent does not keep under their own name. */
const KEPT_ELSEWHERE = /^(?:output|model|fetch|stream|approval|maxBudget|onBudgetExceeded|db|telemetry|knowledge|rules|web|context|skills|retry|api_?[kK]ey|base_?(?:URL|Url|url)|api_?[bB]ase)$/;

/** The Handoff behind each transfer tool, so the call can be given its run. The function belongs to one agent. */
const handoffTools = new WeakMap<Function, Handoff>();
/** The tool object behind each registered `execute`, which also takes a call context. */
const toolObjects = new WeakMap<Function, { parallel?: boolean; needsApproval?: unknown }>();

// Loaded with the first turn that needs them, and kept: `import()` of a loaded module still costs a few microseconds.
let recall: typeof import('./features/recall') | undefined;
let answerCheck: typeof import('../schema/check-answer') | undefined;
let instructionFiles: typeof import('./project-instructions') | undefined;
/** That what a nameless agent learns is not found again. */
let saidNameless = false;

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

function normaliseToolChoice(
  choice: string | undefined
): PreparedTurn['toolChoice'] {
  if (choice === undefined) return undefined;
  if (choice === 'auto' || choice === 'none' || choice === 'required') return choice;
  return { type: 'function', function: { name: choice } };
}

/**
 * Turn an `outputPydantic` value into a JSON Schema: JSON Schema passes through,
 * an object exposing `toJSONSchema()` is asked, and a zod schema is converted
 * with zod-to-json-schema (or zod v4's own `toJSONSchema`). Anything else is
 * reported as not honoured and ignored.
 */
function toJsonSchema(schema: any): Record<string, any> | undefined {
  if (isSchemaObject(schema) || looksLikeJsonSchema(schema)) return jsonSchemaOf(schema);
  notYetHonoured('Agent.chat', 'outputPydantic', 'Pass a JSON Schema, an object with toJSONSchema(), or a zod schema.');
  return undefined;
}

/**
 * An AI agent: give it instructions, optionally tools, and ask it something.
 * `chat()` returns the answer, `stream()` yields it as it is written.
 *
 * @example Simple usage (3 lines)
 * ```typescript
 * import { Agent } from 'praisonai';
 * const agent = new Agent({ instructions: "You are helpful" });
 * await agent.chat("Hello!");
 * ```
 *
 * @example With tools (5 lines)
 * ```typescript
 * const getWeather = (city: string) => `Weather in ${city}: 20°C`;
 * const agent = new Agent({
 *   instructions: "You provide weather info",
 *   tools: [getWeather]
 * });
 * await agent.chat("Weather in Paris?");
 * ```
 *
 * @example With persistence (4 lines)
 * ```typescript
 * import { Agent, db } from 'praisonai';
 * const agent = new Agent({
 *   instructions: "You are helpful",
 *   db: db("sqlite:./data.db"),
 *   sessionId: "my-session"
 * });
 * await agent.chat("Hello!");
 * ```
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
  private toolFunctions: Record<string, Function> = {};
  private approvalManager?: ApprovalManager;
  private maxIterations: number;
  private maxExecutionTime?: number;
  private maxToolCallsPerTurn: number;
  /** Counts every model call's usage; capped by `maxBudget`/`onBudgetExceeded`. */
  private _budget!: AgentBudget;
  /**
   * Terminal reason for the most recent run (mirrors Python's
   * `Agent.last_stop_reason`). `null` until the agent has run at least once.
   */
  public lastStopReason: StopReason | null = null;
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
  private responseCache: Map<string, { response: string; timestamp: number }> = new Map();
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
  /** The `temperature` of the user; undefined next to a `topP`, or for a model object with its own. */
  private _temperature: { own?: number } | undefined;
  private defaultMaxTokens?: number;
  /** Python `task_name`/`task_description`/`task_id` of the most recent turn. */
  private _taskContext?: TaskContext;
  /** Resolved from `backend`/`runOn`: the managed runtime the whole agent runs on. */
  private _managedBackend?: ManagedBackendLike;
  /** Resolved from `toolsRunOn`: where this agent's tool calls execute. */
  private _toolPlace?: ToolPlaceLike;
  /** Resolved from `reflection`: the self-critique loop's settings. */
  private _reflectionConfig?: ReflectionConfig;
  /** Resolved from `templates`: system/prompt/response wrappers. */
  private _templates?: TemplateConfig;
  /** Resolved from `toolSearch`: progressive tool disclosure settings. */
  private _toolSearchConfig?: ToolSearchConfig;
  /** Tool names the configured `toolsets` resolved to (validated in the constructor). */
  private _toolsetToolNames: string[] = [];
  private _toolsetsAttached = false;
  /** Resolved from `learn`: continuous-learning settings, or `undefined` when off. */
  private _learnConfig?: LearnConfig;
  private _learnManager?: LearnManager;
  /** Turns since the last learning nudge (Python `_turns_since_nudge`). */
  private _turnsSinceNudge = 0;
  /** Tool calls executed in the most recent turn (Python `_recent_tool_calls_count`). */
  private _recentToolCalls = 0;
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
  /** Guards against a review turn triggering another review. */
  private _inSkillReview = false;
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
  private memory?: AgentMemoryStore;
  /** A file, database or server that is opened on the first turn. */
  private _memorySource?: MemorySource;
  private _memoryUserId?: string;
  private _autoMemory = false;
  private _memoryProblem?: string;
  private knowledge?: AgentKnowledgeStore;
  private _rag?: Promise<RAG>;
  private _knowledgeInput?: ResolvedKnowledge;
  private _knowledgeLoad?: Promise<void>;
  private _knowledgeRetry?: { at: number; wait: number };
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
  private _webInput?: SimpleAgentConfig['web'];
  private _webAttached = false;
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

  constructor(config: SimpleAgentConfig) {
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
    if (this._modelObject) setHidden(this, { _modelInput: fromModel.name ? config.model : config.llm });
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
    // Nor is the default sent beside a `topP`: Claude refuses the two together.
    if (llmConfig?.temperature !== undefined || llmConfig?.topP !== undefined || (fromModel.name ? fromModel : fromLlm).ownTemperature) {
      this._temperature = { own: llmConfig?.temperature };
    }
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
    setHidden(this, { _apiKey: apiKey });
    if (this._apiKey === undefined) this._apiKey = llmConfig?.apiKey;
    this._baseURL = baseURL;
    if (this._baseURL === undefined) this._baseURL = llmConfig?.baseURL;
    this._plainFetch = this._ownFetch = config.fetch;
    this.wrapFetch();
    this.retryConfig = resolveRetryConfig(config.retry);
    this.configureModel(this.llm);

    // Configure logging
    Logger.setVerbose(this.verbose);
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
        this.registerToolFunction(name, func);

        // Auto-generate tool definition if not already provided
        if (!this.hasToolDefinition(name)) {
          (this.tools ??= []).push(functionTool(name, func).definition);
        }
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

  /** 0.7 when nobody chose one; nothing for a model that ignores it. */
  private get defaultTemperature(): number | undefined {
    if (this._temperature) return this._temperature.own;
    return ignoresTemperature(this.llm) ? undefined : 0.7;
  }

  /** Run `run` with this agent, or with one of its `fallbackModels` when its model is unavailable. */
  private async withFallback<T>(run: (agent: this) => Promise<T>, mayRepeat: () => boolean): Promise<T> {
    const models = this._llmConfig?.fallbackModels;
    if (!models?.length) return run(this);
    return runWithFallback(this, models, run, mayRepeat);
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

  /** An OpenAIService on this agent's credentials (or on `apiKey`), counted and capped by the budget. */
  private openAIService(modelId: string, { apiKey }: { apiKey?: string } = { apiKey: this._apiKey }): OpenAIService {
    const budget = this._budget;
    const service = new OpenAIService(modelId, {
      apiKey,
      baseURL: this._baseURL,
      api: this._llmConfig?.api,
      fetch: this._fetch,
      ...(this.retryConfig ? { maxRetries: 0 } : {}),
      // Each turn reads the finish reason of its own calls (`lastStopReason`).
      onFinish: () => {},
      onUsage: (usage) => budget.add(modelId, usage),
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
    const metered = this._budget.meter(provider, parseModelString(model).modelId);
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

  private initialiseParityOptions(config: SimpleAgentConfig): void {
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
    this._reflectionConfig = resolveReflection(config.reflection);
    this._templates = resolveTemplates(config.templates);
    this._toolSearchConfig = resolveToolSearch(config.toolSearch);
    // Resolved (and validated) here rather than on first use: an unknown
    // toolset name is a typo, and it must not survive until the first turn.
    this._toolsetToolNames = resolveToolsetToolNames(config.toolsets ?? [], this.llm);
    // Autonomy decides which tool calls need a human, so it shapes the
    // approval gate (Python bridges `full_auto` to an auto-approve backend).
    this._autonomyConfig = resolveAutonomy(config.autonomy);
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
    this._learnConfig = resolveLearnConfig(config.learn, (message) => { void Logger.warn(`Agent ${this.name}: ${message}`); });
    if (this._learnConfig) {
      // `scope: 'global'` is accepted by the resolver (Python's enum has it)
      // but LearnManagerConfig types only private/shared; the manager reads
      // the value as a string, so the cast loses nothing.
      // Constructed on first use; see ensureLearnManager().
    }

    this.attachHandoffs(config.handoffs);
    this.attachMemory(config.memory);
    this.attachKnowledge(config.knowledge);
    this.attachGuardrails(config.guardrails);
    this.maxGuardrailRetries = Math.max(0, config.maxGuardrailRetries ?? this.maxGuardrailRetries);
    this.attachRules(config.rules);
    this.hooks = resolveAgentHooks(config.hooks, this.name);
    this.attachContext(config.context);
    this._webInput = config.web;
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
      const h = entry instanceof Handoff
        ? entry
        : new Handoff({ agent: entry as any });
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
      lastMessage: turn?.sentPrompt ?? String(args.reason ?? ''),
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

  private attachMemory(memory: SimpleAgentConfig['memory']): void {
    const { store, source, userId, autoMemory, learn, unused } = resolveMemory(memory);
    this.memory = store;
    this._memorySource = source;
    this._memoryUserId = userId;
    this._autoMemory = Boolean(autoMemory);
    if (learn && this.learn === undefined) this._learnConfig = resolveLearnConfig(true);
    if (unused?.length) notYetHonoured('Agent', 'memory', `Not used here: ${unused.join(', ')}. See the Agent options \`learn\`, \`db\` and \`sessionId\`.`);
  }

  private hasMemory(): boolean {
    return Boolean(this.memory || this._memorySource);
  }

  /** The store, opened if need be. One that cannot be opened is reported once, and the turn goes on without it. */
  private async ensureMemory(): Promise<AgentMemoryStore | undefined> {
    if (this.memory || !this._memorySource) return this.memory;
    try {
      this.memory = await this._memorySource.open();
      this._memoryProblem = undefined;
    } catch (error) {
      const problem = (error as Error)?.message ?? String(error);
      if (problem !== this._memoryProblem) await Logger.warnAlways(`Agent ${this.name} works without its memory: ${problem}`);
      this._memoryProblem = problem;
    }
    return this.memory;
  }

  private async recallMemory(prompt: string): Promise<string> {
    const store = await this.ensureMemory();
    if (!store) return '';
    const user = this._memoryUserId;
    try {
      recall ??= await import('./features/recall');
      return await recall.recallFor(store, prompt, undefined, undefined, user === undefined ? undefined : ({ metadata }) => metadata?.user_id === user);
    } catch (error) {
      await Logger.warn('Memory recall failed:', error);
      return '';
    }
  }

  private async rememberTurn(prompt: string, response: string): Promise<void> {
    const store = await this.ensureMemory();
    if (!store) return;
    const about = { agent: this.name, sessionId: this.sessionId, ...(this._memoryUserId !== undefined && { user_id: this._memoryUserId }) };
    try {
      await store.add(prompt, 'user', about);
      await store.add(response, 'assistant', about);
      if (this._autoMemory) await (await import('../memory/facts')).rememberFacts(store, prompt, about);
    } catch (error) {
      await Logger.warn('Memory write failed:', error);
    }
  }

  private attachKnowledge(knowledge: SimpleAgentConfig['knowledge']): void {
    // The texts go to the server this agent talks to, not to another one that the environment has a key for.
    const resolved = resolveKnowledgeInput(knowledge, {
      embeddings: (own) => this.embeddingSettings(own),
      ask: async (prompt, model) => {
        await this.ensureAuthCredentials();
        return this.completeOnce([{ role: 'user', content: prompt }], { model });
      },
    });
    if (!resolved) return;
    this.knowledge = resolved.store;
    this._knowledgeInput = resolved;
  }

  /** Load the knowledge sources on first use (needs fs, so it is deferred). Turns that run at once wait for the same load. */
  private ensureKnowledgeLoaded(): Promise<void> | undefined {
    if (!this._knowledgeInput?.sources.length) return undefined;
    if (this._knowledgeRetry && Date.now() >= this._knowledgeRetry.at) {
      this._knowledgeRetry.at = Infinity; // one try at a time
      this._knowledgeLoad = undefined;
    }
    return this._knowledgeLoad ??= import('./features/knowledge-files').then(async (m) => {
      const stored = await m.loadKnowledgeSources(this._knowledgeInput!);
      const wait = (this._knowledgeRetry?.wait ?? 15_000) * 2;
      this._knowledgeRetry = stored ? undefined : { at: Date.now() + wait, wait };
    });
  }

  private async retrieveKnowledge(prompt: string): Promise<string> {
    if (!this.knowledge) return '';
    await this.ensureKnowledgeLoaded();
    try {
      const found = await searchKnowledge(this.knowledge, prompt);
      if (!this._knowledgeRetry) this._knowledgeInput!.failure = undefined;
      return found;
    } catch (error) {
      await warnOfStore(this._knowledgeInput!, 'Knowledge retrieval failed, so replies are given without it', error);
      return '';
    }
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
        const llmGuard = new LLMGuardrail({ name: `llm_guardrail_${i + 1}`, criteria: entry, llm: this._modelObject ?? this.llm, complete: (prompt) => this.completeOnce([{ role: 'user', content: prompt }]) });
        this.guardrails.push(new Guardrail({ name: llmGuard.name, onFail, check: (content) => llmGuard.run(content) }));
      } else if (entry instanceof Guardrail) {
        this.guardrails.push(entry);
      } else if (typeof entry === 'function') {
        this.guardrails.push(new Guardrail({ name: entry.name || `guardrail_${i + 1}`, onFail, check: entry as GuardrailConfig['check'] }));
      } else {
        this.guardrails.push(new Guardrail(entry as GuardrailConfig));
      }
    });
  }

  private async applyOutputGuardrails(response: string): Promise<string> {
    let current = response;
    for (const g of this.guardrails) {
      let result;
      try {
        result = await g.run(current, { role: 'output', agentName: this.name, sessionId: this.sessionId });
      } catch (e) {
        // A guardrail whose check raises GuardrailRetry is asking for another
        // attempt with a reason, not reporting an error. Let it through so the
        // turn loop can feed the reason back to the model; every other
        // exception is still a genuine guardrail failure.
        if (e instanceof GuardrailRetry) throw e;
        throw e;
      }
      if (result.status === 'failed') {
        if (g.onFail === 'block') {
          // Blocking with a message is the same signal as GuardrailRetry: the
          // output is not acceptable and here is why. Raise it as a retry so
          // the model can patch its answer, and let the turn loop convert it
          // to a hard error once the retry budget is spent.
          throw new GuardrailRetry(result.message ?? '', g.name);
        }
        if (g.onFail === 'modify' && typeof result.modifiedContent === 'string') {
          current = result.modifiedContent;
          continue;
        }
        await Logger.warn(`Guardrail "${g.name}" flagged the response`, result.message);
      } else if (typeof result.modifiedContent === 'string') {
        current = result.modifiedContent;
      }
    }
    return current;
  }

  private attachRules(rules: SimpleAgentConfig['rules']): void {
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

  private applyRules(response: string): string {
    if (!this.rules) return response;
    const evaluation = this.rules.evaluate(response, { source: 'agent', agentId: this.name, sessionId: this.sessionId });
    if (!evaluation.passed) {
      const reason = evaluation.blocked[0]?.message ?? evaluation.blocked[0]?.ruleId;
      throw new Error(`Agent ${this.name}: response blocked by rules${reason ? `: ${reason}` : ''}`);
    }
    return evaluation.content;
  }

  private attachContext(context: SimpleAgentConfig['context']): void {
    if (context === undefined || context === false) return;
    this._window = new ConversationWindow();
    if (context instanceof ContextManager) { this.contextManager = context; return; }
    // Python CONTEXT_PRESETS.
    if (context === 'summarize') context = { strategy: context };
    if (context === 'sliding_window' || context === 'truncate') context = true;
    if (typeof context === 'string') {
      notYetHonoured('Agent', 'context', `Preset "${context}" is not available; pass true, a ContextManagerConfig or a ContextManager.`);
      return;
    }
    this.contextManager = new ContextManager(context === true ? {} : context);
    this.contextManager.followsModel = context === true || context.maxTokens === undefined;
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

  /** Attach the `web` and `toolsets` tools once. A turn that starts meanwhile waits for them. */
  private loadConfiguredTools(): Promise<void> {
    return (this._toolsLoading ??= (async () => {
      try {
        await this.ensureWebTool();
        await this.ensureToolsetTools();
      } catch (error) {
        this._toolsLoading = undefined;
        throw error;
      }
    })());
  }

  /**
   * Attach the tools behind `toolsets` (Python `agent.py` lines 2358-2392).
   * Idempotent, and lazy so the provider SDKs load only for an agent that
   * actually asked for them.
   */
  private async ensureToolsetTools(): Promise<void> {
    if (this._toolsetsAttached) return;
    this._toolsetsAttached = true;
    if (this._toolsetToolNames.length === 0) return;
    const existing = new Set(this.getFlatToolDefinitions().map((t) => t.name));
    const tools = await loadToolsetTools(this._toolsetToolNames, existing, (message) => {
      // Not through the Logger: an agent that lacks its tools must say so also with verbose: false.
      console.warn(`[praisonai] Agent ${this.name}: ${message}`);
    });
    if (tools.length === 0) return;
    this.tools = this.tools || [];
    this.processToolInputs(tools, this.tools);
  }

  /** Resolve `web` into a search tool once (loads a provider module, so it is deferred). */
  private async ensureWebTool(): Promise<void> {
    const web = this._webInput;
    if (this._webAttached) return;
    this._webAttached = true;
    if (web === undefined || web === false) return;
    if (typeof web === 'object' && web.fetch) notYetHonoured('Agent', 'web.fetch', "toolsets: ['scraping'] has tools that read pages.");
    if (typeof web === 'object' && web.search === false) return;
    const { loadWebSearchTool, WEB_SEARCH_PROVIDERS } = await import('./features/web-search');
    const tool = await loadWebSearchTool(web);
    if (!tool) {
      const provider = typeof web === 'object' ? web.provider ?? web.searchProvider : web;
      console.warn(`[praisonai] Agent ${this.name}: unknown web search provider "${provider}", so the agent has no search. Available: ${WEB_SEARCH_PROVIDERS.join(', ')}.`);
      return;
    }
    this.tools = this.tools || [];
    this.processToolInputs([tool], this.tools);
  }

  /** Turn `skills` into a list for the prompt and the tools to read them, once. A turn that starts meanwhile waits. */
  private ensureSkills(): Promise<void> | undefined {
    const input = this._skillsInput;
    if (input === undefined) return undefined;
    return (this._skillsLoading ??= (async () => {
      try {
        const { prompt, tools } = await loadSkills(input, (message) => console.warn(`[praisonai] Agent ${this.name}: ${message}`));
        const existing = new Set(this.getFlatToolDefinitions().map((t) => t.name));
        const added = tools.filter((tool) => !existing.has(tool.name));
        if (added.length > 0) this.processToolInputs(added, (this.tools ??= []));
        this._skillsPrompt = prompt;
      } catch (error) {
        this._skillsLoading = undefined;
        throw error;
      }
    })());
  }

  /** Draft the plan for `prompt` and keep it as `lastPlan`. */
  private async draftPlan(prompt: string, signal?: AbortSignal): Promise<Plan> {
    this._budget.ensureAvailable();
    const { PlanningAgent } = await import('../planning');
    const { planningSettings } = await import('./features/planner-credentials');
    const [cfg, model] = planningSettings(this.planning);
    const { plannerCredentials } = await import('./features/planner-credentials');
    const llm = model ?? cfg.llm ?? this._modelObject ?? this.llm;
    const planner = new PlanningAgent({
      ...plannerCredentials(this.llm, llm, { apiKey: this._apiKey, baseURL: this._baseURL, fetch: this._plainFetch }, cfg),
      ...cfg,
      llm,
      // The planner builds its own Agent, whose constructor sets the global
      // logger verbosity: keep it aligned with this agent.
      verbose: cfg.verbose ?? this._output.print,
    });
    return (this.lastPlan = await planner.createPlan(prompt, signal));
  }

  /** One turn that follows a plan. `start()` runs every step in a turn of its own instead. */
  private async applyPlanning(prompt: string, signal?: AbortSignal): Promise<string> {
    const plan = await this.draftPlan(prompt, signal);
    const steps = plan.steps.map((step, i) => `${i + 1}. ${step.description}`);
    if (steps.length === 0) return prompt;
    return `${prompt}\n\nFollow this plan:\n${steps.join('\n')}`;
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
    return this.memory;
  }

  /** The knowledge base attached via `knowledge`, if any. */
  getKnowledge(): KnowledgeBase | undefined;
  getKnowledge<T extends AgentKnowledgeStore>(): T | undefined;
  getKnowledge(): AgentKnowledgeStore | undefined {
    return this.knowledge;
  }

  /** The agent's knowledge as a `RAG`: search, answers with citations, streaming. */
  async rag(): Promise<RAG> {
    if (!this.knowledge) throw new Error('No knowledge configured. Add knowledge: [...] to the Agent.');
    await this.ensureKnowledgeLoaded();
    this._rag ??= import('./features/rag-answers').then((m) => m.agentRAG(this.knowledge!, (prompt, { systemPrompt, signal }) =>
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
    return citationsMode === 'append' ? withSources(answer, context) : answer;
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
    return this._learnManager;
  }

  /**
   * Build the learn manager on first use.
   *
   * The store imports fs/os/path at its top level, so importing it eagerly
   * would put Node builtins on the Agent's graph and fail the webview gate.
   * It loads only when an agent actually asked for `learn`.
   */
  private async ensureLearnManager(): Promise<void> {
    if (this._learnManager || !this._learnConfig) return;
    let mod: typeof import('../memory/learn');
    try {
      mod = await loadNodeOnly('memory/learn/index');
    } catch (error) {
      // An app bundled into one file does not contain the store. The answer matters more than the learning.
      this._learnConfig = undefined;
      await Logger.warn(`Agent ${this.name}: learn is off. ${(error as Error)?.message ?? error}`);
      return;
    }
    const { mode, backend, storePath } = this._learnConfig;
    const nameless = this.name === this._generatedName;
    if (nameless && this._memoryUserId === undefined && mode !== 'disabled' && backend === 'file' && !storePath) {
      if (!saidNameless) await Logger.warnAlways('An agent without a `name` learns under a random one, so a later agent does not find it again. Give the agent a name, or its memory a userId.');
      saidNameless = true;
    }
    this._learnManager = new mod.LearnManager(
      this._learnConfig as unknown as ConstructorParameters<typeof mod.LearnManager>[0],
      nameless ? this._memoryUserId ?? this.name : this.name,
      storePath ?? null,
    );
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

  /** Build the OpenAI response_format payload when outputSchema is set. */
  private getResponseFormat(schema: Record<string, any> | undefined):
    | { type: 'json_schema'; json_schema: { name: string; schema: Record<string, any>; strict?: boolean } }
    | undefined {
    if (!schema) return undefined;
    return {
      type: 'json_schema',
      json_schema: {
        name: this.outputSchemaName,
        schema: jsonSchemaOf(schema),
      },
    };
  }

  /**
   * Flatten OpenAI-shape tool definitions ({ type: 'function', function: {...} })
   * into the provider-agnostic ToolDefinition shape the AI SDK backend expects.
   * Tools already in the flat shape pass through unchanged. This mirrors what
   * litellm does for the Python SDK: format once, translate at the transport —
   * so tools are never dropped by provider.
   */
  private getFlatToolDefinitions(tools: any[] | undefined = this.tools): Array<{ name: string; description?: string; parameters?: Record<string, any> }> {
    if (!tools || tools.length === 0) return [];
    return tools.map((tool: any) => {
      if (tool && tool.type === 'function' && tool.function) {
        return {
          name: tool.function.name,
          description: tool.function.description,
          parameters: tool.function.parameters,
        };
      }
      return {
        name: tool.name,
        description: tool.description,
        parameters: tool.parameters,
      };
    });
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
   * Initialize DB session - restore history on first chat (lazy)
   */
  private initDbSession(): Promise<void> {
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
      const history = await this.dbAdapter.getMessages(this.sessionId, this.historyLimit);
      // dbInitialized: setHistory() was called while the rows were being read.
      if (history.length > 0 && !this.dbInitialized) {
        // Turns taken since a failed read are in memory, and may be saved as well.
        const first = saved ? history.findIndex(m => saved.has(m.id)) : -1;
        const split = first < 0 ? history.length : first;
        this.messages = [
          ...restoredMessages(history.slice(0, split), history.length >= this.historyLimit),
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
  private getCachedResponse(cacheKey: string): string | null {
    const cached = this.responseCache.get(cacheKey);
    
    if (cached) {
      const age = (Date.now() - cached.timestamp) / 1000;
      if (age < this.cacheTTL) {
        Logger.debug('Cache hit for prompt');
        return cached.response;
      }
      // Expired, remove it
      this.responseCache.delete(cacheKey);
    }
    return null;
  }

  /**
   * Cache a response
   */
  private cacheResponse(cacheKey: string, response: string): void {
    const now = Date.now();
    // Oldest first, so the expired answers are at the front: drop them, or the
    // cache of a long-lived agent only ever grows.
    this.responseCache.delete(cacheKey);
    for (const [key, { timestamp }] of this.responseCache) {
      if ((now - timestamp) / 1000 < this.cacheTTL) break;
      this.responseCache.delete(key);
    }
    this.responseCache.set(cacheKey, { response, timestamp: now });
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
  
  /** What runs the tool `name` in this turn. */
  private toolFunction(name: string, turn: ToolTurn | undefined): Function | undefined {
    return (turn?.functions ?? this.toolFunctions)[name];
  }

  /** What the hooks of a tool call are told. */
  private hookedCall(name: string, args: Record<string, any>, callId: string, turn?: ToolTurn): HookedCall {
    return { name, args, callId, tool: toolObjects.get(this.toolFunction(name, turn)!) };
  }

  /** Ask this agent's approval manager about a tool call; its autonomy level may answer. */
  private async approveCall(call: { id: string; name: string; args: Record<string, any> }, signal?: AbortSignal, turn?: ToolTurn) {
    const approved = this._autonomyConfig?.enabled && await levelApproves(this._autonomyConfig.level, call);
    return askApproval(this.approvalManager!, this, call, signal, { approved, owner: turn?.owner });
  }

  private invokeTool(
    name: string, args: Record<string, unknown>, turn?: ToolTurn, signal?: AbortSignal, callId?: string,
  ): Promise<unknown> {
    return traced('tool', name, () => ({ input: args }), () => this._runTool(name, args, turn, signal, callId));
  }

  /**
   * Run one registered tool implementation.
   *
   * The single place a tool actually executes, so the options that govern
   * execution have one seam rather than several: `toolsRunOn` decides WHERE
   * it runs (Python `tools_placement.ensure_tools_placed`).
   */
  private async _runTool(
    name: string,
    args: Record<string, unknown>,
    turn?: ToolTurn,
    signal?: AbortSignal,
    callId?: string,
  ): Promise<unknown> {
    const fn = this.toolFunction(name, turn)!;
    const handoff = handoffTools.get(fn);
    if (this._toolPlace) args = await askBeforePlacing(toolObjects.get(fn), args, { agentName: this.name, signal });
    const local = () => handoff
      ? this.executeHandoff(handoff, args, turn, signal)
      : this.callToolFunction(fn, args, signal, callId);
    const placed = this._toolPlace
      ? () => this._toolPlace!.runTool(name, args, local, toolObjects.get(fn))
      : local;
    if (!this._toolConfig) return placed();
    return executeWithToolConfig(this._toolConfig, name, placed, (ms) => wait(ms, signal), signal);
  }

  /** Tool objects also get `{ agentName, sessionId, signal }`, so that a cancelled run can stop their work. */
  private async callToolFunction(fn: Function, args: Record<string, unknown>, signal?: AbortSignal, callId?: string): Promise<unknown> {
    if (!toolObjects.has(fn)) return fn(args);
    const context: ToolContext = { agentName: this.name, sessionId: this.sessionId, signal, ...(wasApproved(args) && { approved: true }) };
    // The AI SDK's names for the same things.
    return fn(args, { ...context, abortSignal: signal, toolCallId: callId });
  }

  /** Whether calls of this tool never overlap another call: it says so, asks a person, or is an ordinary handoff. */
  private toolRunsAlone(name: string, turn: ToolTurn | undefined): boolean {
    const fn = this.toolFunction(name, turn);
    if (!fn) return false;
    const handoff = handoffTools.get(fn);
    if (handoff) return !handoff.config.allowParallel;
    const tool = toolObjects.get(fn);
    return tool?.parallel === false || Boolean(tool?.needsApproval);
  }

  /**
   * `toolConfig.allowGlobalTools`: resolve a tool the model named but the
   * agent does not carry from the process-global tool registry, registering
   * it for the rest of the run. Returns whether one was found.
   */
  private async resolveGlobalTool(name: string): Promise<boolean> {
    if (!this._toolConfig?.allowGlobalTools) return false;
    try {
      // What `registerTool()` was given, then the tools that are built by id.
      const tool: { execute?: (input: any, context?: ToolContext) => unknown } | null | undefined =
        (await import('../tools/decorator')).getTool(name)
        ?? (await loadNodeOnly<typeof import('../tools/registry/registry')>('tools/registry/registry')).tryCreateToolInstance(name);
      if (typeof tool?.execute !== 'function') return false;
      const execute = (input: unknown, context?: ToolContext) => tool.execute!(input, context);
      toolObjects.set(execute, tool as object);
      this.registerToolFunction(name, execute);
      return true;
    } catch {
      return false;
    }
  }

  /**
   * Process the tool calls of one model reply. They are checked in order and
   * then run together, unless `toolConfig.parallel` is false or a call must run
   * alone (see features/tool-round.ts).
   * @param toolCalls Tool calls from the model
   * @param signal Optional AbortSignal; when it aborts, this rejects at once
   * @returns One tool result for every call, in the order of the calls
   */
  private async processToolCalls(toolCalls: Array<any>, signal?: AbortSignal, onEvent?: (event: AgentEvent) => void, turn?: ToolTurn): Promise<Array<{role: string, tool_call_id: string, name: string, content: string}>> {
    const answers: Array<{role: string, tool_call_id: string, name: string, content: string}> = new Array(toolCalls.length);
    // Python `split_at_tool_limit`: calls over the cap are answered, not run.
    const asked = toolCalls.slice(0, this.maxToolCallsPerTurn);
    // Counted for the learning nudge, which only fires once the agent has
    // actually done some work (Python `_recent_tool_calls_count`).
    this._recentToolCalls += asked.length;

    const begin = async (position: number): Promise<(() => Promise<void>) | undefined> => {
      const toolCall = asked[position];
      const answer = (ok: boolean, content: string) => {
        answers[position] = { role: 'tool', tool_call_id: id, name, content };
        onEvent?.({ type: 'tool_result', callId: id, name, ok, output: content });
      };
      const { id, function: { name: calledName, arguments: argsString } } = toolCall;
      // `tool_call` is unwrapped below, so `name` is rebound to the REAL tool
      // for every observer after that point (Python invariant 6).
      let name: string = calledName;
      await Logger.debug(`Processing tool call: ${name}`, { arguments: argsString });

      // Track whether tool_call was already announced so the catch below can
      // announce it if a parse/validation failure rejected the call before the
      // normal emission point -- otherwise that path emits an orphan
      // tool_result with no matching tool_call to pair by callId.
      let toolCallEmitted = false;
      const refusal = turn?.repeats?.refuse(toolCall);

      const failed = async (error: any): Promise<void> => {
        // Cancellation is terminal: surface it to the caller instead of
        // burying it in a tool result (which would let the loop continue).
        if (signal?.aborted) {
          throw (signal as any).reason ?? error;
        }
        await Logger.error(`Error executing tool ${name}: ${error?.message ?? error}`, error);
        // A tool can throw anything, also a text or nothing at all.
        const failure = `Error: ${String(error?.message || (typeof error !== 'object' && error) || 'Unknown error')}`;
        // Malformed JSON or a non-object args value throws before the normal
        // tool_call emission. Announce it here (with empty args, since none
        // could be parsed) so this failure result still has a matching
        // tool_call by callId rather than orphaning it.
        if (!toolCallEmitted) {
          onEvent?.({ type: 'tool_call', callId: id, name, args: {} });
        }
        // The case the whole `ok` field exists for: a tool that failed WITH a
        // message is byte-identical to one that succeeded with a message, so
        // success can never be inferred from a non-empty output.
        answer(false, failure);
      };

      try {
        // Cancellation reaches the side-effecting boundary: if the caller
        // aborts after the model returned tool calls, stop before invoking the
        // tool rather than letting its network/process side effects run. The
        // abort-aware catch re-throws so the run stops (not swallowed into a
        // tool-error result).
        if (signal?.aborted) {
          throw (signal as any).reason ?? new Error('The operation was aborted');
        }

        // Parse arguments. JSON.parse can yield null, an array or a scalar;
        // AgentEvent.args declares Record<string, unknown>, and a tool wrapper
        // expecting named arguments cannot use any of those. Reject them here
        // so the contract holds for both the event and the invocation.
        const parsedArgs: unknown = parseToolArguments(argsString);
        if (parsedArgs === null || typeof parsedArgs !== 'object' || Array.isArray(parsedArgs)) {
          throw new Error(`Invalid arguments for tool ${name}: expected a JSON object`);
        }
        let args = parsedArgs as Record<string, unknown>;

        // Tool-search bridge. `tool_search` and `tool_describe` are answered
        // here from the deferred set (they never reach a user tool);
        // `tool_call` is unwrapped into the real call BEFORE the event, the
        // hooks and the approval gate, so every one of them sees the tool the
        // model actually asked for rather than the bridge.
        const bridge = turn?.toolSearch;
        if (bridge && bridge.bridgeMode) {
          if (name === 'tool_search' || name === 'tool_describe') {
            const { dispatchToolSearch, dispatchToolDescribe } = await import('./features/tool-search');
            const payload = name === 'tool_search'
              ? dispatchToolSearch(
                  String(args.query ?? ''),
                  typeof args.limit === 'number' ? args.limit : undefined,
                  bridge.deferrableTools,
                  bridge.config,
                )
              : dispatchToolDescribe(String(args.tool_name ?? ''), bridge.deferrableTools);
            const content = JSON.stringify(payload);
            onEvent?.({ type: 'tool_call', callId: id, name, args });
            toolCallEmitted = true;
            answer(true, content);
            return undefined;
          }
          if (name === 'tool_call') {
            const unwrapped = resolveUnderlyingCall(name, args);
            name = unwrapped.name;
            args = unwrapped.args;
          }
        }

        // Recorded after the bridge unwrap so the skill-review policy sees the
        // tool the model actually used, not `tool_call`.
        turn?.toolsUsed?.push(name);

        // Announced BEFORE anything can reject it, so every tool_result -- a
        // denial, a missing function, a thrown error -- has a matching
        // tool_call to pair with by callId. Emitting it only past the gates
        // left a denied or unregistered call producing an orphan result.
        onEvent?.({ type: 'tool_call', callId: id, name, args });
        toolCallEmitted = true;

        // A handoff's tool policy holds even if the model names another tool.
        if (turn?.scope?.allowedTools && !turn.scope.allowedTools.has(name)) {
          throw new Error(`Tool ${name} is not available in this handoff`);
        }

        if (refusal) {
          answer(false, refusal);
          return undefined;
        }

        // Check if function exists (allowGlobalTools may still find it).
        if (!this.toolFunction(name, turn) && !(await this.resolveGlobalTool(name))) {
          throw new Error(`Function ${name} not registered`);
        }

        // pre_tool_call and its more specific kin: a handler returning null blocks the
        // call (the model is told, as with an approval denial, so it can course-correct).
        const call = this.hookedCall(name, args, id, turn);
        const hooked = await beforeTool(this, call);
        if (hooked.blockedBy) {
          answer(false, `Error: Tool call "${name}" was blocked by a ${hooked.blockedBy} hook.`);
          return undefined;
        }
        let effectiveArgs = hooked.args;

        // Human-in-the-loop gate: block the tool until approved. A denial is
        // fed back to the model as the tool result so it can course-correct,
        // rather than aborting the run.
        if (this.approvalManager) {
          const decision = await this.approveCall({ id, name, args: effectiveArgs }, signal, turn);
          // Cancelled while waiting: stop the run, whatever the answer was.
          if (signal?.aborted) throw signal.reason ?? new Error('The operation was aborted');
          if ('refusal' in decision) {
            await Logger.debug(`Tool call denied by approval gate: ${name}`);
            // ok:false -- a denied tool did not run, and rendering it as a
            // success tells the user something happened that did not.
            answer(false, decision.refusal);
            return undefined;
          }
          effectiveArgs = decision.args;
        }

        // Doom-loop guard: the same call with the same arguments, over and
        // over, will not start working on the fourth try. Feed the model a
        // recovery instruction instead of burning the iteration budget.
        const loop = turn?.doomLoop;
        if (loop?.wouldLoop(name, effectiveArgs)) {
          const repeats = loop.identicalRun(name, effectiveArgs) + 1;
          loop.record(name, effectiveArgs, undefined, false);
          const recovery = loop.getRecoveryAction();
          const message = doomLoopMessage(name, repeats, recovery);
          // Out of recovery steps: no more tools, the model has to answer.
          if (recovery === 'abort' && turn?.repeats) turn.repeats.stopped = true;
          answer(false, message);
          return undefined;
        }
        // Before the call, so that equal calls of one round and failing calls count.
        loop?.record(name, effectiveArgs, undefined, true);

        // Everything above happens in call order; from here calls may overlap.
        return async () => {
          try {
            // Call the function - registered wrappers handle positional mapping.
            // Routed through invokeTool so `toolsRunOn` (where it runs) and
            // `toolConfig` (timeout/retry) apply to every path that runs a tool.
            const result = await runToolWithHooks(this, { ...call, args: effectiveArgs }, signal,
              () => this.invokeTool(name, effectiveArgs, turn, signal, id));

            // Serialize faithfully: .toString() rendered objects as
            // "[object Object]" and threw on null/undefined results. Preserve a
            // real null result as JSON "null" (result ?? '' collapsed it to "");
            // only undefined becomes empty content.
            const rawContent = typeof result === 'string'
              ? result
              : result === undefined
                ? ''
                : JSON.stringify(result);
            const content = this._toolConfig ? truncateToolOutput(this._toolConfig, rawContent) : rawContent;

            // `name` is part of the answer so the AI SDK adapter
            // (toAISDKPrompt) can set a non-empty toolName on the tool-result part —
            // without it, non-OpenAI providers reject the tool follow-up.
            answer(true, content);

            await Logger.debug(`Tool call result for ${name}:`, { result });
          } catch (error) {
            await failed(error);
          }
        };
      } catch (error) {
        await failed(error);
        return undefined;
      }
    };

    const together = asked.length > 1 && this._toolConfig?.parallel !== false;
    const alone = together ? planToolRound(asked, (name) => this.toolRunsAlone(name, turn)) : () => true;
    await runToolRound(asked.length, alone, begin, signal);
    turn?.repeats?.record(asked, answers);

    for (let i = asked.length; i < toolCalls.length; i++) {
      const { id, function: { name } } = toolCalls[i];
      const content = `Error: Tool call limit reached (${this.maxToolCallsPerTurn} calls in one round); "${name}" was not run.`;
      answers[i] = { role: 'tool', tool_call_id: id, name, content };
      onEvent?.({ type: 'tool_call', callId: id, name, args: {} });
      onEvent?.({ type: 'tool_result', callId: id, name, ok: false, output: content });
    }
    if (asked.length < toolCalls.length) {
      await Logger.warn(`Agent ${this.name}: ${toolCalls.length} tool calls in one round; only the first ${asked.length} ran (maxToolCallsPerTurn).`);
    }
    return answers;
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
   */
  async start(
    prompt?: string,
    previousResult?: string | AgentStreamOptions,
    onToken?: (token: string) => void,
    signal?: AbortSignal,
    onEvent?: (event: AgentEvent) => void,
    options?: AgentChatOptions,
  ): Promise<string> {
    [previousResult, signal, options] = readRunOptions<AgentChatOptions>(previousResult, signal, options);
    // Python parity (execution_mixin.py: `if prompt is None: prompt =
    // self.instructions or "Hello"`). An agent whose instructions ALREADY
    // describe the job should not have to repeat them as a prompt.
    const [task, turnOptions] = readPromptParts(this.resolveStartPrompt(prompt), options);
    const run = async () => {
      return this.savingFiles(() => this.startRun(task, previousResult, onToken, signal, onEvent, turnOptions));
    };
    // The events of a cached run are gone, and a task or a handoff is not part of this conversation.
    if (!this.cache || onEvent || runScopeOf(options)) return run();
    return this.fromCache(this.cacheKeyFor(task, previousResult, turnOptions), run, onToken);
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
    const iterative = this._autonomyConfig?.enabled && this._autonomyConfig.mode === 'iterative';
    if (!(iterative || this.planning) || runScopeOf(options) || runStepOf(options) || this._managedBackend || this._runtime) {
      return this.runRecorded(prompt, previousResult, onToken, signal, onEvent, options);
    }
    const task = previousResult ? prompt.replace('{{previous}}', () => previousResult) : prompt;
    const host = this.runHost(options, onToken, onEvent);
    // The time limit is for all turns together.
    return runTurnUntil<string>(this.name, signal ?? this.signal, this.maxExecutionTime, (own, bounded) => bounded(() => (iterative
      ? this.startAutonomous(host, task, own)
      : this.startPlanned(host, task, own, onToken, onEvent, options)))).catch((error) => {
      if (ranOutOfTime(error)) this.lastStopReason = 'timeout';
      else if ((signal ?? this.signal)?.aborted) this.lastStopReason = 'cancelled';
      throw error;
    });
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
    return Logger.duringRun(this.outputOf(options).logs, () => runPlanned(
      {
        ...host,
        // Only the answer has to fit an output schema.
        turn: (text, answer, turnSignal) => this.runRecorded(text, undefined, onToken, turnSignal, onEvent,
          withRunStep(options, { planned: true, draft: !answer, toolRounds: [] })),
      },
      task,
      {
        signal,
        maxSteps: (typeof this.planning === 'object' && this.planning.maxSteps) || 10,
        plan: async (planSignal) => {
          await this.ensureAuthCredentials();
          return this.draftPlan(task, planSignal);
        },
      },
    ));
  }

  /** This agent as a run of several turns sees it. */
  private runHost(options?: AgentChatOptions, onToken?: (token: string) => void, onEvent?: (event: AgentEvent) => void): RunHost {
    return {
      name: this.name,
      instructions: this.instructions,
      signal: this.signal,
      turn: (prompt, step, signal) => this.runRecorded(prompt, undefined, onToken, signal, onEvent, withRunStep(options, step)),
      ask: (prompt, asked) => this.completeOnce([{ role: 'user', content: prompt }], asked),
      usage: () => this.costSummary,
      forget: () => this.clearHistory(false),
    };
  }

  /** What a run of several turns takes from this agent. */
  private runInternals(): RunInternals {
    this.lastAutonomyResult = null;
    this._doomLoop?.reset();
    return { config: this._autonomyConfig, onEnd: (result) => { this.lastAutonomyResult = result; } };
  }

  private async startAutonomous(host: RunHost, task: string, signal?: AbortSignal): Promise<string> {
    const { runAutonomousLoop } = await import('./autonomous-run');
    return Logger.duringRun(this.outputOf().logs, async () => {
      // Kept here: another run of this agent may end meanwhile.
      let last: string | undefined;
      const turn: RunHost['turn'] = async (...args) => (last = await host.turn(...args));
      const result = await runAutonomousLoop({ ...host, turn }, task, { signal }, { ...this.runInternals(), throwErrors: true });
      if (result.success) return result.output;
      await Logger.warnAlways(`Agent ${this.name}: stopped before the task was done (${result.completionReason}, ${result.iterations} turns). See agent.lastAutonomyResult.`);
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
   * one rejects; `lastAutonomyResult` then says how far it got.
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
  private async runRecorded(
    prompt: string,
    previousResult: string | undefined,
    onToken: ((token: string) => void) | undefined,
    signal: AbortSignal | undefined,
    onEvent: ((event: AgentEvent) => void) | undefined,
    options?: AgentChatOptions,
  ): Promise<string> {
    [prompt, options] = readPromptParts(prompt, options);
    return runWithHooks(this, prompt, signal ?? this.signal, (asked) =>
      this.runAndRecord(asked, previousResult, onToken, signal, onEvent, options));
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
    await this.initDbSession();
    const persist = this.dbAdapter !== undefined && this.autoPersist;
    const askedAt = Date.now();

    // runTurn() replays this.messages AND appends the prompt itself, so the
    // user message goes into history only AFTER the call — pushing it first
    // sent every prompt to the model twice.
    const toolRounds: any[] = scope?.toolRounds ?? runStepOf(options)?.toolRounds ?? [];
    const { runId, recorder } = persist ? await this.startRecordedRun() : { runId: this.runId, recorder: undefined };
    let response: string;
    try {
      response = await this.runTurn(prompt, previousResult, onToken, signal, recorder ? recorder.watch(onEvent) : onEvent, options, toolRounds);
    } catch (error) {
      await recorder?.end({ error });
      throw error;
    }
    if (!scope) this.messages.push({ role: 'user', content: prompt }, ...toolRounds, { role: 'assistant', content: response });

    // Saved together once there is an answer: a question saved on its own would
    // come back with the next restore as if it still had to be answered.
    if (persist) {
      const saved = scope ? undefined : this._savedUnrestored;
      // Rows are read back by time. Of turns that overlap, the later answer's question
      // is dated after the earlier answer, so that each pair stays together. No two
      // rows share a time: not every store keeps such rows in the order they came.
      const questionAt = askedAt <= this._lastSavedAt ? this._lastSavedAt + 1 : askedAt;
      const answerAt = (this._lastSavedAt = Math.max(Date.now(), questionAt + toolRounds.length + 1));
      await this.persistMessage('user', prompt, questionAt, runId, saved);
      for (const [i, { role, content, tool_calls, tool_call_id, name }] of toolRounds.entries()) {
        await this.persistMessage(role, content, questionAt + 1 + i, runId, saved, { toolCalls: tool_calls, toolCallId: tool_call_id, name });
      }
      await this.persistMessage('assistant', response, answerAt, runId, saved);
      await recorder?.end();
    }
    return response;
  }

  /** The id for a turn that is saved, and what records it when the `db` keeps runs. */
  private async startRecordedRun(): Promise<{ runId: string; recorder?: RunRecorder }> {
    if (this._ownRunId && this._runRecorded) this.runId = randomUUID();
    this._runRecorded = true;
    const { runId } = this;
    if (typeof this.dbAdapter?.createRun !== 'function') return { runId };
    const { RunRecorder } = await import('../db/run-recorder');
    return {
      runId,
      recorder: RunRecorder.start(this.dbAdapter, {
        agent: this, id: runId, given: !this._ownRunId, sessionId: this.sessionId, agentName: this.name, model: this.llm, usage: () => this._budget.summary(),
      }),
    };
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
    // One place to record what the agent produced, so `getResult()` cannot
    // drift away from the turn machinery as entry points are added. A turn
    // that throws leaves the previous result in place rather than clearing it.
    let ended: AbortSignal | undefined;
    this.lastStopReason = null;
    try {
      const output = this.outputOf(options);
      const printer = !onToken && output.print ? answerPrinter() : undefined;
      const run = (events = onEvent) => runTurnUntil<string>(this.name, signal ?? this.signal, this.maxExecutionTime, (own, bounded) => {
        ended = own;
        return tracedTurn(this, prompt, events, own, (sink) =>
          bounded(() => this.runTurnUnrecorded(prompt, previousResult, onToken, own, sink, options, toolRounds, printer?.write)));
      }).finally(printer?.end);
      const agent = { name: this.name, model: this.llm, usage: () => this._budget.summary() };
      const result = await Logger.duringRun(output.logs, () =>
        output.report || output.file ? runWithOutput(output, agent, onEvent, !onToken, run) : run());
      this._lastResult = result;
      return result;
    } catch (error) {
      // The model call itself was fine, or never made: a guardrail, rule, hook or reflection ended the run.
      if (ended?.aborted) this.lastStopReason = ranOutOfTime(ended.reason) ? 'timeout' : 'cancelled';
      else if (!this.lastStopReason || this.lastStopReason === 'completed') this.lastStopReason = 'error';
      throw error;
    }
  }

  /** What this turn prints. */
  private outputOf(options?: AgentChatOptions): AgentOutput {
    if (options?.output === undefined) return this._output;
    if (typeof options.output === 'object') throw new TypeError('output of one call must be a preset name or a file name; give settings to the Agent');
    return resolveOutput(options.output);
  }

  /** {@link Agent.runTurn} without the `getResult()` bookkeeping. */
  private async runTurnUnrecorded(
    prompt: string,
    previousResult: string | undefined,
    onToken: ((token: string) => void) | undefined,
    signal: AbortSignal | undefined,
    onEvent: ((event: AgentEvent) => void) | undefined,
    options?: AgentChatOptions,
    toolRounds?: any[],
    print?: (token: string) => void,
  ): Promise<string> {
    // Steering guidance is folded in first, exactly where Python injects it at
    // the top of `chat()` -- before the backend/runtime branches, so a turn
    // that runs elsewhere is steered too.
    const steering = steeringNotesFor(this._messageSteering?.drain() ?? []);
    if (steering) prompt = `${prompt}\n\n${steering}`;

    // A managed runtime hosts the whole loop -- model calls, tools, the lot --
    // so the local turn machinery is skipped entirely (Python
    // `chat_mixin.py`: the `self.backend is not None` branch returns before
    // `_chat_impl`).
    if (this._managedBackend) {
      const asked = await startHooks(this, prompt);
      return completeHooks(this, prompt, await this.delegateTurnToBackend(this._managedBackend, asked, previousResult, onToken, signal, options));
    }
    // Same for a model-scoped runtime: it owns the turn (Python
    // `unified_execution_mixin`: runtime routing precedes the local loop).
    if (this._runtime) {
      return this.delegateTurnToRuntime(this._runtime, prompt, previousResult, onToken, signal, onEvent, options);
    }
    const turn = await this.prepareTurn(prompt, previousResult, options, signal);
    if (signal?.aborted) throw cancelledOr(undefined, signal);
    // Token sink: when a caller (e.g. stream()) supplies onToken, tokens go
    // there instead of the terminal; `output` and `verbose` say what else is printed.
    const sink = onToken ?? print;
    const countingSink = (token: string) => {
      if (!sink || signal?.aborted) return;
      turn.transcript.noteEmitted(token);
      sink(token);
    };
    const abortSignal = signal ?? this.signal;
    // Guardrail retry: a rejected answer goes back to the model with the
    // reason appended to THIS conversation, so it patches its previous answer
    // rather than the caller restarting the task. Bounded by
    // maxGuardrailRetries (3 with guardrails, as in Python; 0 without).
    for (let attempt = 0; ; attempt++) {
      // A retry repeats the failed model call only. A cancelled run is not
      // a transient failure.
      const mayRepeat = () => !abortSignal?.aborted && turn.transcript.canRepeatModelCall();
      const response = await this.withFallback((agent) => agent.withRetry(
        () => ConversationWindow.attempt(
          () => withTurnSeed(agent, turn.seed, () => agent.runTurnOnce(turn.prompt, undefined, countingSink, signal, onEvent, turn)),
          turn.transcript,
          mayRepeat,
          (from, to) => Logger.warn(`Agent ${this.name}: the request was too long for ${agent.llm}. Trying again with less of the conversation (about ${from} -> ${to} tokens).`),
        ),
        mayRepeat,
        abortSignal,
      ), mayRepeat);
      let reflected = response;
      try {
        const fitted = turn.answerSchema && !turn.answerFits ? await this.fitAnswer(turn, response) : response;
        reflected = await this.applyReflection(turn, fitted, signal);
        // Reflection rewrites as free text. What no longer fits the schema is not an improvement.
        if (turn.answerSchema && reflected !== fitted) reflected = await this.fitAnswer(turn, reflected).catch(() => fitted);
        if (onEvent && reflected !== fitted && turn.transcript.withdrawAnswer()) {
          onEvent({ type: 'retry', reason: this.lastReflections[0]?.reflection ?? '', text: turn.transcript.shownText });
          countingSink(reflected);
        }
        const final = await this.finishTurn(turn.userPrompt, reflected, turn, abortSignal);
        toolRounds?.push(...turn.transcript.toolRounds());
        if (turn.transcript.accepted !== undefined) this._window ??= new ConversationWindow();
        this._window?.commit(turn.transcript);
        return final;
      } catch (e) {
        if (abortSignal?.aborted) {
          throw cancelledOr(e, abortSignal, reflected);
        }
        const isRetry = e instanceof GuardrailRetry;
        if (!isRetry || attempt >= this.maxGuardrailRetries) {
          // Budget spent (or never granted): report it the way this agent
          // always has, so callers and existing tests see the same error.
          throw this.notAskedAgain(e);
        }
        turn.transcript.withdrawAnswer();
        onEvent?.({ type: 'retry', reason: (e as GuardrailRetry).feedback, text: turn.transcript.shownText });
        turn.transcript.reject(reflected, (e as GuardrailRetry).feedback);
        // A forced tool has had its round: correcting the answer must not run it again.
        turn.toolChoice = roundToolChoice(turn.toolChoice, 2, undefined);
      }
    }
  }

  /** The structured answer as text. One that is no JSON comes back as it is, for `fitAnswer()` to reject. */
  private async askForObject(backend: LLMProvider, messages: any[], turn: PreparedTurn, signal?: AbortSignal): Promise<string> {
    const { outputSchema: schema, temperature } = turn;
    try {
      const { object } = await backend.generateObject({ messages, schema, temperature, signal });
      // The AI SDK checks a schema object itself, and gives the parsed value: that need not fit the schema again.
      turn.answerFits = this._backendSource === 'ai-sdk' && isSchemaObject(schema);
      turn.answerDecoded = typeof object === 'string';
      return turn.answerDecoded ? object : JSON.stringify(object) ?? '';
    } catch (error) {
      const { code, partialText } = error as { code?: string; partialText?: string };
      if (code !== 'INVALID_OUTPUT' || partialText === undefined) throw error;
      turn.answerFits = turn.answerDecoded = false;
      return partialText;
    }
  }

  /** The error of a turn whose answer was rejected for the last time. */
  private notAskedAgain(error: unknown): unknown {
    if (!(error instanceof GuardrailRetry)) return error;
    return (error as { cause?: unknown }).cause || new Error(error.toBlockedMessage(this.name));
  }

  /** A structured answer that fits its schema. One that does not goes back to the model like a rejected guardrail. */
  private async fitAnswer(turn: Pick<PreparedTurn, 'answerSchema' | 'answerDecoded' | 'stopReason'>, answer: string): Promise<string> {
    answerCheck ??= await import('../schema/check-answer');
    const checked = await answerCheck.checkAnswer(turn.answerSchema, answer, turn.answerDecoded);
    if ('text' in checked) return checked.text;
    if (turn.stopReason === 'length_truncated') throw cutObjectError(answer);
    throw Object.assign(new GuardrailRetry(checked.problem), { cause: invalidOutputError(checked.problem, answer) });
  }

  /**
   * One non-streaming completion, used by the features that need to ask the
   * model something outside the main turn (reflection's critique, the
   * self-improvement review).
   *
   * `model` overrides the agent's own for this call (Python's `reflect_llm` /
   * per-feature `llm`), routed the same way the constructor routes the agent's
   * model so a `claude-*` critique model does not get sent to OpenAI.
   */
  private completeOnce(messages: Parameters<Agent['sendOnce']>[0], opts: Parameters<Agent['sendOnce']>[1] = {}): Promise<string> {
    const { model, signal } = opts;
    const own = model === undefined || model === this.llm;
    return this.withFallback(
      (agent) => agent.withRetry(() => agent.sendOnce(messages, own ? { ...opts, model: undefined } : opts), undefined, signal),
      () => own && !signal?.aborted,
    );
  }

  /** The call that condenses old turns. It is not begun when the budget has no room for it and the turn itself. */
  private askForSummary(content: string, turnMessages: any[], signal?: AbortSignal): Promise<string> {
    const messages = [{ role: 'user', content }];
    this._budget.ensureAffordable(parseModelString(this.llm).modelId, [...messages, ...turnMessages], this.defaultMaxTokens);
    return this.completeOnce(messages, { signal });
  }

  private async sendOnce(
    messages: Array<{ role: string; content: any; [key: string]: unknown }>,
    opts: { model?: string; schema?: Record<string, any>; temperature?: number; signal?: AbortSignal } = {},
  ): Promise<string> {
    const temperature = opts.temperature ?? this.defaultTemperature;
    const model = opts.model;
    const hasCustomEndpoint = this._baseURL !== undefined && this._baseURL !== '';

    if (model === undefined || model === this.llm) {
      if (this._useAISDKBackend) {
        const backend = await this.getBackend();
        if (opts.schema) {
          const structured = await backend.generateObject({
            messages: messages as any,
            schema: opts.schema,
            temperature,
            signal: opts.signal,
          });
          return typeof structured.object === 'string' ? structured.object : JSON.stringify(structured.object);
        }
        const result = await backend.generateText({ messages: messages as any, temperature, signal: opts.signal });
        return result.text ?? '';
      }
      const response = await this.llmService.generateChat(
        messages as any, temperature, undefined, undefined,
        opts.schema ? this.getResponseFormat(opts.schema) : undefined, opts.signal,
      );
      return response.content ?? '';
    }

    const parsed = hasCustomEndpoint && !model.includes('/')
      ? { providerId: 'openai', modelId: model }
      : parseModelString(model);
    if (parsed.providerId === 'openai') {
      // The key of an agent on another provider belongs to that provider, so
      // OpenAI's own server gets the one from the environment.
      const ownKey = hasCustomEndpoint || parseModelString(this.llm).providerId === 'openai';
      const service = hookedModel(this, model, this.openAIService(parsed.modelId, ownKey ? undefined : {}));
      const response = await service.generateChat(
        messages as any, temperature, undefined, undefined,
        opts.schema ? this.getResponseFormat(opts.schema) : undefined, opts.signal,
      );
      return response.content ?? '';
    }
    const { resolveBackend } = await import('../llm/backend-resolver');
    // The agent's own key and server serve another model of its own provider as well.
    const own = !this._modelObject && (this._apiKey !== undefined || this._baseURL) && parsed.providerId === parseModelString(this.llm).providerId;
    const resolved = await resolveBackend(model, {
      attribution: this.attribution ? this.ids() : undefined,
      ...(own && { config: { ...(this._apiKey !== undefined && { apiKey: this._apiKey }), ...(this._baseURL && { baseUrl: this._baseURL }), ...(this._plainFetch && { fetch: this._plainFetch }) } }),
    });
    const provider = hookedModel(this, model, tracedProvider(this.meteredProvider(this.withoutOwnRetries(resolved.provider), model)));
    if (opts.schema) {
      const structured = await provider.generateObject({
        messages: messages as any, schema: opts.schema, temperature, signal: opts.signal,
      });
      return typeof structured.object === 'string' ? structured.object : JSON.stringify(structured.object);
    }
    const result = await provider.generateText({ messages: messages as any, temperature, signal: opts.signal });
    return result.text ?? '';
  }

  /**
   * Python parity: the reflection loop in `agent/chat_mixin.py`. The model is
   * asked to critique its own answer and to say whether it is satisfactory;
   * an unsatisfactory answer is regenerated from the critique, up to
   * `maxIterations` rounds, and a "yes" only counts once `minIterations`
   * reflections have run.
   */
  private async applyReflection(turn: PreparedTurn, response: string, signal?: AbortSignal): Promise<string> {
    this.lastReflections = [];
    const config = this._reflectionConfig;
    if (!config) return response;

    const messages: Array<{ role: string; content: any; [key: string]: unknown }> = [
      // What the turn was asked with: the part of the conversation that fits, and the prompt.
      ...(turn.transcript.sent as any[]).slice(0, turn.transcript.promptAt + 1),
      { role: 'assistant', content: response },
    ];

    const result = await runReflectionLoop({
      response,
      messages,
      config,
      complete: (msgs, schema) => this.completeOnce(msgs as any, {
        model: config.llm,
        schema,
        temperature: turn.temperature,
        signal: signal ?? this.signal,
      }),
      signal: signal ?? this.signal,
      onReflection: (round) => {
        void Logger.debug(`Agent ${this.name} self reflection`, round);
      },
    });
    this.lastReflections = result.rounds;
    return result.response;
  }

  /**
   * Hand the turn to the managed runtime named by `backend`/`runOn`
   * (Python `execution_mixin.py::_delegate_to_backend`). Every per-call
   * option the caller passed -- `config` included -- is forwarded verbatim,
   * because the runtime, not this process, decides what to do with them.
   */
  private async delegateTurnToBackend(
    backend: ManagedBackendLike,
    prompt: string,
    previousResult: string | undefined,
    onToken: ((token: string) => void) | undefined,
    signal: AbortSignal | undefined,
    options?: AgentChatOptions,
  ): Promise<string> {
    if (previousResult) prompt = prompt.replace('{{previous}}', () => previousResult);
    const opts = options ?? {};
    this._taskContext = resolveTaskContext(opts);
    const delegation: BackendDelegationOptions = {
      temperature: opts.temperature ?? this.defaultTemperature,
      tools: opts.tools,
      outputJson: opts.outputJson,
      outputPydantic: opts.outputPydantic,
      reasoningSteps: opts.reasoningSteps,
      stream: opts.reasoningSteps === true ? false : (opts.stream ?? this.streamEnabled),
      taskName: opts.taskName,
      taskDescription: opts.taskDescription,
      taskId: opts.taskId,
      config: opts.config,
      forceRetrieval: opts.forceRetrieval,
      skipRetrieval: opts.skipRetrieval,
      attachments: opts.attachments,
      toolChoice: opts.toolChoice,
      ...(signal ? { signal } : {}),
    };
    this.lastStopReason = null;
    try {
      const response = await delegateToBackend(backend, prompt, signal ? { ...delegation, signal } : delegation, onToken);
      if (signal?.aborted) throw cancelledOr(undefined, signal, response);
      this.lastStopReason = 'completed';
      return response;
    } catch (error) {
      throw cancelledOr(error, signal);
    }
  }

  /**
   * Hand the turn to the runtime named by `runtime` (Python
   * `_chat_via_runtime`). The runtime runs the whole loop -- model calls and
   * tools -- so the local turn machinery is skipped, exactly as for a managed
   * backend.
   */
  private async delegateTurnToRuntime(
    resolved: ResolvedAgentRuntime,
    prompt: string,
    previousResult: string | undefined,
    onToken: ((token: string) => void) | undefined,
    signal: AbortSignal | undefined,
    onEvent: ((event: AgentEvent) => void) | undefined,
    options?: AgentChatOptions,
  ): Promise<string> {
    if (previousResult) prompt = prompt.replace('{{previous}}', () => previousResult);
    const opts = options ?? {};
    const task = resolveTaskContext(opts);
    this._taskContext = task;
    this.lastStopReason = null;
    const asked = await startHooks(this, prompt, withTaskContext({}, task));
    try {
      await this.ensureAuthCredentials();
      if (this._instructionFiles) await this.ensureProjectInstructions(); // says that they are not read here
      await this.ensureSkills();
      await this.loadConfiguredTools();
      const { outputSchema, answerSchema } = this.schemasOf(opts);
      const { configOverrides } = resolved.config;
      const response = await runTurnOnRuntime(resolved, this.inTemplate(asked), {
        temperature: this.defaultTemperature,
        ...(this.defaultMaxTokens !== undefined && { maxTokens: this.defaultMaxTokens }),
        ...configOverrides,
        ...(opts.temperature !== undefined && { temperature: opts.temperature }),
        agentConfig: setHidden({}, {
          model: this._modelInput, llm: this._llmConfig, apiKey: this._apiKey, baseURL: this._baseURL,
          fetch: this.attributedFetch(), reasoningEffort: this.reasoningEffort, stream: opts.stream ?? this.streamEnabled,
        }),
        systemPrompt: this.systemMessages(opts.skipRetrieval ? [] : await this.retrieveFor(asked))[0]?.content ?? null,
        modelRef: this.llm,
        tools: this.toolsForRuntime(asked, signal, onEvent, options),
        ...(opts.toolChoice !== undefined && { toolChoice: opts.toolChoice }),
        ...(outputSchema && { outputJson: outputSchema }),
        ...(opts.seed !== undefined && { seed: opts.seed }),
        ...(opts.attachments?.length && { attachments: opts.attachments }),
        taskName: opts.taskName,
        taskDescription: opts.taskDescription,
        taskId: opts.taskId,
        config: opts.config,
        ...(signal && { signal }),
      });
      if (signal?.aborted) throw cancelledOr(undefined, signal, response);
      const answer = answerSchema ? await this.fitAnswer({ answerSchema, stopReason: null }, response) : response;
      const final = await this.finishTurn(prompt, answer, { task, toolsUsed: [] }, signal);
      // The builtin runtime answers in one piece, so a streaming caller still
      // gets its text rather than nothing at all.
      if (final) onToken?.(final);
      this.lastStopReason = 'completed';
      return final;
    } catch (error) {
      throw cancelledOr(this.notAskedAgain(error), signal);
    }
  }

  /**
   * The definitions of this turn's tools, each with an `execute(args)` for the
   * runtime to call. It runs the tool here, past the same hooks and approval as
   * in the built-in loop, and throws when the tool failed or was refused.
   */
  private toolsForRuntime(
    prompt: string, signal?: AbortSignal, onEvent?: (event: AgentEvent) => void, options?: AgentChatOptions,
  ): any[] | undefined {
    const functions: Record<string, Function> = options?.tools ? Object.create(this.toolFunctions) : this.toolFunctions;
    const definitions = options?.tools ? this.processToolInputs(options.tools, [], functions) : this.tools;
    const turn: ToolTurn = { functions, scope: runScopeOf(options), sentPrompt: prompt };
    return definitions?.map((definition) => {
      const name = definition.function?.name;
      // Without a function here it is a tool that the provider runs.
      if (!name || !this.toolFunction(name, turn)) return definition;
      const execute = async (args: unknown, context?: { toolCallId?: string; signal?: AbortSignal }) => {
        let ok = false;
        const call = { id: context?.toolCallId ?? randomUUID(), function: { name, arguments: JSON.stringify(args ?? {}) } };
        const [{ content }] = await this.processToolCalls([call], context?.signal ?? signal, (event) => {
          if (event.type === 'tool_result') ok = event.ok;
          onEvent?.(event);
        }, turn);
        if (!ok) throw new Error(content.replace(/^Error: /, ''));
        return content;
      };
      // People are asked one question at a time.
      const alone = this.approvalManager || this._toolConfig?.parallel === false || this.toolRunsAlone(name, turn);
      return { ...definition, ...(alone && { parallel: false }), execute };
    });
  }

  private async withRetry<T>(fn: () => Promise<T>, canRetry: () => boolean = () => true, signal?: AbortSignal): Promise<T> {
    const cfg = this.retryConfig;
    if (!cfg) return fn();
    let attempt = 0;
    for (;;) {
      try {
        return await fn();
      } catch (error) {
        const retryable = cfg.shouldRetry ? cfg.shouldRetry(error) : isTransientError(error);
        if (!retryable || attempt >= cfg.maxRetries || !canRetry()) throw error;
        const delay = Math.min(cfg.baseDelay * 2 ** attempt, cfg.maxDelay);
        const jitter = delay * cfg.jitterRatio * Math.random();
        // Never sooner than the server asked, within `maxDelay` (as in Python).
        const asked = Math.min((requestedDelayMs(error) ?? 0) / 1000, cfg.maxDelay);
        attempt++;
        await Logger.warn(`Agent ${this.name}: retrying after a transient error (attempt ${attempt}/${cfg.maxRetries})`);
        // Cancelled while waiting: the next try reports it without calling the model.
        await wait(Math.max(delay + jitter, asked) * 1000, signal);
      }
    }
  }

  /** What the knowledge and the memory hold about `prompt`, for the system prompt. */
  private async retrieveFor(prompt: string): Promise<string[]> {
    const knowledge = this.knowledge && this.knowledge.autoRetrieve !== false && await this.retrieveKnowledge(prompt);
    const memories = this.hasMemory() && await this.recallMemory(prompt);
    return [...(knowledge ? [`Relevant knowledge:\n${knowledge}`] : []), ...(memories ? [`Relevant memories:\n${memories}`] : [])];
  }

  /**
   * `templates.prompt` wraps the user prompt; a `templates.response` with no
   * {response} placeholder is a formatting INSTRUCTION appended to the
   * prompt (Python `_chat_impl`) -- appending it to the system prompt would
   * lose it entirely under `useSystemPrompt: false`.
   */
  private inTemplate(prompt: string): string {
    const filled = applyPromptTemplate(this._templates, prompt);
    if (!this._templates?.response || responseTemplateIsWrapper(this._templates)) return filled;
    return `${filled}\n\nIMPORTANT: Format your response according to this template:\n${this._templates.response}`;
  }

  /** The schema that the model is given for the answer of a call, and the one that the answer is checked against. */
  private schemasOf(opts: AgentChatOptions): Pick<PreparedTurn, 'outputSchema' | 'answerSchema'> {
    const outputSchema = opts.outputJson ?? (opts.outputPydantic ? toJsonSchema(opts.outputPydantic) : undefined) ?? this.outputSchema;
    // A zod schema that converted for `outputPydantic` still checks the answer itself.
    const answerSchema = !opts.outputJson && opts.outputPydantic && outputSchema && outputSchema !== this.outputSchema
      ? opts.outputPydantic as Record<string, any>
      : outputSchema;
    return { outputSchema, answerSchema };
  }

  private async prepareTurn(prompt: string, previousResult: string | undefined, options?: AgentChatOptions, signal?: AbortSignal): Promise<PreparedTurn> {
    // Replace placeholder with previous result if available
    if (previousResult) {
      prompt = prompt.replace('{{previous}}', () => previousResult);
    }
    const opts = options ?? {};
    // The ledger in utils/parity-notice.ts is the single list; see it for why.
    for (const name of unhonouredFor('Agent.chat')) {
      const value = (opts as Record<string, unknown>)[name];
      if (value !== undefined && value !== false) notYetHonoured('Agent.chat', name);
    }
    if (opts.seed !== undefined && !this._useAISDKBackend && !this._fetchWrapped) {
      notYetHonoured('Agent.chat', 'seed', 'No fetch implementation is available to carry it.');
    }

    const userPrompt = prompt;
    // The nudge injected into THIS turn's prompt reflects work already done,
    // so capture the finished turn's tool count before the reset. Python fires
    // the nudge post-turn (`tool_execution.py` after the loop) for the next
    // call; here it rides the next prompt, which needs the previous count --
    // reading the freshly-zeroed counter meant the threshold could never pass.
    const previousToolCalls = this._recentToolCalls;
    this._recentToolCalls = 0;
    // Python parity (`chat_mixin.py`): task_name/task_description/task_id are
    // metadata for the whole turn, threaded to every observer. Hooks are this
    // SDK's observer channel, so they travel on the hook contexts, and the
    // agent keeps them readable via getTaskContext().
    const task = resolveTaskContext(opts);
    this._taskContext = task;
    prompt = await startHooks(this, prompt, withTaskContext({}, task));

    // Only what the agent was given is waited for: most have none of it.
    const extraSystem: string[] = [];
    if (this.auth !== undefined) await this.ensureAuthCredentials();
    if (this._projectInstructions === undefined) await this.ensureProjectInstructions();
    if (this._projectInstructions?.forFilesIn) {
      const said = [...(runScopeOf(opts)?.history ?? this.messages).map((m: any) => m.content), prompt];
      const forFiles = this._projectInstructions.forFilesIn(said.filter((text) => typeof text === 'string').join('\n'));
      if (forFiles) extraSystem.push(forFiles);
    }
    if (this._skillsInput !== undefined) await this.ensureSkills();
    await this.loadConfiguredTools();
    if (!opts.skipRetrieval) extraSystem.push(...await this.retrieveFor(prompt));
    // What the agent has learned so far, injected the way Python's
    // LearnManager.to_system_prompt_context() is.
    if (this._learnConfig) await this.ensureLearnManager();
    if (this._learnManager) {
      const learned = this._learnManager.toSystemPromptContext();
      if (learned) extraSystem.push(learned);
      const nudge = this.maybeEmitNudge(previousToolCalls);
      if (nudge) extraSystem.push(nudge);
    }
    if (this.planning && !runStepOf(options)?.planned) prompt = await this.applyPlanning(prompt, signal);
    prompt = this.inTemplate(prompt);
    const { outputSchema, answerSchema } = runStepOf(options)?.draft ? {} as Partial<PreparedTurn> : this.schemasOf(opts);
    // Turns that overlap may each bring a tool of the same name.
    const functions: Record<string, Function> = opts.tools ? Object.create(this.toolFunctions) : this.toolFunctions;
    const requestedTools = opts.tools ? this.processToolInputs(opts.tools, [], functions) : this.tools;
    // Progressive disclosure: a large deferrable tool list is replaced by the
    // three bridge tools, and the model searches for what it needs.
    const toolSearch = this._toolSearchConfig
      ? (await import('./features/tool-search')).assembleToolDefs(requestedTools, this._toolSearchConfig)
      : undefined;
    const offered = toolSearch && toolSearch.bridgeMode ? toolSearch.tools : requestedTools;
    // Providers refuse an empty tools list: no tools means no list.
    const tools = offered && offered.length > 0 ? offered : undefined;

    // Python (`llm/llm.py`): "If reasoning_steps is True, do a single
    // non-streaming call" -- a reasoning answer is only readable whole, so the
    // flag overrides both the agent default and a per-call `stream: true`.
    const streaming = opts.reasoningSteps === true ? false : (opts.stream ?? this.streamEnabled);

    // Attachments are ephemeral: the multimodal content is sent, the plain
    // text is what history, memory and the context manager keep.
    const promptContent = opts.attachments?.length
      ? await buildMultimodalPrompt(prompt, opts.attachments, {
        onWarning: (message) => { void Logger.warn(`Agent ${this.name}: ${message}`); },
      })
      : prompt;

    if (!this._useAISDKBackend) warnAboutAISDKSetting();
    if (this._window) await followModel(this.contextManager, this.llm);

    return {
      prompt,
      userPrompt,
      extraSystem,
      temperature: opts.temperature ?? this.defaultTemperature,
      tools,
      functions,
      streaming,
      outputSchema,
      answerSchema,
      toolChoice: normaliseToolChoice(opts.toolChoice),
      seed: opts.seed,
      promptContent,
      task,
      toolSearch,
      transcript: new TurnTranscript(),
      scope: runScopeOf(options),
      sentPrompt: prompt,
      toolsUsed: [],
      repeats: new RepeatGuard(),
      // A new turn is a new task: no actions yet, but the escalation count goes
      // on, so an agent that loops twice does not get the gentlest advice again.
      doomLoop: this._doomLoop?.forTurn(),
      owner: this,
      stopReason: null,
    };
  }

  /**
   * Python `_maybe_emit_nudge`: every `nudgeInterval` turns, and only once the
   * agent has actually done some work (`nudgeMinToolIters` tool calls), remind
   * it to persist anything reusable it discovered.
   */
  private maybeEmitNudge(recentToolCalls: number): string | null {
    const config = this._learnConfig;
    if (!config || config.nudgeInterval <= 0) return null;
    this._turnsSinceNudge += 1;
    if (this._turnsSinceNudge < config.nudgeInterval) return null;
    this._turnsSinceNudge = 0;
    if (recentToolCalls < config.nudgeMinToolIters) return null;
    return (
      '[System nudge] Review the recent conversation. If you discovered a ' +
      'non-trivial procedure or pattern, consider using available tools to ' +
      'persist this knowledge for future use. Skip if nothing noteworthy.'
    );
  }

  /**
   * Python `_process_auto_learning`: after the answer, `agentic` mode extracts
   * and stores learnings from the turn, `propose` mode extracts them into the
   * pending queue for a human to approve. Failures are swallowed -- a learning
   * pass must never break the turn that produced it.
   */
  private async captureLearnings(prompt: string, response: string): Promise<void> {
    const manager = this._learnManager;
    const config = this._learnConfig;
    if (!manager || !config) return;
    if (config.mode !== 'agentic' && config.mode !== 'propose') return;
    // `processAutoLearning` is the port of Python's `_process_auto_learning`:
    // it applies the mode (agentic stores, propose queues for approval) and
    // swallows its own failures. The extractor is bound to this agent's
    // transport so the extraction call goes wherever the agent's calls go.
    try {
      await manager.processAutoLearning(
        [{ role: 'user', content: prompt }, { role: 'assistant', content: response }],
        (extractionPrompt: string) => this.completeOnce(
          [{ role: 'user', content: extractionPrompt }],
          { model: config.llm },
        ),
      );
    } catch (error) {
      await Logger.debug(`Agent ${this.name}: auto-learning extraction failed`, error);
    }
  }

  private async finishTurn(
    prompt: string,
    response: string,
    { task, toolsUsed }: Pick<PreparedTurn, 'task' | 'toolsUsed'>,
    signal: AbortSignal | undefined,
  ): Promise<string> {
    // A `templates.response` that DOES carry {response} is a wrapper around
    // the answer rather than an instruction to the model.
    let final = this.applyRules(applyResponseTemplate(this._templates, response));
    if (this.guardrails.length > 0) final = await this.applyOutputGuardrails(final);
    if (signal?.aborted) throw cancelledOr(undefined, signal, response);
    final = await completeHooks(this, prompt, final, withTaskContext({}, task));
    // From here on the turn is kept (context, memory, history, session): the
    // last point where a cancelled one can still leave nothing behind.
    if (signal?.aborted) throw cancelledOr(undefined, signal, response);
    keepTurn(signal);
    if (this.contextManager) {
      this.contextManager.addUser(prompt);
      this.contextManager.addAssistant(final);
    }
    if (this.hasMemory()) await this.rememberTurn(prompt, final);
    if (this._learnManager) await this.captureLearnings(prompt, final);
    if (this._selfImprove) await this.runSkillReview(prompt, final, toolsUsed);
    return final;
  }

  /**
   * Python parity: `agent/skill_review.py` `SkillReviewMixin`. After a task
   * finishes, an opt-in guarded review turn runs an isolated model call
   * restricted to the single `skill_manage` tool and asks whether the session
   * revealed a reusable technique worth persisting.
   *
   * The guarantees are Python's and each is deliberate: off by default; never
   * run with the agent's full toolset; a review cannot trigger another
   * review; and any failure is swallowed, because a bookkeeping pass must
   * never break the task that produced it.
   */
  private async runSkillReview(prompt: string, response: string, toolsUsed: string[]): Promise<void> {
    const config = this._selfImprove;
    if (!config?.enabled || this._inSkillReview) return;
    const trajectory = { prompt, response, toolsUsed: [...toolsUsed] };

    const review = (async () => {
      this._inSkillReview = true;
      try {
        this.lastSkillProposals = await runSkillReviewTurn(
          config,
          trajectory,
          (reviewPrompt, tool) => this.withRetry(() => this.askWithSingleTool(reviewPrompt, tool)),
          (error) => { void Logger.debug(`Agent ${this.name}: skill review failed`, error); },
        );
      } finally {
        this._inSkillReview = false;
      }
    })();

    if (config.mode === 'background') {
      // Detached on purpose: a background review must not delay the answer.
      void review;
      return;
    }
    await review;
  }

  /**
   * One isolated model call offering exactly one tool, and nothing else.
   * Used by the skill review, whose whole guarantee is that it never runs
   * with the agent's own toolset.
   */
  private async askWithSingleTool(prompt: string, tool: unknown): Promise<RawSkillToolCall[]> {
    const messages = [{ role: 'user', content: prompt }];
    if (this._useAISDKBackend) {
      const backend = await this.getBackend();
      const result = await backend.generateText({
        messages: messages as any,
        temperature: this.defaultTemperature,
        tools: this.getFlatToolDefinitions([tool as any]),
        toolChoice: 'auto',
      });
      return (result.toolCalls ?? []) as RawSkillToolCall[];
    }
    const result = await this.llmService.generateChat(
      messages as any, this.defaultTemperature, [tool as any], 'auto',
    );
    return (result.tool_calls ?? []) as RawSkillToolCall[];
  }

  private async runTurnOnce(
    prompt: string,
    previousResult: string | undefined,
    emitToken: (token: string) => void,
    signal: AbortSignal | undefined,
    onEvent: ((event: AgentEvent) => void) | undefined,
    turn: PreparedTurn,
  ): Promise<string> {
    await Logger.debug(`Agent ${this.name} starting with prompt: ${prompt}`);

    // Explicit per-call signal wins over the agent-level default (mirrors
    // Python's resolution: cancel_token overrides interrupt_controller).
    const abortSignal = signal ?? this.signal;

    // Per-turn resolution of the agent defaults (see PreparedTurn).
    const temperature = turn.temperature;
    const tools = turn.tools;
    const streaming = turn.streaming;
    const outputSchema = turn.outputSchema;
    const toolChoice = turn.toolChoice;
    const history = turn.scope?.history ?? this.messages;
    turn.sentPrompt = prompt;

    try {
      // Replace placeholder with previous result if available
      if (previousResult) {
        prompt = prompt.replace('{{previous}}', () => previousResult);
      }

      // Initialize messages array with system prompt and conversation history
      if (!turn.transcript.history) {
        turn.transcript.history = history;
        this._window?.resume(turn.transcript);
      }
      const messages: Array<any> = [...this.systemMessages(turn.extraSystem), ...replayedMessages(history, turn.transcript.sentFrom)];

      // Add current user prompt. `promptContent` is the plain prompt unless the
      // call carried attachments, in which case it is the multimodal array.
      messages.push({ role: 'user', content: turn.promptContent });
      const roundsDone = turn.transcript.begin(messages);
      const fitContext = () => {
        this._window?.fit(turn.transcript, this.contextManager, tools);
        return this._window?.summarize(turn.transcript, this.contextManager, (content) => this.askForSummary(content, messages, abortSignal), abortSignal);
      };
      await fitContext();
      if (!roundsDone) this._budget.ensureAffordable(parseModelString(this.llm).modelId, messages, this.defaultMaxTokens);
      
      let finalResponse = '';
      // Reset per run; set to a terminal value before returning/throwing so
      // callers can tell a completed run from a truncated one.
      this.lastStopReason = turn.stopReason = null;
      // The provider's finish reason for the latest model call of this turn.
      let finishReason: string | undefined;
      const onFinish = (reason: string) => { finishReason = reason; };
      
      // Use AI SDK backend for non-OpenAI providers
      if (this._useAISDKBackend) {
        const backend = await this.getBackend();
        // A model object may not look at the signal itself.
        if (abortSignal?.aborted) throw cancelledOr(undefined, abortSignal);

        if (tools && tools.length > 0) {
          // Tools survive on every provider: format once (provider-agnostic
          // ToolDefinition) and let the AI SDK backend translate at the
          // transport — the same contract litellm gives the Python SDK.
          const toolDefinitions = this.getFlatToolDefinitions(tools);
          let continueConversation = true;
          let iterations = roundsDone;
          const maxIterations = this.maxIterations;

          while (continueConversation) {
            iterations++;
            // Set when no tool may run any more: this request asks for the answer.
            const wrapUp = wrapUpMessage(iterations, maxIterations, turn.repeats);
            const request = wrapUp ? [...messages, wrapUp] : messages;
            const roundChoice = roundToolChoice(toolChoice, iterations, wrapUp) ?? 'auto';

            // Stop between round-trips if cancelled (before another model call
            // or another batch of tool executions).
            if (abortSignal?.aborted) {
              throw (abortSignal as any).reason ?? new Error('The operation was aborted');
            }

            // Stream the round when streaming is on, instead of always calling
            // generateText. Two things were wrong with doing it unconditionally:
            // `stream: true` silently had no effect once tools were configured on
            // any non-OpenAI provider, and -- worse -- the round's assistant text
            // was DROPPED. A model that says "Let me check." before calling a
            // tool had that sentence recorded into `messages` for its own context
            // and never delivered to the caller, so a user saw a tool run with no
            // explanation of why.
            //
            // StreamChunk carries text AND toolCalls, and StreamTextOptions
            // extends GenerateTextOptions, so one shape covers both.
            let result: { text: string; toolCalls?: any[] };
            let streamedText = '';
            try {
              if (streaming) {
                const stream = await backend.streamText({
                  messages: request,
                  temperature,
                  tools: toolDefinitions,
                  toolChoice: roundChoice,
                  signal: abortSignal,
                });
                const streamedCalls: any[] = [];
                for await (const chunk of stream) {
                  if (chunk.finishReason) finishReason = chunk.finishReason;
                  if (chunk.text) {
                    emitToken(chunk.text);
                    streamedText += chunk.text;
                  }
                  streamedText = (chunk as HookedChunk).replacesText ?? streamedText;
                  if (chunk.toolCalls && chunk.toolCalls.length > 0) {
                    streamedCalls.push(...chunk.toolCalls);
                  }
                }
                result = { text: streamedText, toolCalls: streamedCalls.length > 0 ? streamedCalls : undefined };
              } else {
                const reply = await backend.generateText({
                  messages: request,
                  temperature,
                  tools: toolDefinitions,
                  toolChoice: roundChoice,
                  signal: abortSignal,
                });
                finishReason = reply.finishReason;
                result = reply;
              }
            } catch (error) {
              // `ai` 7 refuses a reply that calls a tool when none may run. Its text still counts.
              const refused = (error as { cause?: { name?: string; content?: { type: string; text?: string }[] } })?.cause;
              if (!wrapUp || refused?.name !== 'AI_ToolChoiceViolationError') throw error;
              result = { text: (refused.content ?? []).map((part) => (part.type === 'text' ? part.text : '')).join('') };
              if (streaming && !streamedText && result.text) emitToken(result.text);
            }
            if (wrapUp) result = { text: result.text };

            messages.push({
              role: 'assistant',
              content: result.text || '',
              tool_calls: result.toolCalls,
            });

            if (result.toolCalls && result.toolCalls.length > 0) {
              const toolResults = await this.processToolCalls(result.toolCalls, abortSignal, onEvent, turn);
              messages.push(...toolResults);
              await fitContext();
              continueConversation = true;
            } else {
              // Tool loop is done. When outputSchema is also configured, honor
              // it instead of dropping it: re-issue the final turn through
              // generateObject so structured output survives alongside tools —
              // mirrors the OpenAI native path threading responseFormat through
              // the loop.
              if (outputSchema) {
                // Without the draft just added: Claude refuses a structured
                // request that ends with an assistant message.
                finalResponse = await this.askForObject(backend, messages.slice(0, -1), turn, abortSignal);
                finishReason = undefined; // the draft's, which is not the answer
              } else {
                finalResponse = result.text || '';
              }
              if (wrapUp) finalResponse = answerAtLimit(this.name, maxIterations, finalResponse, finishReason, messages, turn);
              continueConversation = false;
            }
          }
        } else if (outputSchema) {
          // Structured output via the AI SDK backend's generateObject.
          finalResponse = await this.askForObject(backend, messages, turn, abortSignal);
        } else if (streaming) {
          // Streaming with AI SDK backend
          const stream = await backend.streamText({
            messages,
            temperature,
            signal: abortSignal
          });
          
          let accumulated = '';
          for await (const chunk of stream) {
            if (chunk.finishReason) finishReason = chunk.finishReason;
            if (chunk.text) {
              emitToken(chunk.text);
              accumulated += chunk.text;
            }
            accumulated = (chunk as HookedChunk).replacesText ?? accumulated;
          }
          finalResponse = accumulated;
        } else {
          // Non-streaming with AI SDK backend
          const result = await backend.generateText({
            messages,
            temperature,
            signal: abortSignal
          });
          finishReason = result.finishReason;
          finalResponse = result.text;
        }
      } else if (tools) {
        // Unified streaming/tools loop (OpenAI). Streaming and tools are no
        // longer mutually exclusive: when `stream` is set, text deltas, tool
        // calls and tool results interleave on one request per round-trip via
        // streamChatWithTools; otherwise a single blocking generateChat is used.
        let continueConversation = true;
        let iterations = roundsDone;
        const maxIterations = this.maxIterations; // Prevent infinite loops (configurable)

        while (continueConversation) {
          iterations++;
          // Set when no tool may run any more: this request asks for the answer.
          const wrapUp = wrapUpMessage(iterations, maxIterations, turn.repeats);
          const request = wrapUp ? [...messages, wrapUp] : messages;
          const roundChoice = roundToolChoice(toolChoice, iterations, wrapUp);

          // Stop between round-trips if cancelled (before another model call
          // or another batch of tool executions).
          if (abortSignal?.aborted) {
            throw (abortSignal as any).reason ?? new Error('The operation was aborted');
          }

          // Tool rounds and the structured final response are separate concerns.
          // OpenAI treats `tools` and `response_format` (json_schema) as mutually
          // exclusive: sending both can make a tool round get rejected before it
          // returns tool_calls. So during tool rounds we omit the schema and let
          // the model decide; once the model stops calling tools we re-issue a
          // final request with the schema applied to shape the answer.
          const response = streaming
            ? await this.llmService.streamChatWithTools(
                request,
                temperature,
                tools,
                (token: string) => emitToken(token),
                roundChoice,
                undefined,
                abortSignal
              )
            : await this.llmService.generateChat(
                request, temperature, tools, roundChoice, undefined, abortSignal
              );

          const calls = wrapUp ? undefined : response.tool_calls;

          // Add assistant response to messages
          messages.push({
            role: 'assistant',
            content: response.content || '',
            tool_calls: calls
          });

          // Check if there are tool calls to process
          if (calls && calls.length > 0) {
            // Process tool calls and add results to messages
            const toolResults = await this.processToolCalls(calls, abortSignal, onEvent, turn);
            messages.push(...toolResults);
            await fitContext();

            // Continue conversation to get final response
            continueConversation = true;
          } else if (outputSchema) {
            // Model produced no tool calls: issue one final request that pins the
            // structured output schema. Tools are omitted here so `tools` and
            // `response_format` never coexist (OpenAI treats them as mutually
            // exclusive). generateChat sends the full history.
            const finalResp = await this.llmService.generateChat(
              messages, temperature, undefined, undefined, this.getResponseFormat(outputSchema), abortSignal
            );
            finalResponse = finalResp.content || response.content || '';
            finishReason = finalResp.finishReason;
            continueConversation = false;
          } else {
            // No tool calls, we have our final response
            finalResponse = response.content || '';
            finishReason = response.finishReason;
            continueConversation = false;
          }
          if (wrapUp) finalResponse = answerAtLimit(this.name, maxIterations, finalResponse, finishReason, messages, turn);
        }
      } else if (streaming && !outputSchema) {
        // Use streaming with full conversation history (OpenAI, no tools)
        finalResponse = await this.llmService.streamChat(
          messages,
          temperature,
          (token: string) => {
            emitToken(token);
          },
          abortSignal,
          onFinish
        );
      } else if (outputSchema) {
        // Structured output (no tools): go through generateChat so the full
        // `messages` history (system + prior turns + current prompt) is sent.
        // generateText only takes a single prompt + system prompt, so on a
        // follow-up it dropped every earlier turn and produced contextually
        // wrong structured responses.
        const response = await this.llmService.generateChat(
          messages,
          temperature,
          undefined,
          undefined,
          this.getResponseFormat(outputSchema),
          abortSignal
        );
        finalResponse = response.content || '';
        finishReason = response.finishReason;
      } else if (history.length > 0 || Array.isArray(turn.promptContent) || turn.transcript.corrected) {
        // Prior conversation history exists (e.g. restored via setHistory).
        // A multimodal prompt lands here too: generateText takes a single
        // string, so an attachment array would be stringified into "[object
        // Object]" and the image silently lost.
        // generateText only takes a single prompt + system prompt and drops
        // every earlier turn, so a restored chat would be invisible to the
        // model. generateChat sends the full `messages` history built above.
        const response = await this.llmService.generateChat(
          messages,
          temperature,
          undefined,
          undefined,
          this.getResponseFormat(outputSchema),
          abortSignal
        );
        finalResponse = response.content || '';
        finishReason = response.finishReason;
      } else {
        // Use regular text generation without streaming
        const response = await this.llmService.generateText(
          prompt,
          // '' rather than the instructions when `useSystemPrompt` is false:
          // generateText takes the system prompt as a string, so this is how
          // "no system message" is spelled on that path.
          this.systemMessages(turn.extraSystem)[0]?.content ?? '',
          temperature,
          undefined,
          undefined,
          this.getResponseFormat(outputSchema),
          abortSignal,
          onFinish
        );
        finalResponse = response;
      }

      // A model that does not look at the signal answers too late.
      if (abortSignal?.aborted) throw cancelledOr(undefined, abortSignal, finalResponse);
      // A run that reaches here finished normally (a step limit has set its own reason).
      this.lastStopReason = turn.stopReason ??= stopReasonFor(finishReason, finalResponse);
      return finalResponse;
    } catch (error) {
      // Preserve a more specific reason (e.g. 'max_steps') if already set.
      // `runTurn` says how a stopped run ended: this may be what it left behind.
      if (!abortSignal?.aborted) this.lastStopReason = turn.stopReason ??= 'error';
      await logErrorOnce('Error in agent execution', error, abortSignal);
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
  async *stream(prompt: string, opts?: AgentStreamOptions): AsyncIterable<string> {
    let sawDelta = false;
    const structured = this.answersInSchema(opts);
    const events = this.streamEvents(prompt, opts);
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
    return !runStepOf(opts)?.draft && Boolean(opts?.outputJson ?? opts?.outputPydantic ?? this.outputSchema);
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
  async *streamEvents(prompt: string, opts?: AgentStreamOptions): AsyncIterable<AgentEvent> {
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

    const run = this.savingFiles(() => this.runRecorded(prompt, opts?.previousResult, onToken, controller.signal, onEvent, opts))
      .then((text) => ({ text } as { text: string }))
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
      yield { type: 'finish', text: result.text };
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
  // `errorsAsNull: false` is the default contract spelled out -- still a
  // rejection, still `Promise<string>`. It needs its own overload because the
  // one above types `options` as AgentChatOptions, which does not know the key.
  async chat(
    prompt: string,
    previousResult: string | undefined,
    signal: AbortSignal | undefined,
    options: AgentChatCallOptions & { errorsAsNull: false },
  ): Promise<string>;
  async chat(
    prompt: string,
    previousResult: string | undefined,
    signal: AbortSignal | undefined,
    options: AgentChatCallOptions & { errorsAsNull: true },
  ): Promise<string | null>;
  async chat(
    prompt: string | AgentPromptParts,
    previousResult?: string | AgentChatCallOptions,
    signal?: AbortSignal,
    options?: AgentChatCallOptions,
  ): Promise<string | null> {
    [previousResult, signal, options] = readRunOptions<AgentChatCallOptions>(previousResult, signal, options);
    try {
      return await this.chatOrThrow(prompt as string, previousResult, signal, options);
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
    await this.initDbSession();
    
    // Check cache first. previousResult is part of the key: it is substituted
    // into the prompt before the model sees it, so a different chained context
    // is a different call and must miss the cache.
    const run = async () => {
      return this.savingFiles(() => this.runRecorded(prompt, previousResult, undefined, signal, undefined, options));
    };
    if (!this.cache) return run();
    return this.fromCache(this.cacheKeyFor(prompt, previousResult, options, scope?.history), run);
  }

  /** The cached answer, or the one of `run`, which is then cached. */
  private async fromCache(key: string | undefined, run: () => Promise<string>, onToken?: (token: string) => void): Promise<string> {
    if (key === undefined) return run();
    const cached = this.getCachedResponse(key);
    if (cached) {
      // A served cache hit is still what the agent produced this turn, so
      // getResult() must reflect it -- runTurn (which records _lastResult) is
      // skipped on this path, so record it here.
      onToken?.(cached);
      return (this._lastResult = cached);
    }
    const response = await run();
    this.cacheResponse(key, response);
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
   * Persist a message to the database
   *
   * @param saved - gets the id of the row, when the message is in memory too
   */
  private async persistMessage(role: 'user' | 'assistant' | 'system' | 'tool', content: string, createdAt: number, runId: string, saved?: Set<string>, tool?: Pick<DbMessage, 'toolCalls' | 'toolCallId' | 'name'>): Promise<void> {
    if (!this.dbAdapter) return;
    
    try {
      const message: DbMessage = {
        id: randomUUID(),
        sessionId: this.sessionId,
        runId,
        role,
        content,
        ...tool,
        createdAt
      };
      saved?.add(message.id);
      await this.dbAdapter.saveMessage(message);
    } catch (error) {
      await Logger.warnAlways(`Agent ${this.name}: a message of chat ${this.sessionId} could not be saved:`, error);
    }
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
   * reports; planning and LLM guardrails use their own connections and are
   * not included.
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

    if (!this._backendPromise) {
      this._backendPromise = (async () => {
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
        this._backend = provider;
        this._backendSource = result.source;
        Logger.debug(`Agent ${this.name} using ${result.source} backend for ${this.llm}`);
        return { ...result, provider };
      })();
    }

    const result = await this._backendPromise;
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
  private async savingFiles<T>(run: () => Promise<T>): Promise<T> {
    if (!this._autonomyConfig?.snapshot) return run();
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
