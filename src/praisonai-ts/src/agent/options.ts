/**
 * What a developer may give an Agent: `AgentOptions` for `new Agent({ ... })` and
 * `RunOptions` for one call, such as `agent.start(prompt, { ... })`. Types only.
 *
 * An editor shows the first lines of each comment, so they say what the option does and
 * what happens without it. The common ones come first in each interface.
 */
import type { ApprovalManager } from '../ai/tool-approval';
import type { HooksConfig, OutputConfig } from '../config';
import type { ContextManager, ContextManagerConfig } from '../context/manager';
import type { DbAdapter } from '../db/types';
import type { Guardrail, GuardrailConfig, GuardrailContext, GuardrailResult, GuardrailSettings } from '../guardrails';
import type { HookEvent, HookHandler, HookOptions, HooksManager } from '../hooks/manager';
import type { MemoryProtocol } from '../memory/adapters';
import type { Rule, RulesManager, RulesManagerConfig } from '../memory/rules-manager';
import type { AgentMemoryConfig, MemoryStoreLike } from '../memory/source';
import type { PlanningAgentConfig } from '../planning';
import type { AgentRuntimeProtocol, RuntimeConfig } from '../runtime/protocols';
import type { SkillsInput } from '../skills';
import type { AgentTools } from '../tools/agent-tools';
import type { PythonHookEvent } from './features/agent-hooks';
import type { BudgetExceededAction } from './features/budget';
import type { AgentKnowledgeInput } from './features/knowledge-input';
import type { AgentModelInput } from './features/model-input';
import type { ManagedBackendLike, ToolPlaceLike } from './features/placement';
import type { Handoff } from './handoff';
import type { ProjectInstructionsConfig } from './project-instructions';
import type { RunOutcome } from './run-outcome';
import type { Agent } from './simple';

// `(string & {})` allows any text and still lets the editor offer the names beside it.
type OutputName = 'silent' | 'verbose' | 'status' | 'trace' | 'debug' | 'editor' | 'json';
type WebSearchName = 'auto' | 'tavily' | 'exa' | 'perplexity' | 'parallel' | 'brave' | 'duckduckgo' | 'searxng';

/**
 * Options of `new Agent({ ... })`. All of them are optional; most agents need only
 * `instructions`, `model` and `tools`.
 */
export interface AgentOptions {
  // ---- What the agent is ----

  /** What the agent does and how: its system prompt. Default: built from `role`, `goal` and `backstory`, else a general assistant. */
  instructions?: string;
  /** Name in logs, handoffs, teams and saved memories. Default: a random one. */
  name?: string;
  /**
   * The model: `'gpt-6-luna'`, `'anthropic/claude-sonnet-5-5'`, or with settings `{ model, temperature, maxTokens, apiKey, baseURL, ... }`.
   * Also a model object: one of the AI SDK such as `openai('gpt-6-luna')`, or an `LLMProvider` such as `ScriptedModel`,
   * alone or as the `model` of the settings.
   * Default: chosen by the API key in the environment, `gpt-6-luna` for OpenAI. Without a `temperature` none is sent.
   */
  model?: AgentModelInput;
  /** Another name of `model`, which wins when both are given. */
  llm?: AgentModelInput;
  /**
   * What the agent can call: a list of plain functions, `tool({ ... })`, AI SDK tools, `MCP` connections or OpenAI tool
   * definitions; or a named set of tool objects, `{ weather: tool({ ... }) }`. Default: none. Anything else throws.
   * The model learns the inputs of a plain function from its parameter names. Minified code loses them, and so does
   * React Native: use `tool({ name, description, parameters, execute })` there.
   */
  tools?: AgentTools;
  /** How much the model thinks before it answers. `'off'` is as little as it allows. Default: the model's own. A model that cannot reason ignores it. */
  reasoningEffort?: 'off' | 'minimal' | 'low' | 'medium' | 'high' | 'xhigh' | 'max' | (string & {});

  // ---- What it answers and prints ----

  /** JSON Schema or zod schema that every answer has to fit. The answer is returned as JSON text; `output` of a call gives a value. Default: free text. */
  outputSchema?: Record<string, any>;
  /** Name of `outputSchema` in the request. Default: `'response'`. */
  outputSchemaName?: string;
  /**
   * What to print: `'silent'`, `'verbose'`, `'status'` (tool calls), `'trace'` (with times), `'debug'` (with tokens and
   * cost), `'editor'` (numbered steps), `'json'` (one object per line), a file name to save each answer to, or
   * settings. Wins over `verbose`. Default: as `verbose` says.
   */
  output?: boolean | OutputName | (string & {}) | OutputConfig;
  /** Print the answer while it arrives. `false` never writes to stdout and hides warnings. Default: only on a terminal. */
  verbose?: boolean;
  /** Ask the model for its answer piece by piece. Default: `true`. */
  stream?: boolean;
  /** Ask the model to format its answers as Markdown. Default: `true`. */
  markdown?: boolean;
  /** Format the SDK's own log lines for reading. Default: `false`, or the environment variable `PRAISON_PRETTY`. */
  pretty?: boolean;

  // ---- How it reaches the model ----

  /** API key of the model provider. Default: from the environment, such as `OPENAI_API_KEY`. */
  apiKey?: string;
  /** Address of the model provider, for a proxy or an OpenAI-compatible server. Default: the provider's own. */
  baseURL?: string;
  /** Your own `fetch` for requests to the model, such as one that adds the key outside a browser. Default: the global `fetch`. */
  fetch?: typeof fetch;
  /** Bill a subscription instead of an API key: a name given to `registerAuthProvider()`, such as `'claude-code'`. Default: the API key. */
  auth?: string;
  /**
   * Try again after rate limits, server errors and lost connections, with growing pauses: `true` (3 times, starting at
   * 5 seconds) or settings. An answer that broke off is asked for again unless a part of it was shown.
   * Default: the model client tries three times, quickly.
   */
  retry?: boolean | AgentRetryConfig;

  // ---- Limits of a run ----

  /**
   * Rounds of tool calls in one run. Then the model is asked once more, without tools, for the best answer it
   * can give, and `lastStopReason` is `'max_steps'`; it throws only when there is no text at all. Default: 20.
   */
  maxIterations?: number;
  /** Tool calls that run in one round. The model is told that the others did not run. Default: 10. */
  maxToolCallsPerTurn?: number;
  /**
   * An answer that the output token limit cut off is asked for further, and the parts are put together: `true` (at most 3
   * more requests, each with its own limit), `false`, or how many. Not for an answer that has to fit a schema. Default: `true`.
   */
  outputContinuation?: boolean | number;
  /**
   * Seconds one run may take, with its model calls, retries, tools and handoffs. Then it throws a `ModelAnswerError`
   * with the code `TIME_LIMIT`, and `lastStopReason` is `'timeout'`. Default, and for `0`: no limit.
   */
  maxExecutionTime?: number;
  /** US dollars this agent may spend on model calls in all, by the token prices in `MODEL_PRICING`. Default, and for `0`: no limit. */
  maxBudget?: number;
  /**
   * What happens at `maxBudget`: `'stop'` throws a `BudgetExceededError` and refuses later calls, also one that would
   * probably cross it; `'warn'` logs; a function gets `(totalCost, maxBudget)`. Default: `'stop'`.
   * An answer that was paid for is in the error's `partialText`.
   */
  onBudgetExceeded?: BudgetExceededAction;
  /** Aborting it stops every run of this agent, with its model request. The `signal` of a call wins. Default: none. */
  signal?: AbortSignal;

  // ---- What it remembers ----

  /**
   * Id of the conversation. Given one, the agent goes on with what was said under it before, kept in your `db`, or
   * without one in a file below `~/.praisonai`. Default: a new conversation that is not kept.
   */
  sessionId?: string;
  /** Where conversations are saved, such as `db('sqlite:./chats.db')`. Default: nowhere, or a file with `sessionId`. */
  db?: DbAdapter;
  /** Load the saved conversation before the first turn. Default: `true`. */
  autoRestore?: boolean;
  /** Save each turn. Default: `true`. */
  autoPersist?: boolean;
  /** Saved messages to load at most. Default: 100. */
  historyLimit?: number;
  /**
   * Write each step of a run to a file before it is acted on, so that `resumeRunId` can go on with it after a crash.
   * The file holds the prompt, the tool arguments, the tool results and the answer as they are, also keys and passwords,
   * until `new RunJournal().deleteEndedRuns()` removes them. `agent.lastDurableRunId` is the id of the latest run (none after an answer from the `cache`), set before
   * the model is asked, and `(await journal.runMeta(id)).answer` its answer, also when the program was killed before it
   * could use it. An agent that works for a tool or a handoff of this one writes no run of its own. Give the agent
   * a `name`, by which a new process knows its runs. With `planning` or iterative `autonomy` each step is a run of its own,
   * and `resumeRunId` does not work. Needs Node.js 22.13, or the package `better-sqlite3`. Default: `false`.
   */
  durable?: boolean;
  /** The file of `durable`, which {@link RunJournal} reads. Default: `~/.praisonai/runs/journal.db`. */
  journalPath?: string;
  /** Id of the run in the `db` and in traces. Given one, all turns count as one run. Default: a new id for the agent, or for each turn with a `db`. */
  runId?: string;
  /**
   * Facts that outlast a conversation; those that fit the prompt are added to it. `true` (until the program ends), a
   * JSONL file, a backend (`'sqlite'`, `'sqlite:./memory.db'`, `'mongodb://...'`, `'chroma'`, `'redis'`, `'postgres'`),
   * `'learn'` (a file, and `learn: true`), settings such as `{ backend: 'sqlite', userId: 'ana', autoMemory: true }`,
   * or your own store with `search()` and `add()`. Default: none.
   */
  memory?: boolean | string | AgentMemoryConfig | AgentMemoryStore | MemoryProtocol;
  /**
   * Keeps a long conversation within the model's limit: `true`, `'sliding_window'` or `'truncate'` leave out the
   * oldest turns, `'summarize'` replaces them with a summary; or settings, or a `ContextManager`. Default: everything is sent.
   *
   * It starts at 80% of the limit and goes down to 60%. `getHistory()` and the saved chat keep everything. A summary
   * costs one more model call each time. Read what was recorded with `getContextManager()`.
   */
  context?: boolean | 'sliding_window' | 'truncate' | 'summarize' | (string & {}) | ContextManagerConfig | ContextManager;
  /** Answer a prompt that `start()` or `chat()` had before from memory. `stream()` always asks the model. Default: `false`. */
  cache?: boolean;
  /** Seconds that `cache` keeps an answer. Default: 3600. */
  cacheTTL?: number;
  /**
   * Learn from conversations: `true` or `'agentic'` stores what was learned, `'propose'` queues it for your review; or
   * settings, which need a `mode`. Kept under the agent's `name`, for each `userId` of `memory` on its own;
   * `scope: 'shared'` shares it between the users, and all of a `storePath` or database. Default: off.
   */
  learn?: boolean | 'agentic' | 'propose' | (string & {}) | Record<string, unknown>;

  // ---- What it knows and can do ----

  /**
   * Documents to answer from: files, folders, web addresses and texts, loaded on first use; a `Knowledge` or
   * `KnowledgeBase`, or any object with `search(query)`. Default: none.
   *
   * The agent searches the whole store. To keep to one user, pass `{ search: (q) => kb.search(q, { userId }) }`.
   */
  knowledge?: AgentKnowledgeInput;
  /**
   * Let the agent search the web: `true` (Tavily with `TAVILY_API_KEY`, otherwise a search that needs no key), a name
   * (`'tavily'`, `'exa'`, `'perplexity'`, `'parallel'`, `'brave'`, `'duckduckgo'`, `'searxng'`) or `{ provider, ...settings }`. Default: off.
   */
  web?: boolean | WebSearchName | (string & {}) | AgentWebConfig;
  /** Skills (`SKILL.md`) it may read when it needs them: names, folders, loaded skills, discovery options or a `SkillManager`. Default: none. */
  skills?: SkillsInput;
  /** Groups of built-in tools by name, such as `['web']`. An unknown name throws. Default: none. */
  toolsets?: string[];
  /** Agents, or `handoff({ agent })`, that this agent may pass the conversation to. Default: none. */
  handoffs?: (Agent | Handoff)[];
  /**
   * Plan first, then work. `start()` runs each step of the plan (at most `maxSteps`, 10) and writes one answer from
   * the results; `chat()` and `stream()` answer once, with the plan in the prompt. `true`, the name of a model that plans, or settings. Default: off.
   */
  planning?: boolean | string | PlanningAgentConfig;
  /** Let the model criticise and improve its answer: `true`, `'minimal'`, `'standard'`, `'thorough'` or `{ minIterations, maxIterations, llm, prompt }`. Default: off. */
  reflection?: boolean | 'minimal' | 'standard' | 'thorough' | (string & {}) | Record<string, unknown>;
  /** After a run, propose a reusable skill: `true` or `'inline'` before returning, `'background'` without waiting, or your own policy. Default: off. */
  selfImprove?: boolean | 'inline' | 'background' | (string & {}) | Record<string, unknown>;

  // ---- What it may do ----

  /**
   * Ask before each tool call: `true` asks on the terminal, or the backend given to `setApprovalBackend()`; an
   * `ApprovalManager` brings your own handler and rules. A refusal is told to the model. Default: off.
   *
   * Where nobody can be asked, `true` refuses every call.
   */
  approval?: boolean | ApprovalManager;
  /**
   * What a run does while a person decides about a tool, because of `approval`, `autonomy` or the `approval` of the tool:
   * `'wait'` asks and waits, and no answer is a no. `'suspend'` ends the run there, so that the program may stop, and it
   * goes on when there is an answer, minutes or weeks later. It needs `durable`, and nobody is asked: `start()` throws a
   * {@link RunSuspendedError}, or gives `reason: 'suspended'` with `returnOutcome`, with the open questions. The rules of
   * an `ApprovalManager` still decide by themselves, but not its handlers or a backend. An agent that is a tool or a
   * handoff of another one can wait too, when both have `'suspend'`. Default: `'wait'`.
   *
   * @example
   * const agent = new Agent({ name: 'Shop', tools: [pay], approval: true, durable: true, onApproval: 'suspend' });
   * const run = await agent.start(task, { returnOutcome: true });
   * if (run.reason === 'suspended') await askTheManager(run.runId, run.pendingApprovals);
   * // On Monday, in any process:
   * await agent.resolveApproval(runId, approval.id, { approved: true });
   * await agent.start(task, { resumeRunId: runId });
   */
  onApproval?: 'wait' | 'suspend';
  /**
   * How much it may do alone: `'suggest'` (or `true`) asks before every tool call, `'auto_edit'` lets reads and file
   * edits through, `'full_auto'` never asks. Default: off, and tools run without asking.
   *
   * With `'full_auto'`, or `mode: 'iterative'`, `start()` works over several turns until the task is done, like
   * {@link Agent.runAutonomous}; `chat()` and `stream()` stay one turn.
   */
  autonomy?: boolean | 'suggest' | 'auto_edit' | 'full_auto' | (string & {}) | Record<string, unknown>;
  /**
   * Checks on each answer: a function, the criteria as text (a model judges), a `Guardrail`, settings
   * `{ validator | llmValidator, maxRetries, onFail }`, or a list of those. Default: none.
   */
  guardrails?: AgentGuardrailInput;
  /**
   * How often an answer that `guardrails` rejected, or that does not fit its schema, goes back to the model with the
   * reason; then the run throws. Default: 3 with `guardrails`, else 0.
   */
  maxGuardrailRetries?: number;
  /**
   * Project instructions and output rules. On Node, `AGENTS.md`, `CLAUDE.md`, `.praisonai/rules/*.md` and the like
   * are added to the system prompt when the project has them. `false` leaves them out. Default: they are read.
   *
   * `{ files, charBudget, workspacePath }` says which files and how much of them; `{ instructionFiles: false }` or the
   * environment variable `PRAISONAI_INSTRUCTION_FILES=false` leaves them out as well. `true` also turns on the built-in
   * safety rules; a `Rule[]`, settings or a `RulesManager` bring your own. An answer that breaks a blocking rule throws.
   */
  rules?: boolean | Rule[] | (RulesManagerConfig & ProjectInstructionsConfig) | RulesManager;
  /** Where `executeCode()` runs code: `true` (a separate process), `'docker'`, `'e2b'`, `'daytona'`, `'modal'` or `{ sandboxType, timeout, ... }`. Default: `executeCode()` refuses. */
  sandbox?: boolean | 'docker' | 'e2b' | 'daytona' | 'modal' | (string & {}) | Record<string, unknown>;

  // ---- More about its prompt ----

  /** Who the agent is, such as `'Researcher'`. Added to the system prompt. Default: none. */
  role?: string;
  /** What the agent wants to reach. Added to the system prompt. Default: none. */
  goal?: string;
  /** Background of the agent. Added to the system prompt. Default: none. */
  backstory?: string;
  /** Your own wording around the prompts and the answer: `{ system, prompt, response, useSystemPrompt }`. Default: none. */
  templates?: Record<string, unknown>;

  // ---- How its tools run ----

  /** How each tool call runs: `{ timeout, retryPolicy, outputLimit, parallel, allowGlobalTools, ... }`, times in seconds. Default: no time limit, no second try. */
  toolConfig?: boolean | Record<string, unknown>;
  /**
   * For long tool lists: give the model a search tool instead of the definitions of MCP tools and of tools whose
   * name begins with `mcp_`. Other tools are always sent. `true`, `'auto'` (only when they are long) or settings. Default: off.
   */
  toolSearch?: boolean | string | Record<string, unknown>;
  /** Functions by tool name, for `tools` that are bare OpenAI definitions: each gets one object with the arguments. Default: none. */
  toolFunctions?: Record<string, Function>;

  // ---- Watching and steering a run ----

  /**
   * Your code at certain moments, such as `{ pre_tool_call: (call) => ... }`; also a list of `{ event, handler }` or a
   * `HooksManager`. A `pre_` handler that returns `null` blocks. {@link HookEvent} lists the events. Default: none.
   *
   * A handler that throws is skipped with a warning, unless it says otherwise:
   * `[{ event: 'pre_tool_call', handler, blockOnFailure: true }]`.
   */
  hooks?: AgentHooksInput;
  /** Take messages from outside while the agent works: `true`, or your own queue. Default: `false`. */
  messageSteering?: boolean | Record<string, unknown>;
  /**
   * Count this agent's runs, tool calls, requests and errors in `getTelemetry()`: names, times and token counts, never
   * prompts or answers. Default: only after `enableTelemetry()` or with `PRAISONAI_TELEMETRY_ENABLED=true`; `false` leaves it out even then.
   */
  telemetry?: boolean;
  /**
   * Send the agent's name, run id and session id with each model request, as the headers `X-Agent-Id`, `X-Run-Id` and
   * `X-Session-Id`, for a gateway of yours. Default: `false`. A model object of your own, other than one of the AI SDK, sends its own headers.
   */
  attribution?: boolean;

  // ---- Where it runs ----

  /**
   * What runs each turn: `true`, the id of a registered runtime, a runtime object, or `{ runtime, requiredCapabilities,
   * configOverrides }`. Not together with `backend` or `runOn`. Default: the built-in loop.
   */
  runtime?: boolean | string | Record<string, unknown> | AgentRuntimeProtocol | RuntimeConfig;
  /** Where the whole agent runs, model calls and tools included: a registered managed runtime, or its name. Default: here. */
  runOn?: string | ManagedBackendLike | Record<string, unknown>;
  /**
   * Where only the tools run: a registered place, or its name. The SDK's tools for commands, files and code work there;
   * your own need a command for it. Default: in this process.
   */
  toolsRunOn?: string | ToolPlaceLike | Record<string, unknown>;
  /** The managed runtime itself, as an object; `runOn` also takes a name. Default: none. */
  backend?: unknown;
}

/**
 * Options of one call, after the prompt: `agent.start('Hi', { temperature: 0.2, signal })`. `chat()`, `run()`,
 * `stream()` and `streamEvents()` take the same. An option that the Agent has too counts for this call only.
 */
export interface RunOptions {
  /** How freely the model words its answer: 0 is the most predictable. Default: the agent's, else none is sent and the model's own counts. */
  temperature?: number;
  /** Tools of this call, in place of the agent's. Default: the agent's. */
  tools?: AgentTools;
  /** Aborting it stops this call, with its model request. Default: the agent's `signal`. */
  signal?: AbortSignal;
  /**
   * What the answer has to be, or what this call prints. Default: text, printed as the agent's `output` says.
   * - a schema (zod, another Standard Schema or a JSON Schema): the call gives the checked value, e.g. `{ output: z.object({ age: z.number() }) }`.
   *   An answer that does not fit throws, unless `maxGuardrailRetries` of the Agent lets the model try again.
   * - a name such as `'silent'` or `'status'`, or a file name: the call prints or saves the text and gives it back.
   */
  output?: boolean | OutputName | (string & {});
  /** Ask for the answer piece by piece. With `false` a stream gives the whole answer at the end. Default: the agent's `stream`. */
  stream?: boolean;
  /** Pictures for this call: file paths, web addresses or data URIs. The conversation keeps only the text. Default: none. */
  attachments?: string[];
  /** Whether the model has to use a tool: `'auto'`, `'none'`, `'required'` or the name of one. Default: `'auto'`. */
  toolChoice?: 'auto' | 'none' | 'required' | (string & {});
  /** Asks for the same answer to the same prompt, on models that support it. Default: none. */
  seed?: number;
  /** JSON Schema that the answer has to fit; it is returned as JSON text. Default: the agent's `outputSchema`. */
  outputJson?: Record<string, any>;
  /** The same as a zod schema, or an object with `toJSONSchema()`. Default: the agent's `outputSchema`. */
  outputPydantic?: Record<string, any>;
  /** An earlier answer, put in the place of `{{previous}}` in the prompt. Default: none. */
  previousResult?: string;
  /** Do not look in `knowledge` and `memory` for this call. Default: `false`. */
  skipRetrieval?: boolean;
  /** Has no effect: `knowledge` and `memory` are always searched when the agent has them. For calls ported from Python. */
  forceRetrieval?: boolean;
  /** Read the answer in one piece, as some reasoning models need. Wins over `stream`. Default: `false`. */
  reasoningSteps?: boolean;
  /** Name of the task, for hooks and `getTaskContext()`. Default: none. */
  taskName?: string;
  /** Description of the task, for hooks and `getTaskContext()`. Default: none. */
  taskDescription?: string;
  /** Id of the task, for hooks and `getTaskContext()`. Default: none. */
  taskId?: string;
  /**
   * Go on with a `durable` run that was cut off, for example by a crash, instead of starting a new one. The prompt has to
   * be the one of that run. A tool that had finished does not run again. One that was at work runs again only when it is
   * a `tool({ restartSafe: true })`, or says nothing and its name begins with `get`, `read`, `list` or `search` and has no
   * word such as `update`; else the model is told that it may have done its work.
   *
   * The journal has this run only. The turns before it come from the `sessionId`, also with a `db`: without it the model
   * answers a second turn as if it were the first. Pictures are not in the journal either: a run that had some is only
   * resumed with as many `attachments`. Give the other options of the call again, such as `tools` and `output`.
   * `maxBudget` counts from zero. A run that was cancelled or ran out of time has ended and cannot go on. Do not go on with
   * a run that a Python program is still working on: Python does not see that it is taken. Turns `durable` on for this call.
   * A run that ended at an approval, with `onApproval: 'suspend'`, goes on in the same way. Default: none.
   *
   * @example
   * const journal = new RunJournal();
   * for (const id of await journal.interruptedRuns()) {
   *   const run = await journal.runMeta(id);
   *   // An error that stays would cost money at every start.
   *   if (run?.agent !== agent.name || run.attempts >= 3) continue;
   *   try {
   *     await agent.start(run.task, { resumeRunId: id });
   *   } catch (error) {
   *     console.error(id, error); // the next one has its turn
   *   }
   * }
   */
  resumeRunId?: string;
  /** Settings for the managed runtime of `runOn` or `backend`. Default: none; without one nothing reads it. */
  config?: Record<string, unknown>;
  /** `true` gives a `RunOutcome` in place of the answer. For `run()`, `start()` and `chat()`: see {@link AgentRunOptions}. */
  returnOutcome?: false;
}

/** {@link RunOptions}, and what `run()`, `start()` and `chat()` take as well. */
export interface AgentRunOptions extends Omit<RunOptions, 'returnOutcome'> {
  /**
   * Give a {@link RunOutcome}, which says how the run ended and what it did, instead of the answer. A run that
   * fails, runs out of time or is cancelled does not throw then. Default: `false`.
   */
  returnOutcome?: boolean;
}

/**
 * `TOptions` of a call that asks for the {@link RunOutcome}. `TYes` is `true`. The methods of Agent leave
 * it, and the kind of JSON Schema, open: so a subclass whose `start()` takes {@link RunOptions} compiles.
 */
export type WithOutcome<TOptions, TYes extends true = true> = Omit<TOptions, 'returnOutcome'> & { returnOutcome: TYes };

/** The earlier name of {@link AgentOptions}. */
export type SimpleAgentConfig = AgentOptions;
/** An earlier name of {@link RunOptions}. */
export type AgentChatOptions = RunOptions;
/** An earlier name of {@link RunOptions}. */
export type AgentStreamOptions = RunOptions;

/** {@link RunOptions}, and what only `chat()` takes. */
export interface AgentChatCallOptions extends RunOptions {
  /**
   * Return `null` when the turn fails, as Python does, instead of throwing. The error is still logged. Default: `false`.
   *
   * A cancelled run, a `ToolExecutionError` and a `BudgetExceededError` are thrown all the same.
   */
  errorsAsNull?: boolean;
}

/** A store for {@link AgentOptions.memory}. `Memory` and `FileMemory` are two. */
export interface AgentMemoryStore extends MemoryStoreLike {}

/**
 * A check for {@link AgentOptions.guardrails}. It returns a GuardrailResult, a boolean, or `[ok, value]`, where
 * `value` is the new answer, or the reason when it is not ok.
 */
export type AgentGuardrailFunction = (
  content: string,
  context?: GuardrailContext
) => GuardrailResult | boolean | [boolean, unknown] | Promise<GuardrailResult | boolean | [boolean, unknown]>;

export type AgentGuardrailEntry = string | AgentGuardrailFunction | Guardrail | GuardrailConfig | GuardrailSettings<AgentGuardrailFunction>;
export type AgentGuardrailInput = boolean | AgentGuardrailEntry | AgentGuardrailEntry[];

/** What {@link AgentOptions.hooks} takes. */
export type AgentHooksInput =
  | HooksManager
  | Array<{ event: HookEvent | PythonHookEvent; handler: HookHandler } & HookOptions>
  | Partial<Record<HookEvent | PythonHookEvent, HookHandler | HookHandler[]>>
  | HooksConfig;

/** Settings of {@link AgentOptions.web}: `provider`, and that provider's own options. */
export interface AgentWebConfig {
  /** Default: `'auto'`, Tavily when `TAVILY_API_KEY` is set. */
  provider?: WebSearchName | (string & {});
  /** Another name of `provider`, as in Python. */
  searchProvider?: string;
  /** `false` leaves the search tool out. Default: `true`. */
  search?: boolean;
  [option: string]: unknown;
}

/** Settings of {@link AgentOptions.retry}. Delays are in seconds and double with each try. */
export interface AgentRetryConfig {
  /** Tries after the first. Default: 3. */
  maxRetries?: number;
  /** Pause before the second try. Default: 5. */
  baseDelay?: number;
  /** Longest pause. Default: 120. */
  maxDelay?: number;
  /** Random part of each pause, from 0 to 1. Default: 0.5. */
  jitterRatio?: number;
  /**
   * Whether to try again after this error. Default: 408, 409, 429, 5xx, lost connections and
   * answers that broke off, unless the account is out of credit. An answer that was shown in part is never asked for again.
   */
  shouldRetry?: (error: unknown) => boolean;
}
