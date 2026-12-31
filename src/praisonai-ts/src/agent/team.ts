import { isSchemaObject, looksLikeJsonSchema } from '../schema/to-json-schema';
import { Logger } from '../utils/logger';
import { getEnv } from '../llm/openaiClientOptions';
import { notYetHonoured, unhonouredFor } from '../utils/parity-notice';
// Type-only on purpose: every use of `Agent` in this file is a type
// position, and the runtime class is reached through the dynamic
// `import('./simple')` in ./team-manager. A value import here would put
// the two modules back in a cycle, which is what hid the cost below.
import type { Agent, AgentChatOptions } from './simple';
import { supportsRunScope, withRunScope } from './run-scope';
import { traced } from '../trace/active';
import {
  abortableTimer, holdTasks, messageOf, settleAll, showsItsAnswer, startMember, tasksInUse, teamResultOf, withTeamResult,
  type TeamEvent, type TeamEventSource, type TeamResult, type TeamRun,
} from './team-run';
import { throwIfCancelled, untilAborted } from './cancelled';
import { linkAbortSignal } from '../utils/abort-link';
import { streamRun } from '../utils/event-stream';
import { Task, type TaskOutput } from './types';
import { resolveAutonomy } from './features/autonomy';
import { onTerminal } from './features/output';
import { resolvePlacement } from './features/placement';
import type { ContextItem, ContextManager } from '../context/manager';
import { followModel } from './features/conversation-window';
import type { Plan, TodoList } from '../planning';
import {
  assertTeamPlacement,
  resolveTeamContext,
  resolveTeamExecution,
  resolveTeamHooks,
  assertTeamProcess,
  taskAttemptLimit,
  type TeamCompletionChecker,
  type TeamContextInput,
  type TeamExecutionInput,
  type TeamExecutionSettings,
  type TeamHooksInput,
  type TeamTaskCompleteHook,
  type TeamTaskRef,
  type TeamTaskStartHook,
  type TeamTaskStatus,
} from './team-options';
import { createTeamMemory, type TeamMemory, type TeamMemoryInput, type TeamMemoryStore } from './team-memory';
import type { ManagerTaskView } from './team-manager';
import { coordinatorModel } from './team-model';
import type { AgentModelInput } from './features/model-input';
import type { TeamBudget } from './features/team-budget';
import { setHidden } from '../utils/hidden';
import type { EndedTask, Step } from './team-durable';
import { isOnNode, loadNodeOnly } from './features/node-only';
import { TeamState } from './team-state';
import {
  approveTeamPlan,
  createTeamPlan,
  planTasks,
  recordPlanProgress,
  resolveTeamPlanning,
  todoListFromPlan,
  type TeamPlanningInput,
  type TeamPlanningSettings,
} from './team-planning';
import {
  declaresRouting,
  decisionFrom,
  dependenciesFailed,
  indexByName,
  linkEntries,
  nextIndexOf,
  planRunSteps,
  runOrder,
  startIndexOf,
  type RunnerEntry,
} from './team-runner';
import { TeamTaskList, agentsOfTasks, chosenInput, type AgentTeamTaskInput, type PreparedTask, type TaskClass } from './team-tasks';
import { cacheKey } from './engine/task-features';
import { renderValidationFeedback, type PreviousOutput } from './engine/task-context';
import { checkTaskOutput, judgeOf, needsCheck } from './engine/task-guardrail';
import { sendsBack } from './engine/task-routing';
import { checkedTaskOutput } from './engine/task-output';

/**
 * How an AgentTeam runs its tasks. `workflow` follows the routes the tasks name
 * (`nextTasks`, `condition`, `when`), and runs like `sequential` when they name none;
 * `hierarchical` puts a manager agent on `managerLlm` in charge of choosing
 * which task runs next and on which member (see {@link AgentTeamConfig.managerLlm}).
 */
export type AgentTeamProcess = 'sequential' | 'parallel' | 'workflow' | 'hierarchical';

/**
 * Options this surface accepts for Python parity but does not yet act on are
 * listed in `utils/parity-notice.ts`. These are the ones this file DOES act on,
 * and are filtered out of the notice loop below. The ledger is shared with the
 * other surfaces, so it is the coordinator that deletes these entries; until
 * then this set keeps the constructor from warning about behaviour that exists.
 */
const HONOURED_HERE: ReadonlySet<string> = new Set([
  // Honoured: propagated to members that declared none of their own.
  'autonomy',
  // Honoured: one shared place is handed to every member (see below).
  'toolsRunOn',
  'memory', 'context', 'hooks', 'planning', 'execution', 'runOn', 'managerLlm',
]);

/**
 * Why each still-unhonoured team option is unhonoured, so the warning says what
 * to do instead of only that something was ignored.
 *
 * The first six are unwired at the team level in Python too -- its constructor
 * logs "AgentTeam received [...] but does not yet apply them at the team level;
 * pass these to individual Agent(...) instances instead" -- so honouring them
 * here would diverge from the reference implementation rather than match it.
 */
const TEAM_OPTION_NOTES: Readonly<Record<string, string>> = {
  knowledge: 'Python does not apply it at the team level either; pass knowledge to individual Agent(...) instances.',
  guardrails: 'Python does not apply it at the team level either; pass guardrails to individual Agent(...) instances.',
  web: 'Python does not apply it at the team level either; pass web to individual Agent(...) instances.',
  reflection: 'Python does not apply it at the team level either; pass reflection to individual Agent(...) instances.',
  caching: 'Python does not apply it at the team level either; pass caching to individual Agent(...) instances.',
  learn: 'Python does not apply it at the team level either; pass learn to individual Agent(...) instances.',
};

/**
 * Configuration for multi-agent orchestration
 */
export interface AgentTeamConfig {
  agents: Agent[];
  /**
   * Prompts to run, one per agent, or Task objects: a Task's `description` is
   * the prompt, its `expected_output` is appended, and its `agent` (when set)
   * runs it. A plain object with the same fields works too. Python parity: tasks.
   */
  tasks?: AgentTeamTaskInput[];
  /** Print the results of the tasks. Default: on a terminal only. `false` hides warnings too. */
  verbose?: boolean;
  pretty?: boolean;
  /** Python parity: process (default "sequential"). */
  process?: AgentTeamProcess;
  /**
   * Python parity: manager_llm. Model for the hierarchical manager: with
   * `process: 'hierarchical'` a Manager agent on this model decides which task
   * runs next and which member runs it. Defaults to `OPENAI_MODEL_NAME`, then
   * `gpt-6-luna`, or to the first member's model when no member can use that one.
   * The manager signs in as the members of the same provider do; give it its own
   * access with `{ model, apiKey, baseURL }` or a model object.
   */
  managerLlm?: AgentModelInput;
  /** Python parity: manager_model. Another name for `managerLlm`; give only one. */
  managerModel?: AgentModelInput;
  /** Python parity: name (Optional[str]). */
  name?: string;
  /**
   * Python parity: variables (Optional[Dict[str, Any]]). `{{key}}`
   * placeholders in task prompts are replaced with these values.
   */
  variables?: Record<string, unknown>;
  /** Python parity: llm (Optional[str]). Default model for agents constructed without one. */
  llm?: string;
  /** Python parity: model (Optional[str]). Alias of `llm`; wins when both are given. */
  model?: string;
  /**
   * Python parity: memory (Optional[Any], default false). One shared memory for
   * the whole team: what it recalls is appended to each task's prompt, and each
   * task's result is written back. `true` uses an in-process store; pass a
   * MemoryConfig, a `.json`/`.jsonl` path, or your own store.
   */
  memory?: TeamMemoryInput;
  /**
   * Python parity: planning (Optional[Any], default false). Plan first: the
   * task descriptions become one request, a planner turns it into steps, and
   * the steps are what run, in order. `true` uses gpt-6-luna; a string names the
   * planner's model. The planner signs in as the members do (see `managerLlm`).
   * On a terminal it asks before it runs the plan, unless `autoApprove` is set.
   */
  planning?: TeamPlanningInput;
  /**
   * Python parity: context (Optional[Any], default false). One shared
   * ContextManager for the run: every task's prompt and result is recorded on
   * it, and each task is handed the accumulated context of all the tasks before
   * it rather than only the previous result. It holds as much as the smallest
   * context window of the members' models, or `{ maxTokens }`.
   */
  context?: TeamContextInput;
  /**
   * Python parity: output (Optional[Any]). Output preset: "silent" hides the
   * per-task result printing, "verbose" forces it.
   */
  output?: unknown;
  /**
   * Python parity: execution (Optional[Any]). Iteration and retry limits, as a
   * preset ("fast" | "balanced" | "thorough" | "unlimited"), an object
   * (`{ maxIter, maxRetries }`) or `[preset, overrides]`. `maxBudget`, in USD,
   * stops the whole team at a cost (see {@link TeamExecutionSettings.maxBudget}).
   */
  execution?: TeamExecutionInput;
  /**
   * Python parity: hooks (Optional[Any]). Team lifecycle callbacks:
   * `onTaskStart`, `onTaskComplete` and `completionChecker` (returning false
   * from the checker retries the task).
   */
  hooks?: TeamHooksInput;
  /** Python parity: autonomy (Optional[Any]). */
  autonomy?: unknown;
  /**
   * Write each step of a run to a file before it is acted on, so that `resumeRunId` can go on with it after a crash: the
   * turns of the agents as with `durable` on an Agent, which they need not have themselves, and what each task gave. It is
   * one run in the {@link RunJournal}, which holds prompts, tool arguments and results as they are until
   * `new RunJournal().deleteEndedRuns()` removes them. `team.lastDurableRunId` is its id. Give the team a `name`, by which a
   * new process knows its runs, and with `hierarchical` or `planning` also each agent. Works with every `process`. Not with
   * agents that have `backend`, `runOn` or `runtime`. Needs Node.js. Default: `false`.
   */
  durable?: boolean;
  /** The file of `durable`. That of the agents is not used. Default: `~/.praisonai/runs/journal.db`. */
  journalPath?: string;
  /** Python parity: knowledge (Optional[Any]). */
  knowledge?: unknown;
  /** Python parity: guardrails (Optional[Any]). */
  guardrails?: unknown;
  /** Python parity: web (Optional[Any]). */
  web?: unknown;
  /** Python parity: reflection (Optional[Any]). */
  reflection?: unknown;
  /** Python parity: caching (Optional[Any]). */
  caching?: unknown;
  /** Python parity: learn (Optional[Any]). */
  learn?: unknown;
  /** Python parity: tools_run_on (Optional[Any]). */
  toolsRunOn?: unknown;
  /**
   * Python parity: run_on (Optional[Any]). Refused on a team: `runOn` hands one
   * agent's whole loop to a managed runtime, and a team orchestrates several
   * agents locally. Passing it throws, as it does in Python.
   */
  runOn?: unknown;
}

/** Options of one run, however its results are read. */
export interface AgentTeamRunOptions {
  /** Python parity: output. Output preset for this run: "silent" | "verbose" | "normal". */
  output?: unknown;
  /**
   * Cancels the run: every agent and tool at work is told to stop, no further
   * task starts, and the run ends at once with an `AbortError` (`code: 'CANCELLED'`).
   */
  signal?: AbortSignal;
  /**
   * Run every task again, also one whose `Task` object already has an answer. A
   * new team otherwise keeps that answer and does not ask the model.
   *
   * Set it when `Task` objects are shared, such as by the requests of a server. A
   * run that starts while another one uses the same Tasks works on copies, so
   * neither reads the other's answers: use what `start()` returns, as the Task
   * objects show the first of the runs.
   */
  rerun?: boolean;
  /**
   * Go on with a `durable` run that was cut off, for example by a crash, instead of starting a new one. The input has to
   * be the one of that run, and the team made with the same tasks. A task that had ended does not run again, and its
   * callbacks are not called again. One that was at work goes on inside its agent, where a tool that had finished does not
   * run again, as with `resumeRunId` of an Agent; its start hooks are called again, and so are those at its end when they
   * had not all returned. A `handler` that was at work runs again, and is told so by `context.resumed`. The values of
   * `setState()` are there again. A run that ended with a failed task has ended. Turns `durable` on for this call. Default: none.
   *
   * @example
   * const journal = new RunJournal();
   * for (const id of await journal.interruptedRuns()) {
   *   const { agent: name, task } = (await journal.runMeta(id))!;
   *   if (name === team.name) await team.start(task, { resumeRunId: id }).catch(console.error);
   * }
   */
  resumeRunId?: string;
}

/**
 * Options for {@link AgentTeam.start}. With `returnDict` unset (or false) the
 * results come back as an ordered array; pass {@link AgentTeamStartDictOptions}
 * (`returnDict: true`) for a map keyed by task name.
 */
export interface AgentTeamStartOptions extends AgentTeamRunOptions {
  /**
   * Python parity: return_dict (default false). `true` (see
   * {@link AgentTeamStartDictOptions}) returns the results as a map keyed by
   * task name (a Task's `name`, else `task_<n>`) instead of an ordered array.
   */
  returnDict?: false;
  /** `true` (see {@link AgentTeamStartResultOptions}) returns a {@link TeamResult} instead of the answers alone. */
  returnResult?: false;
}

/** {@link AgentTeam.start} options selecting the map-shaped result (Python `return_dict=True`). */
export interface AgentTeamStartDictOptions extends AgentTeamRunOptions {
  returnDict: true;
  returnResult?: false;
}

/** {@link AgentTeam.start} options selecting the {@link TeamResult}. */
export interface AgentTeamStartResultOptions extends AgentTeamRunOptions {
  /**
   * Return how every task ended (status, answer, error) instead of the answers
   * alone. A run that fails or is cancelled then returns too, instead of
   * throwing: see `status` and `error` on the result.
   */
  returnResult: true;
  returnDict?: false;
}

/** Options for {@link AgentTeam.streamEvents}. */
export type AgentTeamStreamOptions = AgentTeamRunOptions;

/** Either form of {@link AgentTeam.start} options. */
export type AgentTeamStartOptionsInput = AgentTeamStartOptions | AgentTeamStartDictOptions | AgentTeamStartResultOptions;

/** A team without `agents`: its members are the agents its tasks name. */
type TaskOnlyTeamConfig = Omit<AgentTeamConfig, 'agents'> & { agents?: undefined };

/**
 * @deprecated Use AgentTeamConfig instead. This is a silent alias for backward compatibility.
 */
export type PraisonAIAgentsConfig = AgentTeamConfig;

/**
 * @deprecated Use AgentTeamConfig instead. This is a silent alias for backward compatibility.
 */
export type AgentsConfig = AgentTeamConfig;

/** A task normalised for execution. */
interface TeamTask extends RunnerEntry {
  name: string;
  prompt: string;
  agent?: Agent;
  /** Per-run options carried from a Task (tools, outputJson, outputPydantic). */
  options?: AgentChatOptions;
  /** Where this task is in its lifecycle. Tracked here so a plain-string task has one too. */
  status: TeamTaskStatus;
  /** The last answer this task produced. */
  result?: string;
  /** That answer as the task's schema gives it. */
  value?: unknown;
  /** Why it failed. */
  error?: string;
  /** The answer that the agent has printed itself. */
  shown?: string;
  /** Name of the agent that had it in this run. */
  ranOn?: string;
  /** The agent a hierarchical manager delegated this task to, overriding the default. */
  assignedAgent?: Agent;
  /** Why a workflow sent this task back; told to the model once. */
  sentBack?: string;
  /** The variables it published in its latest turn, for `durable`. */
  published?: Record<string, unknown>;
}

const NOT_ACCEPTED = 'The answer did not pass the completion check.';

/** True when `value` is an Agent-shaped object, i.e. something a task can run on. */
function isAgentLike(value: unknown): value is Agent {
  return !!value && typeof (value as Agent).start === 'function';
}

/** What works for a `durable` team has to write down what it does. */
function assertDurableMember(agent: Agent): void {
  if (!supportsRunScope(agent)) {
    throw new TypeError(`durable does not work with ${JSON.stringify(agent.name ?? 'a member')}: it is not an Agent, so what it does cannot be written down. Call it in the \`handler\` of a task.`);
  }
  agent['checkDurable']();
  if (agent.onApproval === 'suspend') {
    throw new TypeError(`onApproval: 'suspend' of the agent ${JSON.stringify(agent.name)} does not work inside a durable AgentTeam, whose run cannot wait for a person.`);
  }
}

/** Whether a task that this one depends on has failed, and it did not opt into running without it. */
const isHeldBack = (entry: TeamTask): boolean => dependenciesFailed(entry) && !entry.task?.continuesOnDependencyFailure();

/** The raw text of a Task's stored result, in either of the shapes it can take. */
function rawOfResult(result: TaskOutput | string | null | undefined): string | undefined {
  if (result === null || result === undefined) return undefined;
  return typeof result === 'string' ? result : result.raw;
}

/** Resolve an output preset to "print results?" (undefined = keep the team default). */
function resolveOutputPreset(output: unknown, surface: string): boolean | undefined {
  if (output === undefined || output === null) return undefined;
  if (output === 'silent') return false;
  if (output === 'verbose') return true;
  if (output === 'normal') return undefined;
  notYetHonoured(surface, 'output', `Preset ${JSON.stringify(output)} is not recognised (silent | verbose | normal).`);
  return undefined;
}

/**
 * Multi-agent orchestration class
 * 
 * @example Simple array syntax
 * ```typescript
 * import { Agent, Agents } from 'praisonai';
 * 
 * const researcher = new Agent({ instructions: "Research the topic" });
 * const writer = new Agent({ instructions: "Write based on research" });
 * 
 * const agents = new Agents([researcher, writer]);
 * await agents.start();
 * ```
 * 
 * @example Config object syntax
 * ```typescript
 * const agents = new Agents({
 *   agents: [researcher, writer],
 *   process: 'parallel'
 * });
 * ```
 */
export class AgentTeam extends TeamState {
  private agents: Agent[];
  private tasks: TeamTask[];
  /** Turns the given tasks into Tasks and knows which Tasks they refer to. */
  private readonly taskList: TeamTaskList;
  private verbose: boolean;
  /** Whether results are printed; `verbose` is also true for a team that only shows warnings. */
  private prints: boolean;
  private pretty: boolean;
  private process: AgentTeamProcess;
  /** Python parity: name (Optional[str]). */
  readonly name?: string;
  /** Python parity: variables (Optional[Dict[str, Any]]). */
  readonly variables?: Record<string, unknown>;
  /** Python parity: manager_llm, as supplied. */
  readonly managerLlm?: AgentModelInput;
  /** Python parity: llm / model. The default model applied to member agents. */
  readonly llm?: string;
  /** Python parity: memory (default false). */
  readonly memory: unknown;
  /** Python parity: planning (default false). */
  readonly planning: unknown;
  /** Python parity: context (default false). */
  readonly context: unknown;
  /** Python parity: output. */
  readonly output?: unknown;
  /** Python parity: execution. */
  readonly execution?: unknown;
  /** Python parity: hooks. */
  readonly hooks?: unknown;
  /** Python parity: autonomy. */
  readonly autonomy?: unknown;
  /** Python parity: knowledge. */
  readonly knowledge?: unknown;
  /** Python parity: guardrails. */
  readonly guardrails?: unknown;
  /** Python parity: web. */
  readonly web?: unknown;
  /** Python parity: reflection. */
  readonly reflection?: unknown;
  /** Python parity: caching. */
  readonly caching?: unknown;
  /** Python parity: learn. */
  readonly learn?: unknown;
  /** Python parity: tools_run_on. */
  readonly toolsRunOn?: unknown;
  /** The one place every member's tools share, when the team set toolsRunOn. */
  private _sharedToolPlace?: unknown;
  /** Python parity: run_on. Always undefined: a team refuses the option (see the config docs). */
  readonly runOn?: unknown;

  /** Python parity: max_iter. Bounds the rounds of a hierarchical manager and the cycles of a workflow. */
  readonly maxIter: number;
  /** Python parity: max_retries. Attempts per task before it is left failed (0 still means one). */
  readonly maxRetries: number;
  /** Python parity: on_task_start. Fired before each task runs. */
  onTaskStart?: TeamTaskStartHook;
  /** Python parity: on_task_complete. Fired after each task completes. */
  onTaskComplete?: TeamTaskCompleteHook;
  /** Python parity: completion_checker. Returning false retries the task. */
  completionChecker: TeamCompletionChecker;
  /** Python parity: user_id (default "praison"). */
  readonly userId: string;
  /** Python parity: shared_memory. The team's shared memory, when `memory` is on. */
  readonly sharedMemory?: TeamMemory;
  /** Python parity: context_manager. The shared context, when `context` is on. */
  readonly contextManager?: ContextManager;
  /** Python parity: planning_llm. */
  readonly planningLlm: AgentModelInput;
  /** Python parity: auto_approve_plan. */
  readonly autoApprovePlan: boolean;

  /**
   * Variables published by a task `handler` during the run (Python
   * `StepResult.variables`). They join the team's own for `{{placeholder}}`
   * substitution and for evaluating a later task's `when` condition.
   */
  private runVariables: Record<string, unknown> = {};
  /** Set when a handler returned `stopWorkflow`: the run ends after that task. */
  private stopRequested = false;
  /** `execution` as resolved, when it limits what a run may cost. */
  private readonly _limited?: TeamExecutionSettings;
  /** The task whose rejected answer ended the run; only tasks that depend on it are still looked at. */
  private failedStop?: TeamTask;
  /** True once a run has finished, so the next one starts its Tasks afresh. */
  private _hasRun = false;
  /**
   * Runs under way: a cancelled run counts until everything it started has
   * stopped. A run that starts meanwhile gets {@link forOverlappingRun}.
   */
  private _active = 0;
  /** The run under way. */
  private _run: TeamRun<TeamTask> = { tasks: [] };
  /** The tasks as given; `tasks` holds the plan's steps while a planned run lasts. */
  private givenTasks: TeamTask[];
  /** Set for an overlapping run, whose tasks already refer to each other. */
  private _linked = false;
  /** The `content` the current run was started with, handed to task handlers. */
  private runContent?: string;

  /** Whether each run is written down, so that it can go on after a crash. */
  readonly durable: boolean;
  /** The file of `durable`. */
  readonly journalPath?: string;
  /** Shared by the copies that {@link forOverlappingRun} makes. */
  private readonly _durableRuns: { last?: string } = {};

  private readonly planningSettings: TeamPlanningSettings;
  /** Python parity: _current_plan. Set once a planning run has produced a plan. */
  private currentPlan?: Plan;
  /** Python parity: _todo_list. */
  private todoList?: TodoList;
  /**
   * How many assistant entries the shared context held when this run began, so
   * `inputSoFar` hands a task only what THIS run produced (Python resets
   * per-task state each run: `_reset_task_state_for_item`).
   */
  private contextRunOffset = 0;

  /**
   * Create a multi-agent orchestration
   * @param configOrAgents - Either an array of agents or a config object
   */
  constructor(configOrAgents: AgentTeamConfig | TaskOnlyTeamConfig | Agent[]) {
    super();
    // Support array syntax: new AgentTeam([a1, a2])
    const config: AgentTeamConfig | TaskOnlyTeamConfig = Array.isArray(configOrAgents)
      ? { agents: configOrAgents }
      : configOrAgents;

    // run_on names a place that cannot do the job asked of it. Refuse it here,
    // at the call site, rather than accepting it and orchestrating locally
    // anyway (Python: resolve_placement(..., supports_run_on=False)).
    assertTeamPlacement(config.runOn, config.toolsRunOn);

    if (!config.agents && !config.tasks) {
      throw new TypeError('AgentTeam needs `agents`, or `tasks` that name their agents.');
    }
    this.agents = config.agents ?? agentsOfTasks(config.tasks ?? []);
    this.taskList = new TeamTaskList(this.agents, () => Task as TaskClass);
    this.name = config.name;
    this.variables = config.variables;
    if (config.managerLlm !== undefined && config.managerModel !== undefined) {
      throw new TypeError('managerModel and managerLlm are the same option. Give only one.');
    }
    this.managerLlm = config.managerLlm ?? config.managerModel;
    this.verbose = config.verbose ?? getEnv('PRAISON_VERBOSE') !== 'false';
    this.pretty = config.pretty ?? getEnv('PRAISON_PRETTY') === 'true';
    this.process = config.process || 'sequential';
    assertTeamProcess(this.process);
    this.memory = config.memory ?? false;
    this.planning = config.planning ?? false;
    this.context = config.context ?? false;
    this.output = config.output;
    this.execution = config.execution;
    this.hooks = config.hooks;
    this.autonomy = config.autonomy;
    this.knowledge = config.knowledge;
    this.guardrails = config.guardrails;
    this.web = config.web;
    this.reflection = config.reflection;
    this.caching = config.caching;
    this.learn = config.learn;
    this.toolsRunOn = config.toolsRunOn;
    // Kept readable rather than removed: `team.runOn` is always undefined
    // because a team never hands its whole loop to a managed runtime.
    this.runOn = undefined;

    // execution -> iteration and retry limits.
    const execution = resolveTeamExecution(config.execution);
    this.maxIter = execution.maxIter;
    this.maxRetries = execution.maxRetries;
    if (execution.maxBudget) this._limited = execution;

    // hooks -> the three team lifecycle callbacks.
    const hooks = resolveTeamHooks(config.hooks);
    this.onTaskStart = hooks.onTaskStart;
    this.onTaskComplete = hooks.onTaskComplete;
    this.completionChecker = hooks.completionChecker ?? this.defaultCompletionChecker;

    // memory -> one shared store for the whole team.
    const memory = createTeamMemory(config.memory);
    this.sharedMemory = memory.memory;
    this.userId = memory.userId;

    // context -> one shared ContextManager for the whole run.
    this.contextManager = resolveTeamContext(config.context);

    // planning -> plan first, then run the plan's steps.
    this.planningSettings = resolveTeamPlanning(config.planning);
    this.planningLlm = this.planningSettings.llm;
    this.autoApprovePlan = this.planningSettings.autoApprove;
    // Model settings may hold an API key.
    if (typeof this.managerLlm === 'object') setHidden(this, { managerLlm: this.managerLlm });
    if (typeof this.planningLlm === 'object') {
      const { planning, planningLlm, planningSettings } = this;
      setHidden(this, { planning, planningLlm, planningSettings });
    }

    this.durable = config.durable ?? false;
    this.journalPath = config.journalPath;

    // Default model for member agents constructed without one (Python parity:
    // AgentTeam(llm=...) / AgentTeam(model=...); `model` wins).
    this.llm = config.model ?? config.llm;
    if (this.llm) {
      for (const agent of this.agents) agent.applyDefaultModel(this.llm);
    }

    // Output preset: "silent" / "verbose" override the verbose default.
    const printResults = resolveOutputPreset(config.output, 'AgentTeam');
    if (printResults !== undefined) this.verbose = printResults;
    const asked = printResults ?? config.verbose ?? (getEnv('PRAISON_VERBOSE') ? true : undefined);
    this.prints = this.verbose && (asked ?? onTerminal());

    // Python's AgentTeam propagates autonomy to members that have none of
    // their own. TypeScript Agents DO have autonomy (agent/features/autonomy.ts
    // -- levels, presets, approval integration), so the old note saying they
    // had none to propagate to was simply stale.
    if (config.autonomy !== undefined && config.autonomy !== null && config.autonomy !== false) {
      const shared = resolveAutonomy(config.autonomy as never);
      if (shared) {
        for (const agent of this.agents) {
          (agent as any).adoptAutonomy?.(shared);
        }
      }
    }

    // A team-wide `toolsRunOn` is ONE place shared by every member: the note
    // this replaces said it "needs one shared sandbox for the whole team", and
    // that is exactly what a single ToolPlace instance gives. Members that
    // declared their own toolsRunOn keep it.
    if (config.toolsRunOn !== undefined && config.toolsRunOn !== null && config.toolsRunOn !== false) {
      const shared = resolvePlacement({
        owner: 'AgentTeam',
        toolsRunOn: config.toolsRunOn,
      }).toolPlace;
      if (shared) {
        this._sharedToolPlace = shared;
        for (const agent of this.agents) {
          (agent as any).adoptToolPlace?.(shared);
        }
      }
    }

    // Accepted for signature parity but not yet honoured on the team surface.
    // The ledger in utils/parity-notice.ts is the single list; see it for why.
    const accepted: Array<[string, unknown]> = unhonouredFor('AgentTeam.__init__')
      .filter((name) => !HONOURED_HERE.has(name))
      .map((name) => [name, (config as unknown as Record<string, unknown>)[name]] as [string, unknown]);
    for (const [name, value] of accepted) {
      if (value !== undefined && value !== false && value !== null) {
        notYetHonoured('AgentTeam', name, TEAM_OPTION_NOTES[name]);
      }
    }

    // Auto-generate tasks if not provided. `loopOver` and `inputFile` fan a
    // template task out into one task per item or row BEFORE the run starts, so
    // batching, routing and the results array all see the expanded list
    // (Python: Process._create_loop_subtasks / Workflows._run_step_loop).
    this.tasks = config.tasks
      ? this.taskList.prepare(config.tasks, { ...(this.variables ?? {}) }).map((task, i) => this.normaliseTask(task, i))
      : this.generateTasks();
    this.givenTasks = this.tasks;
    if (this.durable) this.checkDurable();

    // The shared context starts from what the members are for, so a task that
    // reads it sees who is on the team as well as what they have produced.
    if (this.contextManager) {
      for (const agent of this.agents) {
        const instructions = agent.getInstructions();
        if (instructions) this.contextManager.addSystem(`${agent.name}: ${instructions}`);
      }
    }

    // Configure logging
    Logger.setVerbose(this.verbose);
    Logger.setPretty(this.pretty);
  }

  /** Id of the latest run in the journal, with `durable`. */
  get lastDurableRunId(): string | undefined {
    return this._durableRuns.last;
  }

  /** The team's shared memory store, when `memory` is on. Python parity: shared_memory. */
  getSharedMemory(): TeamMemoryStore | undefined {
    return this.sharedMemory?.getStore();
  }

  /** The shared ContextManager, when `context` is on. Python parity: context_manager. */
  getContextManager(): ContextManager | undefined {
    return this.contextManager;
  }

  /** The plan a planning run produced, if any. Python parity: _current_plan. */
  getPlan(): Plan | undefined {
    return this.currentPlan;
  }

  /** The todo list tracking that plan. Python parity: _todo_list. */
  getTodoList(): TodoList | undefined {
    return this.todoList;
  }

  /**
   * Python parity: `default_completion_checker`'s freeform branch -- an answer
   * with content in it finishes the task. Python additionally fails a task
   * closed when structured output was requested and not produced; that rule
   * belongs to Task.outputJson rather than to any team option, so it is left
   * to `hooks: { completionChecker }` here rather than changed underneath
   * existing callers.
   */
  private defaultCompletionChecker = (_task: TeamTaskRef, agentOutput: string): boolean =>
    agentOutput.trim().length > 0;

  /** Turn a prompt string or Task object into a TeamTask, applying `variables`. */
  private normaliseTask({ task, source }: PreparedTask, index: number): TeamTask {
    if (typeof task === 'string') {
      return { name: `task_${index + 1}`, prompt: this.substituteVariables(task), status: 'not started' };
    }
    // A Task's own `variables` are applied first -- they carry the bound
    // `loopVar` of a `loopOver` fan-out child -- and the team's afterwards.
    const described = Object.keys(task.variables ?? {}).length > 0
      ? task.renderDescription()
      : (task.description ?? '');
    let prompt = this.substituteVariables(described);
    if (task.expected_output) {
      prompt += `\n\nExpected output: ${this.substituteVariables(task.expected_output)}`;
    }
    const agent = task.agent && typeof (task.agent as Agent).start === 'function' ? (task.agent as Agent) : undefined;
    // A Task's tools and structured-output request travel with the run.
    const options: AgentChatOptions = {};
    if (Array.isArray(task.tools) && task.tools.length > 0) options.tools = task.tools;
    if (task.outputJson !== undefined && task.outputJson !== null) {
      if (looksLikeJsonSchema(task.outputJson) && !isSchemaObject(task.outputJson)) options.outputJson = task.outputJson;
      else options.outputPydantic = task.outputJson as Record<string, any>;
    }
    if (task.outputPydantic !== undefined && task.outputPydantic !== null) {
      options.outputPydantic = task.outputPydantic as Record<string, any>;
    }
    return {
      name: task.name || `task_${index + 1}`,
      prompt,
      agent,
      options: Object.keys(options).length > 0 ? options : undefined,
      task,
      source,
      status: 'not started',
    };
  }

  /** The hook's view of one task. */
  private refFor(entry: TeamTask, agent?: Agent): TeamTaskRef {
    return {
      name: entry.name,
      description: entry.task?.description ?? entry.prompt,
      status: entry.status,
      agent: agent?.name ?? entry.assignedAgent?.name ?? entry.agent?.name,
      task: entry.task,
    };
  }

  /**
   * Run one task on `agent`, keeping the originating Task's status and
   * callbacks in step.
   *
   * Python parity: `run_task` -- the on_task_start hook, the retry loop bounded
   * by `max_retries` and driven by `completion_checker`, the shared-memory
   * context and write-back, and the on_task_complete hook.
   *
   * This is also where the per-task half of the execution engine
   * (`agent/engine/`) is applied, in the order Python applies it: the `rerun`
   * gate and the dependency-failure gate before anything runs, then the task's
   * own start hook, its `handler` in place of the model, its memory and
   * knowledge folded into the prompt, its `images` carried on the call, its
   * cache consulted around the call, the engine's TaskOutput built from the
   * answer, and its memory written back.
   */
  private async runTask(entry: TeamTask, agent: Agent | undefined, prompt: string, previousResult?: string, step?: Step): Promise<string> {
    const index = this.tasks.indexOf(entry);
    const task = entry.task;
    const { _run: run } = this;
    const source = this.sourceOf(entry);
    // Only a task with a `handler` can get here without an agent.
    const agentName = agent?.name ?? 'Agent';

    // A string task that a restored session had finished.
    if (!task && entry.status === 'completed') return entry.result ?? '';

    // `rerun`: a task that already completed is not executed again unless it
    // asked to be (engine `needsRun`; Python TaskExecutionConfig.rerun).
    if (task && !task.needsRun()) {
      entry.status = 'completed';
      entry.result = entry.result ?? rawOfResult(task.result) ?? '';
      entry.value = typeof task.result === 'object' ? task.result?.value : undefined;
      await Logger.debug(`Task ${entry.name}: already completed and rerun is off; skipping.`);
      return entry.result;
    }

    // `skipOnFailure` / `onError`: a task whose dependency failed is failed with
    // it unless it opted into running degraded
    // (Python `Agents._should_continue_on_dep_failure`).
    if (task && isHeldBack(entry)) {
      entry.status = 'failed';
      entry.result = '';
      entry.error = 'Not run: a task it depends on failed.';
      task.markFailed();
      await Logger.debug(`Task ${entry.name}: a dependency failed and it did not opt into continuing; skipping.`);
      return '';
    }

    task?.markStarted();
    entry.status = 'in progress';
    entry.value = undefined;
    entry.error = undefined;
    run.emit?.({ type: 'task_start', ...source });

    if (this.onTaskStart) {
      try {
        await this.onTaskStart(this.refFor(entry, agent), index);
      } catch (error) {
        await Logger.error(`Error in onTaskStart callback: ${(error as Error)?.message ?? String(error)}`);
      }
    }
    // `hooks`: the task's own onTaskStart fires after the team's.
    if (task) await task.notifyStart(index < 0 ? 0 : index);

    // `shouldRun`: a task that says no is done with an empty result. A check
    // that throws does not stop the task (Python `_task_should_skip`).
    if (task?.shouldRun) {
      const wanted = await task.shouldExecute().catch(async (error) => {
        await Logger.error(`Task ${entry.name}: shouldRun failed: ${(error as Error)?.message ?? String(error)}`);
        return true;
      });
      if (!wanted) {
        entry.status = 'completed';
        entry.result = '';
        task.markCompleted({ description: task.description, raw: '', agent: agentName, outputFormat: 'RAW' });
        await Logger.debug(`Task ${entry.name}: skipped by shouldRun.`);
        return '';
      }
    }

    // `handler`: the task's own function runs INSTEAD of the model, and its
    // return value is the task's result (Python `Workflows._run_step`).
    // `undefined` when it failed.
    const runHandler = async (handledTask: Task): Promise<string | undefined> => {
      const resumed = await step?.handlerBegins();
      const outcome = await untilAborted(handledTask.runHandler({
        input: this.runContent,
        previousResult,
        currentStep: entry.name,
        variables: { ...this.variables, ...this.runVariables },
        task: handledTask,
        signal: run.signal,
        ...(resumed && { resumed: true as const }),
      }), run.signal);
      throwIfCancelled(run.signal);
      if (outcome?.variables) this.publish(entry, outcome.variables);
      if (outcome?.stop) this.stopRequested = true;
      if (!outcome?.success) {
        entry.error = outcome?.error ?? 'unknown error';
        await Logger.error(`Task ${entry.name}: handler failed: ${entry.error}`);
        return undefined;
      }
      return outcome.output ?? '';
    };

    // `memory` / `knowledge`: what the task itself recalls and knows is folded
    // into the prompt (Python `_prepare_task_prompt`'s memory branch).
    let finalPrompt = prompt;
    if (task) {
      const recalled = await task.memoryContext(prompt);
      if (recalled) finalPrompt = `${finalPrompt}\n\n${recalled}`;
      const known = await task.knowledgeContext(prompt);
      if (known) finalPrompt = `${finalPrompt}\n\n${known}`;
    }
    // Shared memory is context, not history: what it recalls is appended to the
    // prompt exactly as Python appends it, as bare bullet lines.
    if (this.sharedMemory) {
      const recalled = await this.sharedMemory.recall(prompt);
      if (recalled) finalPrompt = `${finalPrompt}\n\n${recalled}`;
    }

    // `images`: the model call carries the pictures alongside the text, as the
    // OpenAI multimodal content list (Python `get_multimodal_message`).
    let options = entry.options;
    if (task && task.images.length > 0) {
      options = { ...(options ?? {}), attachments: [...task.images] };
    }

    // `caching`: a repeat of the same agent + prompt is answered from the task's
    // own cache instead of the model.
    const key = task?.cache ? cacheKey(agentName, finalPrompt) : undefined;

    let result = '';
    let output: TaskOutput | undefined;
    let completed = false;
    let rejection: string | undefined;
    const cached = key && task?.cache ? task.cache.get(key) : undefined;
    const passes = (raw: string): boolean => this.completionChecker(this.refFor(entry, agent), raw);

    // A task is not a turn of the member's own conversation: it reads what
    // the member already knows but must not reach the next task or run.
    const scoped = supportsRunScope(agent) ? withRunScope(options, {}) : options;
    const attempts = taskAttemptLimit(task, this.execution, this.maxRetries);
    let tried = 0;
    const reject = (reason: string, answer: string): void => {
      rejection = reason;
      if (!task) return;
      task.validationFeedback = { validation_response: reason, validated_task: task.name || task.description, rejected_output: answer };
      task.recordRetry();
    };
    // The one that a `durable` run was cut off in.
    const first = Math.min(step?.now?.attempt ?? 0, attempts - 1);
    if (task && step?.now) task.retryCount = step.now.retries;
    for (let attempt = first; attempt < attempts; attempt++) {
      throwIfCancelled(run.signal);
      if (attempt > first) {
        run.emit?.({ type: 'task_retry', attempt: attempt + 1, reason: rejection ?? NOT_ACCEPTED, ...source });
      }
      // A cached answer is served once: giving it to a retry would make the
      // retry pointless.
      const fromCache = !task?.handler && attempt === 0 && cached !== undefined;
      if (task?.handler) {
        const handled = await runHandler(task);
        if (handled === undefined) {
          entry.status = 'failed';
          entry.result = '';
          task.markFailed();
          this.stopAfter(entry, task);
          return '';
        }
        result = handled;
      } else if (fromCache) {
        await Logger.debug(`Task ${entry.name}: answered from the task's cache.`);
        result = cached as string;
      } else {
        // `guardrails`: a retry is told why the last answer was rejected.
        const feedback = rejection === undefined ? undefined : renderValidationFeedback(task?.validationFeedback ?? rejection);
        try {
          const ask = (text: string, own = scoped) => startMember(agent!, run, source, text, previousResult, own);
          const text = feedback ? `${finalPrompt}\n${feedback}` : finalPrompt;
          result = await (step ? step.turn(agent!, text, attempt, task?.retryCount ?? 0, scoped, ask) : ask(text));
          throwIfCancelled(run.signal);
          entry.shown = !run.emit && showsItsAnswer(agent!) ? result : undefined;
        } catch (error) {
          if (run.signal?.aborted) throw error;
          const { name, message, code, partialText } = (error ?? {}) as Partial<Error & { code: unknown; partialText: string }>;
          // An answer that misses its schema is asked for again, like one that a guardrail
          // rejected (Python `default_completion_checker`), and so is one that was refused.
          const missed = code === 'INVALID_OUTPUT'
            || (code === 'REFUSED' && Boolean(options?.outputJson ?? options?.outputPydantic ?? agent!['outputSchema']));
          if (missed && attempt < attempts - 1) {
            reject(message!, partialText ?? '');
            await Logger.warn(`Task ${entry.name}: attempt ${attempt + 1}/${attempts} was rejected: ${message}`);
            continue;
          }
          entry.status = 'failed';
          task?.markFailed();
          // `onError: 'continue'` / `skipOnFailure`: the task fails and the run goes
          // on, but not when it was cancelled, waits for a person, or its budget is spent
          // (Python `_handle_task_attempt_error`).
          const final = code === 'CANCELLED' || code === 'JOURNAL_NOT_WRITTEN' || code === 'RUN_SUSPENDED' || name === 'AbortError' || name === 'BudgetExceededError';
          if (final || !task?.continuesOnDependencyFailure()) throw error;
          entry.result = '';
          entry.error = message ?? String(error);
          await Logger.error(`Task "${entry.name}" failed: ${entry.error}`);
          return '';
        }
      }
      rejection = undefined;

      if (!passes(result)) {
        // Asking a handler or the cache again would give the same answer.
        if (task?.handler || fromCache) break;
        await Logger.debug(`Task ${entry.name}: completion check failed (attempt ${attempt + 1}/${attempts})`);
        // `retryDelay`: Python waits min(delay * 2**attempt, 300) seconds before
        // the next attempt. The default of 0 never waits, which is what makes
        // the option observable at all.
        if (task && attempt < attempts - 1) await task.waitBeforeRetry(attempt, abortableTimer(run.signal));
        continue;
      }
      if (!task || !needsCheck(task)) { completed = true; break; }

      // `guardrails` / `humanInput`: the answer counts only once it is accepted
      // (Python `_apply_task_guardrail`, `_apply_human_review`).
      const parseErrors = task.nonFatalErrors.length;
      const checked = await untilAborted(
        checkedTaskOutput(task, result, agentName, agent).then((given) => {
          throwIfCancelled(run.signal);
          return checkTaskOutput(task, given, judgeOf(agent, run.signal));
        }), run.signal,
      );
      throwIfCancelled(run.signal);
      if (checked.rejection === undefined) {
        output = checked.output;
        result = output.raw;
        completed = true;
        break;
      }
      task.nonFatalErrors.length = parseErrors;
      reject(checked.rejection, checked.output.raw);
      await Logger.warn(`Task ${entry.name}: ${task.guardrail === undefined ? 'reviewer' : 'guardrail'} rejected attempt ${attempt + 1}/${attempts}: ${rejection}`);
      tried = attempt + 1;
      if (checked.final) break;
    }

    // An answer that was never accepted is no result: nothing after this task may use it.
    if (task && !completed && needsCheck(task)) return this.failRejected(entry, task, rejection, tried);
    if (completed && !task?.handler && key && task?.cache) task.cache.set(key, result);

    // `outputPydantic` / `outputConfig`: the engine builds the TaskOutput and
    // parses the structured payload the task asked for. The task is not done before that.
    output ??= task
      ? await untilAborted(checkedTaskOutput(task, result, agentName, agent), run.signal)
      : { description: entry.prompt, raw: result, agent: agentName, outputFormat: 'RAW' };
    if (task) throwIfCancelled(run.signal);

    entry.result = result;
    entry.status = completed ? 'completed' : 'failed';
    if (!completed) entry.error = NOT_ACCEPTED;

    // `memory` / `failOnMemoryError`: the answer goes into the task's own store.
    // A store that throws is a degraded run, unless the task asked for it to be
    // a failed one.
    if (task) {
      try {
        await task.storeInMemory(result, agentName);
      } catch (error) {
        entry.status = 'failed';
        task.markFailed();
        throw error;
      }
    }

    if (completed) entry.value = output.value;

    // `outputVariable`: later prompts and conditions read it (Python `_publish_task_variable`).
    if (completed && task?.outputVariable) this.publish(entry, { [task.outputVariable]: output.raw });

    if (task) {
      if (completed) {
        task.markCompleted(output);
        await task.notifyComplete(output);
        await this.saveOutputFile(task, output);
      } else {
        task.markFailed();
      }
    }

    if (this.sharedMemory && completed) await this.sharedMemory.remember(prompt, result, entry.name);
    if (this.contextManager) {
      await followModel(this.contextManager, ...(this.agents.length > 0 ? this.agents.map((member) => member.getModel()) : ['default']));
      // After the last task nobody reads it.
      const isRead = this.tasks.some(({ status }) => status === 'not started');
      let kept = result;
      if (agent && isRead && this.contextManager.requestLimits().summarize) {
        const { summarizeAnswers } = await import('./features/team-summary');
        kept = await summarizeAnswers(this.contextManager, this.contextRunOffset, prompt, result, agent, run.signal);
        throwIfCancelled(run.signal);
      }
      const answers = this.contextManager.getByRole('assistant');
      this.contextManager.add(prompt, 'user', { metadata: { task: entry.name, taskId: index } });
      if (result) answers.push(this.contextManager.add(kept, 'assistant', { metadata: { task: entry.name, taskId: index, agent: agentName } }));
      this.noteLostAnswers(this.contextManager, answers, isRead);
    }

    if (this.onTaskComplete) {
      try {
        await this.onTaskComplete(this.refFor(entry, agent), output);
      } catch (error) {
        await Logger.error(`Error in onTaskComplete callback: ${(error as Error)?.message ?? String(error)}`);
      }
    }

    return result;
  }

  /**
   * A checked task without an accepted answer: its guardrail or reviewer
   * rejected the last one, or the completion check did (no `reason`). Python parity
   * (`_apply_task_guardrail`, `_enforce_on_error`): the task fails without a
   * result, and the run stops there unless the task says otherwise with
   * `onError` or `skipOnFailure`, or a manager is in charge. A task that allowed
   * no retry (`maxRetries: 0`) throws instead.
   */
  private async failRejected(entry: TeamTask, task: Task, reason: string | undefined, attempts: number): Promise<string> {
    entry.status = 'failed';
    entry.result = '';
    task.result = null;
    task.markFailed();
    const message = reason === undefined
      ? `Task "${entry.name}" failed: its last answer did not pass the completion check.`
      : `Task "${entry.name}" failed: its ${task.guardrail === undefined ? 'reviewer' : 'guardrail'} rejected ${attempts === 1 ? 'the answer' : `all ${attempts} answers`}. Last reason: ${reason}`;
    entry.error = message;
    if (reason !== undefined && task.maxRetries === 0 && !task.continuesOnDependencyFailure()) {
      this._run.rejected = true;
      throw new Error(message);
    }
    await Logger.error(message);
    this.stopAfter(entry, task);
    return '';
  }

  /** The run ends with this failed task, unless the task says otherwise or a manager is in charge (Python `_enforce_on_error`). */
  private stopAfter(entry: TeamTask, task: Task): void {
    if (task.onError === 'stop' && !task.skipOnFailure && this.process !== 'hierarchical') this.failedStop = entry;
  }

  /** `outputFile`: save the finished answer. A file that cannot be written does not fail the task (as in Python). */
  private async saveOutputFile(task: Task, output: TaskOutput): Promise<void> {
    if (!task.outputFile) return;
    const file = this.substituteWith(task.outputFile, { ...this.variables, ...task.variables });
    try {
      const { writeTaskOutputFile } = await import('./engine/task-output-file');
      await Logger.debug(`Task output saved to ${await writeTaskOutputFile(task, file, output)}`);
    } catch (error) {
      const message = `could not save outputFile ${file}: ${(error as Error)?.message ?? String(error)}`;
      task.nonFatalErrors.push(message);
      await Logger.error(`Task ${task.name ?? task.id}: ${message}`);
    }
  }

  private substituteVariables(text: string): string {
    return this.substituteWith(text, { ...this.variables, ...this.runVariables });
  }

  private substituteWith(text: string, scope: Record<string, unknown>): string {
    if (Object.keys(scope).length === 0) return text;
    return text.replace(/\{\{\s*([\w.-]+)\s*\}\}/g, (match, key: string) => {
      const value = scope[key];
      return value === undefined ? match : String(value);
    });
  }

  private generateTasks(): TeamTask[] {
    return this.agents.map((agent, i) => {
      // Python parity: `Agent.generate_task` -- all of what the agent is for is its task.
      return { name: `task_${i + 1}`, prompt: agent.getInstructions().trim(), status: 'not started' as TeamTaskStatus };
    });
  }

  /**
   * The agent that runs task `i`: a manager's pick, the Task's own agent, an
   * agent built from its `agentConfig`, else the i-th (or last) member.
   *
   * Python parity: `Agents._create_agent_from_config` -- a task that names no
   * agent but carries an `agentConfig` gets one constructed from it, and the
   * constructed agent is assigned back onto the task.
   */
  private agentFor(entry: TeamTask, index: number): Agent | undefined {
    const chosen = this.resolveAgentFor(entry, index);
    // A team-wide toolsRunOn is ONE place shared by EVERY member -- including
    // an agent that lives on a task or is built from `agentConfig`, which never
    // passes through `config.agents` at construction. adoptToolPlace is a no-op
    // for an agent that already has a place (its own toolsRunOn or the one it
    // adopted earlier), so this both fills the gap and stays idempotent.
    if (this._sharedToolPlace) {
      (chosen as any)?.adoptToolPlace?.(this._sharedToolPlace);
    }
    return chosen;
  }

  private resolveAgentFor(entry: TeamTask, index: number): Agent | undefined {
    if (entry.assignedAgent) return entry.assignedAgent;
    const fallback: Agent | undefined = entry.agent ?? this.agents[Math.min(index, this.agents.length - 1)];
    if (!entry.task) return fallback;
    // `agentConfig`: resolveAgent returns the task's own agent when it has one,
    // builds one from `agentConfig` when it does not, and otherwise hands back
    // the default -- so this covers all three cases in one call.
    const resolved = entry.task.resolveAgent({
      defaultAgent: fallback,
      defaultLlm: this.llm,
      memory: this.getSharedMemory(),
    });
    return isAgentLike(resolved) ? resolved : fallback;
  }

  /**
   * Run the task at `index`, assembling its prompt first.
   *
   * @param isFirst - the first task to execute in this run gets no "input so
   *   far" block, exactly as the plain sequential loop always behaved.
   */
  private async runOne(
    index: number,
    isFirst: boolean,
    content: string | undefined,
    previousResult: string | undefined,
    previousOutputs: readonly PreviousOutput[],
  ): Promise<string> {
    const entry = this.tasks[index];
    const { _run: run } = this;
    throwIfCancelled(run.signal);
    try {
      return await this.prepareAndRun(entry, index, isFirst, content, previousResult, previousOutputs);
    } catch (error) {
      // What a cancelled run leaves behind is marked in one place: `markCancelled`.
      if (run.signal?.aborted) throw error;
      entry.error ??= messageOf(error);
      // A callback that throws after the answer was accepted does not undo the answer.
      if (entry.status !== 'completed') {
        entry.status = 'failed';
        if (entry.task && entry.task.status !== 'failed') entry.task.markFailed();
      }
      throw error;
    } finally {
      if (!run.signal?.aborted) this.reportEnd(entry);
    }
  }

  private async prepareAndRun(
    entry: TeamTask,
    index: number,
    isFirst: boolean,
    content: string | undefined,
    previousResult: string | undefined,
    previousOutputs: readonly PreviousOutput[],
  ): Promise<string> {
    const agent = this.agentFor(entry, index);
    entry.ranOn = agent?.name;
    if (!agent && !entry.task?.handler) {
      throw new Error(`Task "${entry.name}" has no agent to run it. Set \`agent\` on the task, or pass \`agents\` to the team.`);
    }
    await Logger.debug(`Running agent ${index + 1}: ${agent?.name}`);
    await Logger.debug(`Task: ${entry.prompt}`);
    // `context` / `dependsOn` / `dependencies`: a task that chose its input gets
    // that and nothing else, also where `{{previous}}` or a handler reads it.
    const chosen = chosenInput(entry);
    const prompt = this.promptFor(entry, isFirst, content, previousResult, previousOutputs, chosen);
    return traced('task', entry.name, () => ({
      attributes: agent && { agentName: agent.name },
      input: prompt,
      outcome: (output) => ({ output, failed: entry.status === 'failed' }),
    }), () => this.runStep(entry, index, agent, prompt, chosen ?? previousResult));
  }

  /** {@link runTask}; with `durable` it is written down, and what had ended before the run was cut off is taken from there. */
  private async runStep(entry: TeamTask, index: number, agent: Agent | undefined, prompt: string, previousResult?: string): Promise<string> {
    const { durable } = this._run;
    // Not run because of another task: not written down, as that one may go on after an error and succeed.
    if (!durable || (entry.task?.needsRun() && isHeldBack(entry))) return this.runTask(entry, agent, prompt, previousResult);
    // One that was made from `agentConfig` was not there before.
    if (agent && !entry.task?.handler) assertDurableMember(agent);
    const step = await durable.step(entry.name, prompt, index);
    if (step.end) {
      const ended = step.end as unknown as EndedTask;
      const saved = await this.readAnswer({ ...ended, name: entry.name, agent: agent?.name }, agent, entry.task);
      if (saved.misfit) {
        throw new Error(`Cannot resume durable run '${durable.runId}': task "${entry.name}" has another schema now, which its answer from before does not fit. ${saved.misfit}`);
      }
      this.applyTask(entry, saved);
      Object.assign(this.runVariables, ended.variables);
      for (const name of ended.unset ?? []) this.runVariables[name] = undefined;
      if (ended.stop) this.stopRequested = true;
      if (ended.failedStop) this.failedStop = entry;
      // A task that `shouldRun` skipped has no result, and was not remembered.
      if (saved.status === 'completed' && saved.result) await this.sharedMemory?.remember(step.prompt, saved.result, entry.name, true);
      return saved.result ?? '';
    }
    entry.published = undefined;
    const result = await this.runTask(entry, agent, prompt, previousResult, step);
    await step.finish({
      ...this.answerIn(entry), variables: entry.published, stop: this.stopRequested || undefined, failedStop: this.failedStop === entry || undefined,
    });
    return result;
  }

  /** Later prompts and conditions read these. */
  private publish(entry: TeamTask, variables: Record<string, unknown>): void {
    Object.assign(this.runVariables, variables);
    entry.published = { ...entry.published, ...variables };
  }

  private sourceOf(entry: TeamTask): TeamEventSource {
    return { agent: entry.ranOn, task: entry.name, taskId: this._run.tasks.indexOf(entry) };
  }

  private reportEnd(entry: TeamTask): void {
    this._run.emit?.({
      type: 'task_finish', ...this.sourceOf(entry), status: entry.status, text: entry.result ?? '',
      ...(entry.value !== undefined && { value: entry.value }),
      ...(entry.error !== undefined && { error: entry.error }),
    });
  }

  /** The tasks a cancelled run was working on. */
  private markCancelled(): void {
    for (const entry of this._run.tasks) {
      if (entry.status !== 'in progress') continue;
      entry.status = 'cancelled';
      entry.task?.markCancelled();
      this.reportEnd(entry);
    }
  }

  /** Say which of `answers` the shared context had no room for, so that later tasks do not miss them unseen. */
  private noteLostAnswers(manager: ContextManager, answers: readonly ContextItem[], isRead: boolean): void {
    const kept = new Set(manager.getByRole('assistant').map(({ id }) => id));
    const isLost = ({ id }: ContextItem) => !kept.has(id);
    const lost = answers.slice(this.contextRunOffset).filter(isLost);
    this.contextRunOffset -= answers.slice(0, this.contextRunOffset).filter(isLost).length;
    if (lost.length === 0 || !isRead) return;
    const { maxTokens, reservedTokens, usedTokens } = manager.getBudget();
    const needed = lost.reduce((sum, { tokens }) => sum + tokens, usedTokens);
    // The room kept free grows with a small limit, up to 1,000.
    const enough = Math.ceil((needed + Math.max(reservedTokens, Math.min(1000, needed))) / 100) * 100;
    const names = lost.map(({ metadata }) => `'${metadata?.task ?? 'summary'}'`).join(', ');
    void Logger.warnAlways(`AgentTeam: the shared context holds ${Math.max(0, maxTokens - reservedTokens)} tokens and is full, so later tasks do not get the answer of ${names}. Raise context.maxTokens (now ${maxTokens}) to ${enough} or more${manager.requestLimits().summarize ? '' : ", or use context: 'summarize'"}`);
  }

  /**
   * The prompt one task runs.
   *
   * `retainFullContext` is the switch: with it the upstream block is the
   * engine's, which folds in EVERY earlier result; without it the team's
   * long-standing "here is the input" line carries only the most recent one
   * (Python `Process._build_task_context`).
   */
  private promptFor(
    entry: TeamTask,
    isFirst: boolean,
    content?: string,
    previousResult?: string,
    previousOutputs: readonly PreviousOutput[] = [],
    chosen?: string,
  ): string {
    let base = this.withContent(this.substituteVariables(entry.prompt), content);
    if (entry.task?.retainFullContext) {
      const block = entry.task.buildContext(previousOutputs);
      return block ? `${base}\n${block}` : base;
    }
    if (entry.sentBack) base += `\n${entry.sentBack}`;
    if (chosen !== undefined) return chosen ? `${base}\n\nHere is the input: ${chosen}` : base;
    const input = this.inputSoFar(previousResult);
    return isFirst || !input ? base : `${base}\n\nHere is the input: ${input}`;
  }

  /** `content` (Python parity) is added to every task's context. */
  private withContent(prompt: string, content?: string): string {
    return content ? `${prompt}\n\nContext: ${content}` : prompt;
  }

  /**
   * What a task is handed as "the input so far". With a shared ContextManager
   * that is everything the team has produced; without one it is the previous
   * task's result, as before.
   */
  private inputSoFar(previousResult?: string): string | undefined {
    if (!this.contextManager) return previousResult;
    const produced = this.contextManager.getByRole('assistant')
      .slice(this.contextRunOffset)
      .map((item) => item.content)
      .filter(Boolean);
    return produced.length > 0 ? produced.join('\n\n') : undefined;
  }

  /**
   * Run the tasks in order.
   *
   * `asyncExecution` is what makes this more than a for-loop: the engine plans
   * the list into steps, collapsing a run of async tasks into one parallel
   * batch and flushing that batch before a synchronous task or an in-batch
   * dependency (Python `Agents.arun_all_tasks` / `_depends_on_pending`).
   */
  private async executeSequential(content?: string): Promise<string[]> {
    const previousOutputs: PreviousOutput[] = [];
    let previousResult: string | undefined;
    let isFirst = true;

    for (const step of planRunSteps(this.tasks)) {
      if (this.stopRequested) break;
      const indices = this.failedStop ? step.indices.filter((index) => this.runsAfterFailure(index)) : step.indices;
      if (indices.length === 0) continue;
      if (step.parallel && indices.length > 1) {
        // Every task in a batch sees the same upstream state: they are running
        // at the same time, so none of them can see another's answer.
        const carried = previousResult;
        const snapshot = [...previousOutputs];
        const first = isFirst;
        const raws = await settleAll(
          indices.map((index) => this.runOne(index, first, content, carried, snapshot)),
        );
        indices.forEach((index, k) => previousOutputs.push({ name: this.tasks[index].name, raw: raws[k] }));
        previousResult = raws[raws.length - 1];
      } else {
        const index = indices[0];
        const raw = await this.runOne(index, isFirst, content, previousResult, previousOutputs);
        previousOutputs.push({ name: this.tasks[index].name, raw });
        previousResult = raw;
      }
      isFirst = false;
    }

    return this.tasks.map((task) => task.result ?? '');
  }

  /**
   * After a failed task stopped the run: the tasks that depend on it are still
   * visited, to run when they opted into that and to be marked failed when not.
   */
  private runsAfterFailure(index: number): boolean {
    const entry = this.tasks[index];
    if (dependenciesFailed(entry)) return true;
    return !entry.chosen && this.tasks[index - 1] === this.failedStop && !!entry.task?.continuesOnDependencyFailure();
  }

  /**
   * Run every task at once, except that a task waits for the ones it depends on:
   * it was told to use their results, which do not exist before they finish. A task
   * that fails does not stop the others (Python `_gather_with_isolation`).
   */
  private async executeParallel(content?: string): Promise<string[]> {
    const running = new Map<Task, Promise<string>>();
    await settleAll(runOrder(this.tasks).map((index) => {
      const entry = this.tasks[index];
      const waitFor = (entry.dependencies ?? []).map((task) => running.get(task)).filter((run) => run !== undefined);
      const run = (): Promise<string> => this.runOne(index, true, content, undefined, []);
      const started = waitFor.length > 0 ? Promise.allSettled(waitFor).then(run) : run();
      if (entry.task) running.set(entry.task, started);
      return started;
    }));
    return this.tasks.map((task) => task.result ?? '');
  }

  /**
   * Follow the workflow graph instead of the list order.
   *
   * Python parity: `process.workflow()` -- `isStart` (or the task nothing points
   * at) is the entry point, and each finished task's `condition`/`routing`
   * table, `when`/`thenTask`/`elseTask` pair or `nextTasks` picks the next one.
   * `exit`, an unroutable name, or no route at all ends the run. A task that is
   * reached again runs again, and is told why when a decision sent it back.
   * `maxIter` plus one step for every task bounds a cycle.
   */
  private async executeWorkflow(content?: string): Promise<string[]> {
    const byName = indexByName(this.tasks);
    const previousOutputs: PreviousOutput[] = [];
    /** What each task was handed when it was first reached. */
    const handed = new Map<number, string | undefined>();
    const limit = this.maxIter + this.tasks.length;
    let previousResult: string | undefined;
    let sentBack: Record<string, unknown> | undefined;
    let current: number | undefined = startIndexOf(this.tasks);

    for (let steps = 0; current !== undefined; steps++) {
      if (steps === limit) {
        this._run.problem = `The workflow reached its limit of ${limit} steps. Raise execution.maxIter if it needs more.`;
        await Logger.warn(this._run.problem);
        break;
      }
      const entry = this.tasks[current];
      if (handed.has(current)) this.clearTask(entry);
      if (sentBack && entry.task) entry.task.validationFeedback = sentBack;
      entry.sentBack = renderValidationFeedback(sentBack);
      // An answer that was sent back is written again from what it was first written from.
      if (sentBack) previousResult = handed.get(current);
      if (!handed.has(current)) handed.set(current, previousResult);

      const raw = await this.runOne(current, steps === 0, content, previousResult, previousOutputs);
      const checked = previousOutputs[previousOutputs.length - 1];
      previousOutputs.push({ name: entry.name, raw });
      previousResult = raw;
      if (this.stopRequested || this.failedStop) break;

      const decision = decisionFrom(raw);
      const next = nextIndexOf(this.tasks, current, byName, {
        ...this.variables, ...this.runVariables, previous_output: raw, decision,
      });
      if (typeof next === 'string') {
        this._run.problem = `Task ${entry.name} routed to "${next}", which is not a task on this team.`;
        await Logger.warn(this._run.problem);
        break;
      }
      sentBack = next !== undefined && entry.task?.taskType === 'decision' && sendsBack(decision)
        ? { validation_response: decision, validated_task: checked?.name, validation_details: raw, rejected_output: checked?.raw }
        : undefined;
      current = next;
    }

    return this.tasks.map((task) => task.result ?? '');
  }

  /**
   * Run the tasks under a manager on `managerLlm` (Python parity:
   * `Process.hierarchical`). The manager chooses the order and the member;
   * a task it never reaches keeps an empty result.
   */
  private async executeHierarchical(content?: string): Promise<string[]> {
    const agentNames = this.agents.map((agent) => agent.name);

    const { runHierarchical } = await import('./team-manager');
    const outcome = await runHierarchical({
      manager: coordinatorModel(this.agents, this.managerLlm),
      maxIter: this.maxIter,
      verbose: this.prints,
      signal: this._run.signal,
      agentNames,
      onManagerUsage: (name, usage) => this.countCoordinator(name, usage),
      coordinate: this._run.durable?.coordinate,
      unusable: this._run.durable?.unusable,
      snapshot: (): ManagerTaskView[] => this.tasks.map((task, index) => ({
        task_id: index,
        name: task.name,
        description: task.task?.description ?? task.prompt,
        status: task.status,
        agent: this.agentFor(task, index)?.name ?? 'No agent',
      })),
      assignAgent: (taskId, agentName) => {
        const picked = this.agents.find((agent) => agent.name === agentName);
        if (picked) this.tasks[taskId].assignedAgent = picked;
      },
      runTask: async (taskId) => {
        const previous = taskId > 0 ? this.tasks[taskId - 1].result : undefined;
        const produced = this.tasks
          .filter((entry) => entry.result !== undefined)
          .map((entry) => ({ name: entry.name, raw: entry.result as string }));
        // Never "first": the manager's pick is handed whatever the team has
        // produced so far, as it always was.
        await this.runOne(taskId, false, content, previous, produced);
      },
    });

    await Logger.debug(`Hierarchical process ended: ${outcome}`);
    if (outcome === 'max-iterations') {
      this._run.problem = `The manager reached its limit of ${this.maxIter} rounds before every task was completed. Raise execution.maxIter.`;
      await Logger.warn(this._run.problem);
    }
    return this.tasks.map((task) => task.result ?? '');
  }

  /**
   * Planning mode (Python parity: `_run_with_planning`). The task descriptions
   * become one request, the planner turns it into steps, and -- once approved
   * -- the steps replace the tasks for this run. Returns false when the plan
   * was rejected, which abandons the run; null-ish planning falls through to
   * normal execution.
   */
  private async applyPlanning(content?: string): Promise<'aborted' | 'skipped' | 'planned'> {
    const request = this.tasks.map((task) => task.task?.description ?? task.prompt).join(' AND ');
    const { llm, llmNamed } = this.planningSettings;
    const { durable } = this._run;
    const model = coordinatorModel(this.agents, llmNamed ? llm : undefined);
    const plan = await createTeamPlan(this.planningSettings, model, { request, content, members: this.agents }, this.prints, this._run.signal,
      (name, usage) => this.countCoordinator(name, usage), durable?.coordinate);
    if (!plan) {
      await Logger.warn('Planning produced no steps; falling back to normal execution.');
      return 'skipped';
    }
    this.currentPlan = plan;

    const approve = () => approveTeamPlan(this.planningSettings, plan, this._run.signal);
    if (!(await (durable ? durable.once('approval', approve) : approve()))) {
      await Logger.warn('Plan rejected. Aborting execution.');
      return 'aborted';
    }
    plan.start();
    this.todoList = todoListFromPlan(plan);

    const originals = this.tasks.map((entry, index) => ({ task: entry.task, agent: this.agentFor(entry, index) }));
    this.tasks = planTasks(plan, this.agents, originals, (config) => new Task(config))
      .map((task, index) => this.normaliseTask({ task }, index));
    this.taskList.link(this.tasks);
    return 'planned';
  }

  /**
   * Clear per-run task state so a reused team starts fresh (Python parity:
   * `_reset_task_state_for_item` -- without it a task seen `completed` from the
   * previous run is skipped and its stale result is returned).
   */
  private resetTaskState(rerun: boolean): void {
    for (const task of this.tasks) {
      const status = task.task?.status;
      // The first run keeps what the caller set, such as a task already completed,
      // unless it asked for a `rerun`. Work that another run did not finish is not kept.
      if (task.task && (this._hasRun || rerun || status === 'cancelled' || status === 'in progress')) {
        this.clearTask(task);
      }
      task.status = 'not started';
      task.result = undefined;
      task.value = undefined;
      task.error = undefined;
      task.shown = undefined;
      task.ranOn = undefined;
      task.assignedAgent = undefined;
      task.sentBack = undefined;
    }
  }

  /** Forget what a Task object did, so that it runs again. */
  private clearTask({ task }: TeamTask): void {
    if (!task) return;
    task.status = 'not started';
    task.result = null;
    task.retryCount = 0;
    task.validationFeedback = undefined;
    task.nonFatalErrors = [];
  }

  /**
   * This team for a run that starts while another one works on its tasks: the same
   * members and settings, with task state of its own, so neither run reads or
   * skips on the other's answers. The caller's Task objects show the first run.
   */
  private forOverlappingRun(): AgentTeam {
    const copies = new Map<unknown, Task>();
    for (const { task } of this.givenTasks) {
      if (task) copies.set(task, Object.assign(Object.create(Object.getPrototypeOf(task)), task, { nonFatalErrors: [...task.nonFatalErrors] }));
    }
    const own = <T>(items: readonly T[]): T[] => items.map((item) => (copies.get(item) as T | undefined) ?? item);
    copies.forEach((copy) => {
      copy.context = own(copy.context);
      copy.dependencies = own(copy.dependencies);
    });
    const tasks = this.givenTasks.map((entry): TeamTask => ({
      ...entry,
      task: entry.task && copies.get(entry.task),
      chosen: entry.chosen && own(entry.chosen),
      dependencies: entry.dependencies && own(entry.dependencies),
    }));
    const run: AgentTeam = Object.create(this);
    return Object.assign(run, {
      tasks, givenTasks: tasks, _active: 0, _hasRun: this._hasRun || this._active > 0, _linked: true, currentPlan: undefined, todoList: undefined,
      // A ContextManager the caller passed in is shared on purpose, and stays shared.
      contextManager: resolveTeamContext(this.context),
    });
  }

  /**
   * Run every task.
   *
   * Throws when a model call fails in a task that does not say how to go on
   * (`onError: 'continue'`, `skipOnFailure`), and when the run is cancelled. Tasks that
   * run at the same time are finished first, and the error carries every answer there
   * is as `error.teamResult` (see {@link TeamRunError}). Pass `returnResult: true` to
   * get that {@link TeamResult} back instead, whatever happens.
   *
   * A task whose `handler` throws, or whose answers a guardrail or a reviewer rejected,
   * ends the run too, but does not throw, as in Python: it and the tasks after it have
   * the answer ''. `returnResult: true` says which task failed and why.
   *
   * @param content - Python parity: content. Added to every task's context.
   * @param options - How to run (`signal`, `rerun`, `output`) and what to return:
   *   an array of answers, a map keyed by task name (Python parity: return_dict),
   *   or the whole result.
   */
  async start(content?: string, options?: AgentTeamStartOptions): Promise<string[]>;
  async start(content: string | undefined, options: AgentTeamStartDictOptions): Promise<Record<string, string>>;
  async start(content: string | undefined, options: AgentTeamStartResultOptions): Promise<TeamResult>;
  async start(content?: string, options?: AgentTeamStartOptionsInput): Promise<string[] | Record<string, string> | TeamResult>;
  async start(content?: string, options?: AgentTeamStartOptionsInput): Promise<string[] | Record<string, string> | TeamResult> {
    const outcome = await this.runOnce(content, options ?? {});
    if (options?.returnResult) return outcome.result;
    if ('error' in outcome) throw withTeamResult(outcome.error, outcome.result);
    const { tasks } = outcome.result;
    if (!options?.returnDict) return tasks.map((task) => task.result);
    const byTask: Record<string, string> = {};
    for (const task of tasks) byTask[task.name] = task.result;
    return byTask;
  }

  /**
   * Run every task and watch the whole team work: each {@link TeamEvent} says which
   * agent and task it belongs to. The last event is `finish` or `error` and carries the
   * {@link TeamResult}. Breaking out of the loop, or `options.signal`, stops the team.
   *
   * @example
   * ```typescript
   * for await (const event of team.streamEvents('Tea')) {
   *   if (event.type === 'task_start') console.log(`${event.agent} starts ${event.task}`);
   *   else if (event.type === 'text') process.stdout.write(event.delta);
   *   else if (event.type === 'error') console.error(event.error.message, event.result.tasks);
   * }
   * ```
   */
  streamEvents(content?: string, options: AgentTeamStreamOptions = {}): AsyncIterable<TeamEvent> {
    return streamRun<TeamEvent>(options.signal, async (emit, signal) => {
      const outcome = await this.runOnce(content, { ...options, signal }, emit);
      const { result } = outcome;
      if (!('error' in outcome)) return emit({ type: 'finish', text: result.text, result });
      const { error } = outcome;
      emit({ type: 'error', error: error instanceof Error ? error : new Error(messageOf(error)), result });
    });
  }

  /** One run, for every way to read it. Never rejects; `error` is what `start()` throws. */
  private async runOnce(
    content: string | undefined,
    options: AgentTeamRunOptions,
    emit?: (event: TeamEvent) => void,
  ): Promise<{ result: TeamResult } | { result: TeamResult; error: unknown }> {
    // From JavaScript this may be an object or a list; its text would be "[object Object]".
    if (content && typeof content !== 'string') content = JSON.stringify(content);
    if (this._active > 0 || tasksInUse(this.givenTasks)) return this.forOverlappingRun().runOnce(content, options, emit);
    const link = options.signal && linkAbortSignal(options.signal);
    const run: TeamRun<TeamTask> = {
      tasks: this.tasks, signal: link?.signal, emit,
      ...(this._limited && { usage: { tokensIn: 0, tokensOut: 0, cost: 0, llmCalls: 0 } }),
    };
    this._run = run;
    try {
      const running = traced('workflow', this.name ?? 'AgentTeam', () => ({
        attributes: { process: this.process },
        input: content,
        signal: run.signal,
        outcome: () => ({ output: teamResultOf(run).text, failed: this.failedStop !== undefined }),
      }), () => this.runTasks(content, options));
      await untilAborted(running.finally(() => link?.unlink()), link?.signal);
      const result = teamResultOf(run);
      await (result.status === 'completed'
        ? run.durable?.close('succeeded', { answer: result.text })
        : run.durable?.close('failed', { last_error: result.error ?? result.tasks.find((task) => task.error)?.error }));
      return { result };
    } catch (error) {
      if (run.signal?.aborted) this.markCancelled();
      await run.durable?.close(run.durable.outcomeOf(error) ?? (run.rejected ? 'failed' : undefined), { last_error: messageOf(error) });
      return { result: teamResultOf(run, messageOf(error)), error };
    }
  }

  /** Whether the runs of this team can be written down, or an error that says why not. */
  private checkDurable(): void {
    if (!isOnNode()) throw new Error('durable needs Node.js: it writes a file.');
    for (const agent of [...this.agents, ...this.givenTasks.map((entry) => entry.agent)]) if (agent) assertDurableMember(agent);
    if ((this.process === 'hierarchical' || this.planningSettings.enabled) && this.agents.some((agent) => agent.name === agent['_generatedName'])) {
      throw new TypeError(`durable with ${this.planningSettings.enabled ? 'planning' : "process 'hierarchical'"} needs agents with a name: ` +
        'the model chooses them by it, and a name that was made up is another one in the next process.');
    }
  }

  /** Write this run down, or go on with one that was cut off. A team that a tool of a durable run starts is part of that tool call. */
  private async openDurable(content: string | undefined, resumeRunId: string | undefined): Promise<void> {
    this.checkDurable();
    const { DurableTeam, isInside } = await loadNodeOnly<typeof import('./team-durable')>('agent/team-durable');
    const { _run: run, _durableRuns: runs } = this;
    throwIfCancelled(run.signal);
    if (resumeRunId === undefined && isInside()) return;
    run.durable = new DurableTeam({
      name: this.name ?? 'AgentTeam',
      journalPath: this.journalPath,
      set lastDurableRunId(id: string | undefined) { runs.last = id; },
      getState: () => this.getAllState(),
      updateState: (state) => this.updateState(state),
      deleteState: (key) => this.deleteState(key),
      context: () => ({ manager: this.contextManager, earlier: this.contextRunOffset }),
    }, content ?? '', { process: this.process, planning: this.planningSettings.enabled, tasks: this.definition() });
    await run.durable.openOrResume(resumeRunId, run.signal);
  }

  private async runTasks(content: string | undefined, options: AgentTeamRunOptions): Promise<void> {
    const { resumeRunId } = options;
    const isDurable = this.durable || resumeRunId !== undefined;
    // `runMeta().task` is a text, also when there was no input.
    if (isDurable) content = content || undefined;
    const printResults = resolveOutputPreset(options.output, 'AgentTeam.start') ?? (this.prints && !this._run.emit);
    const release = holdTasks(this.givenTasks);
    this._active++;
    let budget: TeamBudget | undefined;

    try {
      // Fresh run: clear stale status/results so a reused team does not skip
      // already-"completed" tasks, and scope the shared context to this run so a
      // task is handed only what this run has produced. Per-run engine state --
      // the variables a handler publishes and the stop flag -- starts clean too,
      // and `nextTasks` edges become each task's `previousTasks` before anything
      // runs (Python does this at the top of process.workflow()).
      // All of it before the first `await`, so that a run started next finds the
      // tasks linked.
      this.resetTaskState(options.rerun ?? false);
      this.contextRunOffset = this.contextManager?.getByRole('assistant').length ?? 0;
      this.runVariables = {};
      // What the journal has goes before a restored session.
      this.runContent = content = this.resumeRun(content, options.rerun || resumeRunId !== undefined);
      this.stopRequested = false;
      this.failedStop = undefined;
      linkEntries(this.tasks);
      if (!this._linked) this.taskList.link(this.tasks);
      throwIfCancelled(this._run.signal);
      if (isDurable) await this.openDurable(content, resumeRunId);

      const { usage } = this._run;
      if (this._limited && usage) {
        budget = await (await import('./features/team-budget')).openTeamBudget(this.name ?? 'AgentTeam', this._limited, usage);
      }
      const work = <T>(run: () => Promise<T>): Promise<T> => (budget ? budget.spend(run) : run());

      await Logger.debug('Starting AgentTeam execution...');
      await Logger.debug('Process mode:', this.process);
      await Logger.debug('Tasks:', this.tasks.map((t) => t.prompt));

      const { durable } = this._run;
      const execute = () => (durable ? durable.work(() => this.execute(content)) : this.execute(content));
      const results = await (budget ? budget.spend(execute) : execute());

      if (results && printResults) {
        await Logger.info('AgentTeam execution completed.');
        for (let i = 0; i < results.length; i++) {
          // What the agent has printed itself is not printed again.
          if (results[i] && this.tasks[i].shown === results[i]) continue;
          await Logger.section(`Result from Agent ${i + 1}`, results[i]);
        }
      }
    } finally {
      budget?.close();
      if (this.tasks !== this.givenTasks) recordPlanProgress(this.currentPlan!, this.todoList, this.tasks);
      // Planning replaces the tasks for one run only; restore the configured
      // tasks so the next run re-plans from the originals (Python parity:
      // `_run_with_planning` -> `self.tasks = original_tasks`).
      this.tasks = this.givenTasks;
      this._hasRun = true;
      this._active--;
      release();
    }
  }

  /** The work of a run. Nothing when its plan was rejected. */
  private async execute(content: string | undefined): Promise<string[] | undefined> {
    if (this.planningSettings.enabled) {
      const outcome = await this.applyPlanning(content);
      if (outcome === 'aborted') {
        this._run.tasks = [];
        this._run.problem = 'The plan was rejected.';
        return undefined;
      }
      this._run.tasks = this.tasks;
      // The steps of a plan build on each other, whatever the process (as in Python).
      if (outcome === 'planned') return this.executeSequential(content);
    }
    if (this.process === 'parallel') return this.executeParallel(content);
    if (this.process === 'hierarchical') return this.executeHierarchical(content);
    // `workflow` follows the graph only when the tasks actually declare one;
    // a workflow team whose tasks name no edges runs in order, as before.
    if (this.process === 'workflow' && declaresRouting(this.tasks)) return this.executeWorkflow(content);
    // sequential (default), and workflow over a list with no edges
    return this.executeSequential(content);
  }

  async chat(content?: string, options?: AgentTeamStartOptions): Promise<string[]>;
  async chat(content: string | undefined, options: AgentTeamStartDictOptions): Promise<Record<string, string>>;
  async chat(content: string | undefined, options: AgentTeamStartResultOptions): Promise<TeamResult>;
  async chat(content?: string, options?: AgentTeamStartOptionsInput): Promise<string[] | Record<string, string> | TeamResult>;
  async chat(content?: string, options?: AgentTeamStartOptionsInput): Promise<string[] | Record<string, string> | TeamResult> {
    return this.start(content, options);
  }
}

/**
 * PraisonAIAgents - Silent alias for AgentTeam (backward compatibility)
 * @deprecated Use AgentTeam instead
 */
export const PraisonAIAgents = AgentTeam;

/**
 * Agents - Silent alias for AgentTeam (backward compatibility)
 * @deprecated Use AgentTeam instead
 * 
 * @example
 * ```typescript
 * import { Agent, AgentTeam } from 'praisonai';
 * 
 * const team = new AgentTeam([
 *   new Agent({ instructions: "Research the topic" }),
 *   new Agent({ instructions: "Write based on research" })
 * ]);
 * await team.start();
 * ```
 */
export const Agents = AgentTeam;
