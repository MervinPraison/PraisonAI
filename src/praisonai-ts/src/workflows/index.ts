/**
 * Workflows - Pipeline and orchestration patterns
 */

import { randomUUID } from '../utils/uuid';
import { timerDelay } from '../utils/timers';
import { ranOutOfTime } from '../agent/features/turn-end';
import { isSuspended } from '../agent/run-suspended';
import { Loop, notAwaited, type LoopConfig } from './loop';
import {
  agentOfStep, chatInScope, effectiveWorkers, forkContext, holds, isTeamTask, keepResult, mergeForks, mergeIncluded, noteContents, noteRetry, noteStepAgent, noteWrite,
  runPool, setWatch, shareFork, sharedAgents, valueOf, watchOf, watchedStep, withStepSignal,
} from './loop-scope';
import { throwIfCancelled, untilAborted } from '../agent/cancelled';
import { answerOf } from '../agent/engine/task-output';
import type { DbAdapter } from '../db/types';
import type { WorkflowHooksConfig } from '../hooks/workflow-hooks';
import { linkAbortSignal } from '../utils/abort-link';
import { streamRun } from '../utils/event-stream';
import { expectAbort } from '../utils/log-once';
import type { FlowCheckpoint } from './flow-checkpoint';
import type { FlowEvent, FlowHistoryEntry, FlowHooks, FlowResult } from './flow-run';
import type { WorkflowGraph } from './flow-graph';
import type { PauseAnswer, Pauses } from './pause';
import type { CachedRun, CacheScope, StepCacheProtocol } from './step-cache';
import { agentStepPrompt, flowCondition, inputPrompt, textOf, withChoice, withItem } from './step-prompt';
import { Repeat, type RepeatConfig } from './repeat';
import { tracedStep } from './step-trace';
import { traced } from '../trace/active';
import {
  If, Parallel, Route, Include, Pause,
  MAX_NESTING_DEPTH,
  WorkflowStepError, NestingDepthError, substituteWorkflowVariables,
  getRecipeResolver, isControlFlowPattern,
  type FlowStep, type AgentLikeStep, type FlowPause, type IncludableWorkflow, type ParallelBranchError, type ParallelOnFailure,
} from './patterns';

// Re-export Loop and Repeat classes (Python-parity workflow patterns)
export { Loop, loop as loopPattern, type LoopConfig, type LoopResult } from './loop';
export { Repeat, repeat as repeatPattern, type RepeatConfig, type RepeatResult, type RepeatContext } from './repeat';

// Control-flow patterns (Python parity: If/when/if_, Parallel, Route, Include).
// The `If` and `when` names are owned by these classes; the older callback
// helpers live on as `ifThen` and `whenValue` below.
export {
  If, Parallel, Route, Include, Pause, pause,
  when, if_, ifStep, include, routePattern, parallelPattern,
  MAX_NESTING_DEPTH, DEFAULT_MAX_PARALLEL_WORKERS, PARALLEL_ON_FAILURE_MODES,
  WorkflowStepError, NestingDepthError, evaluateWorkflowCondition, substituteWorkflowVariables,
  setRecipeResolver, getRecipeResolver, isControlFlowPattern,
  type FlowStep, type AgentLikeStep, type IncludableWorkflow, type RecipeResolver,
  type ParallelOnFailure, type ParallelBranchError, type PauseConfig, type FlowPause,
} from './patterns';

export type { FlowEvent, FlowEventSource, FlowHistoryEntry, FlowResult } from './flow-run';
export type { WorkflowGraph, WorkflowGraphEdge, WorkflowGraphNode } from './flow-graph';
export type { StepCacheEntry, StepCacheProtocol } from './step-cache';

export type StepStatus = 'pending' | 'running' | 'completed' | 'failed' | 'skipped';

export interface StepResult<T = any> {
  stepId: string;
  stepName: string;
  status: StepStatus;
  output?: T;
  /** The checked answer of a `Task({ description, agent, output: schema })`, whose `output` is the text. */
  value?: any;
  error?: Error;
  duration: number;
  startedAt: number;
  completedAt?: number;
  /** The step did not run: its output came from the `cache` of the flow. */
  cached?: true;
}

export interface WorkflowContext {
  workflowId: string;
  stepResults: Map<string, StepResult>;
  metadata: Record<string, any>;
  /** The original input handed to `AgentFlow.run()` (Python: WorkflowContext.input). */
  input?: any;
  /** Aborts when the run is cancelled. Pass it to what a step waits for, such as `fetch`. */
  signal?: AbortSignal;
  /** The output of the step with that name, else the variable with that name. In a YAML file, the name of an agent gives its last answer. */
  get<T = any>(name: string): T | undefined;
  set(key: string, value: any): void;
}

export type StepFunction<TInput = any, TOutput = any> = (
  input: TInput,
  context: WorkflowContext
) => Promise<TOutput> | TOutput;

/**
 * Context configuration - controls how step accesses and modifies context
 */
export interface StepContextConfig {
  /** Get context from specific step(s) */
  contextFrom?: string | string[];
  /** Retain full context from previous steps */
  retainFullContext?: boolean;
  /** Additional context variables to inject */
  inject?: Record<string, any>;
}

/**
 * Output configuration - controls where step output goes
 */
export interface StepOutputConfig {
  /** Store output in this context variable */
  outputVariable?: string;
  /** Write the output to this file, inside the project folder. `{{name}}` in the path is filled in. */
  outputFile?: string;
  /** Make the folder of `outputFile` when it does not exist. */
  createDirectory?: boolean;
  /** Parse output as JSON */
  outputJson?: boolean;
  /** Transform output before storing */
  transform?: (output: any) => any;
}

/**
 * Execution configuration - controls how step executes
 */
export interface StepExecutionConfig {
  /** Run asynchronously (non-blocking) */
  async?: boolean;
  /** Enable quality check after execution */
  qualityCheck?: boolean | ((output: any) => boolean | Promise<boolean>);
  /** Rerun if quality check fails */
  rerun?: boolean;
  /** Maximum rerun attempts */
  maxRerunAttempts?: number;
  /** Delay between retries in ms */
  retryDelay?: number;
}

/**
 * Routing configuration - controls workflow branching
 */
export interface StepRoutingConfig {
  /** Name of the step to go to instead of the one after this; the flow carries on from there. Of several names, the first is taken (as in Python). */
  nextSteps?: string | string[];
  /** Condition for branching */
  branchCondition?: (output: any, context: WorkflowContext) => string | string[] | null;
  /** The step to go to when nothing above chose one */
  skipTo?: string;
  /** Early exit condition */
  exitIf?: (output: any, context: WorkflowContext) => boolean;
}

export interface TaskConfig<TInput = any, TOutput = any> {
  name: string;
  execute: StepFunction<TInput, TOutput>;
  /** `false` skips the step. `input` is what the step would be given. */
  condition?: (context: WorkflowContext, input?: any) => boolean;
  /** What a failure does once `maxRetries` is used up: `skip` goes on with the next step. `fail` does not retry. */
  onError?: 'fail' | 'skip' | 'retry';
  maxRetries?: number;
  timeout?: number;
  // Enhanced configurations
  context?: StepContextConfig;
  output?: StepOutputConfig;
  execution?: StepExecutionConfig;
  routing?: StepRoutingConfig;
}

/**
 * Workflow Step - Enhanced with Python-parity configuration
 */
export class Task<TInput = any, TOutput = any> {
  private _id?: string;
  /** Made at the first use: Cloudflare Workers have no random values while a module loads. */
  get id(): string { return (this._id ??= randomUUID()); }
  readonly name: string;
  readonly execute: StepFunction<TInput, TOutput>;
  readonly condition?: (context: WorkflowContext, input?: any) => boolean;
  readonly onError: 'fail' | 'skip' | 'retry';
  readonly maxRetries: number;
  readonly timeout?: number;
  // Enhanced configurations
  readonly contextConfig?: StepContextConfig;
  readonly outputConfig?: StepOutputConfig;
  readonly executionConfig?: StepExecutionConfig;
  readonly routingConfig?: StepRoutingConfig;

  constructor(config: TaskConfig<TInput, TOutput>) {
    this.name = config.name;
    this.execute = config.execute;
    this.condition = config.condition;
    this.onError = config.onError || 'fail';
    this.maxRetries = config.maxRetries || 0;
    this.timeout = config.timeout;
    // Enhanced configurations
    this.contextConfig = config.context;
    this.outputConfig = config.output;
    this.executionConfig = config.execution;
    this.routingConfig = config.routing;
  }

  /**
   * Get input based on context configuration
   */
  private getInputFromContext(defaultInput: TInput, context: WorkflowContext): TInput {
    if (!this.contextConfig) return defaultInput;

    // Inject additional context
    for (const [key, value] of Object.entries(this.contextConfig.inject ?? {})) context.set(key, value);

    // Handle contextFrom
    if (this.contextConfig.contextFrom) {
      const sources = Array.isArray(this.contextConfig.contextFrom)
        ? this.contextConfig.contextFrom
        : [this.contextConfig.contextFrom];

      if (sources.length === 1) {
        return context.get(sources[0]) ?? defaultInput;
      }

      // Combine multiple sources
      const combined: any = {};
      for (const src of sources) {
        const value = context.get(src);
        if (value !== undefined) {
          combined[src] = value;
        }
      }
      return Object.keys(combined).length > 0 ? combined : defaultInput;
    }

    return defaultInput;
  }

  /**
   * Store output based on output configuration
   */
  private async storeOutput(output: TOutput, context: WorkflowContext): Promise<TOutput> {
    if (!this.outputConfig) return output;

    let finalOutput = output;

    // Transform output
    if (this.outputConfig.transform) {
      finalOutput = this.outputConfig.transform(output);
    }

    // Parse as JSON if requested
    if (this.outputConfig.outputJson && typeof finalOutput === 'string') {
      try {
        finalOutput = JSON.parse(finalOutput);
      } catch {
        // Keep original if not valid JSON
      }
    }

    // Store in context variable
    if (this.outputConfig.outputVariable) {
      context.set(this.outputConfig.outputVariable, finalOutput);
    }

    if (this.outputConfig.outputFile) {
      const { saveStepOutput } = await import('./step-file');
      await saveStepOutput(this.name, this.outputConfig, finalOutput, context);
    }

    return finalOutput;
  }

  /**
   * Determine next step based on routing configuration
   */
  getNextSteps(output: TOutput, context: WorkflowContext): string[] | null {
    if (!this.routingConfig) return null;

    // Check exit condition
    if (this.routingConfig.exitIf?.(output, context)) {
      return []; // Empty array signals exit
    }

    // Check branch condition
    if (this.routingConfig.branchCondition) {
      const next = this.routingConfig.branchCondition(output, context);
      if (next !== null) {
        return Array.isArray(next) ? next : [next];
      }
    }

    // Return configured next steps
    if (this.routingConfig.nextSteps) {
      return Array.isArray(this.routingConfig.nextSteps)
        ? this.routingConfig.nextSteps
        : [this.routingConfig.nextSteps];
    }

    return this.routingConfig.skipTo ? [this.routingConfig.skipTo] : null;
  }

  /** @param execute - @internal What to run in place of `execute`. */
  async run(input: TInput, context: WorkflowContext, execute?: StepFunction<TInput, TOutput>): Promise<StepResult<TOutput>> {
    const startedAt = Date.now();

    // Check condition
    if (this.condition && !this.condition(context, input)) {
      return {
        stepId: this.id,
        stepName: this.name,
        status: 'skipped',
        duration: 0,
        startedAt,
        completedAt: Date.now(),
      };
    }

    // Get input from context configuration
    const actualInput = this.getInputFromContext(input, context);

    let lastError: Error | undefined;
    let attempts = 0;
    const maxAttempts = this.executionConfig?.rerun
      ? (this.executionConfig.maxRerunAttempts ?? this.maxRetries)
      : this.maxRetries;
    const retryDelay = this.executionConfig?.retryDelay ?? 0;

    while (attempts <= maxAttempts) {
      attempts++;
      try {
        const output = await this.executeWithTimeout(actualInput, context, execute);

        // Quality check if configured
        if (this.executionConfig?.qualityCheck) {
          const isQualityOk = typeof this.executionConfig.qualityCheck === 'function'
            ? await this.executionConfig.qualityCheck(output)
            : true;

          if (!isQualityOk && this.executionConfig.rerun && attempts <= maxAttempts) {
            throwIfCancelled(context.signal); // an async check may outlast the run
            noteRetry(context, attempts, 'the quality check did not pass');
            if (retryDelay > 0) await wait(retryDelay, context.signal);
            continue; // Rerun
          }
        }

        // Store output according to configuration
        const finalOutput = await this.storeOutput(output, context);
        const completedAt = Date.now();

        return {
          stepId: this.id,
          stepName: this.name,
          status: 'completed',
          output: finalOutput,
          duration: completedAt - startedAt,
          startedAt,
          completedAt,
        };
      } catch (error: any) {
        lastError = error;
        // Its question stays open, so the step is neither run again nor skipped.
        if (isSuspended(error)) break;

        if (this.onError === 'skip' && (attempts > maxAttempts || ranOutOfTime(error)) && !context.signal?.aborted) {
          return {
            stepId: this.id,
            stepName: this.name,
            status: 'skipped',
            error: lastError,
            duration: Date.now() - startedAt,
            startedAt,
            completedAt: Date.now(),
          };
        }

        // An agent that ran out of its own time is not run a second time.
        if (this.onError === 'fail' || attempts > maxAttempts || ranOutOfTime(error) || context.signal?.aborted) {
          break;
        }

        noteRetry(context, attempts, error instanceof Error ? error.message : String(error));
        if (retryDelay > 0) await wait(retryDelay, context.signal);
      }
    }

    return {
      stepId: this.id,
      stepName: this.name,
      status: 'failed',
      error: lastError,
      duration: Date.now() - startedAt,
      startedAt,
      completedAt: Date.now(),
    };
  }

  private async executeWithTimeout(
    input: TInput, context: WorkflowContext, execute: StepFunction<TInput, TOutput> = (given, scope) => this.execute(given, scope),
  ): Promise<TOutput> {
    if (!this.timeout) {
      return execute(input, context);
    }

    const link = linkAbortSignal(context.signal);
    const late = () => {
      const error = new Error(`Step ${this.name} timed out after ${this.timeout}ms`);
      expectAbort(error);
      // Once the step has failed with this error, what is still at work in it stops.
      queueMicrotask(() => link.abort(error));
      return error;
    };
    try {
      return await withinTime(Promise.resolve(execute(input, withStepSignal(context, link.signal))), this.timeout, late);
    } finally {
      link.unlink();
    }
  }
}

/**
 * Create a workflow context
 */
function createContext(workflowId: string): WorkflowContext {
  const stepResults = new Map<string, StepResult>();
  const metadata: Record<string, any> = {};

  const context: WorkflowContext = {
    workflowId,
    stepResults,
    metadata,
    get<T = any>(name: string): T | undefined {
      return valueOf<T>(context, name);
    },
    set(key: string, value: any): void {
      metadata[key] = value;
      noteWrite(context, key);
    },
  };
  return context;
}

/**
 * Options accepted by `AgentFlow.run()`.
 */
export interface AgentFlowRunOptions {
  /** Seed values for `context.metadata` (Python: Workflow.variables). */
  variables?: Record<string, any>;
  /** The same as `variables`, which wins when both name a value. */
  metadata?: Record<string, any>;
  /** Cancels the run when it aborts: `run()` rejects and the agents at work stop. */
  signal?: AbortSignal;
  /** Data for the pause at which the flow waits, as {@link AgentFlow.answer} gives it. For `streamEvents()`. */
  answer?: PauseAnswer;
  /**
   * Save the run here after each step, so that {@link AgentFlow.resume} can go on with it
   * after a failure or in another process. Needs a `runId`.
   *
   * The input, the outputs and the variables are stored as plain text, so keep secrets out of
   * them. They come back as JSON gives them: a `Date` as its text, an `Error` as an empty
   * object. A value such as a `Map` or a function, or a failed write, ends the run with an error.
   */
  db?: DbAdapter;
  /** The id to save a new run under, with `db`. */
  runId?: string;
  /** The id of a saved run to go on with, with `db` and without an input: see {@link AgentFlow.resume}. */
  resume?: string;
  /**
   * Recipes/workflows already on the include stack. Set automatically when a
   * workflow is run through an `Include` step so circular includes are caught
   * across nested runs.
   */
  includeChain?: Set<unknown>;
}

/**
 * Object form of the `AgentFlow` constructor (Python: AgentFlow(name, description, steps, variables)).
 */
export interface AgentFlowConfig {
  name?: string;
  description?: string;
  steps?: FlowStep[];
  variables?: Record<string, any>;
  /** What the flow works on when `run()` is called without an input (Python: `Workflow.default_input`). */
  defaultInput?: any;
  /** Called as the flow and each of its steps start, end or fail (Python: `hooks`). */
  hooks?: WorkflowHooksConfig;
  /** Keep a record of every step of the last run for `getHistory()` (Python: `history`). */
  history?: boolean;
  /**
   * Keep what each step returned, so that a later run does not pay again for the steps
   * whose input is the same: mend what stopped the flow and call `run()` again. `true`
   * keeps it in memory, for this flow. For more than 128 steps, or several flows, give
   * `new InMemoryStepCache(size)`; to go on after a crash or a new start of the program,
   * `new FileStepCache('run.json')`; for a cache of your own, an object with `get()` and
   * `set()` (Python: `cache`). Default: off.
   *
   * A flow with a `pause()` needs one. It also holds the answers: what a full `InMemoryStepCache`
   * has dropped is done and asked again.
   *
   * A step is the same when its place in the flow, its name and what it does are the same
   * (the text of a function; the role, goal, instructions, model, tool names, `sessionId`
   * and `memory.userId` of an agent; the task), and so are its input, the input of the flow, the variables, the
   * outputs of the steps before it and what its agent was told before. The flow itself is
   * known by its `name`. Then its output, the variables it wrote and its turn in the
   * conversation of its agent are put back. **What else it did is not done again**: an
   * e-mail that a tool sent is not sent a second time. A `condition` is asked every time.
   * Only steps that completed are kept, and only results that JSON can hold. A step that
   * changes a list or object which other branches use too is not kept: let each branch
   * return what it adds.
   *
   * What a function reads from outside is not seen: two functions with the same name, text
   * and place but another captured value, or a changed agent that a function calls, count
   * as the same step. Give the step or the flow another name, or clear the cache. What the
   * answer depends on belongs into `variables`: for a flow that serves several people, who asks.
   */
  cache?: boolean | StepCacheProtocol;
}

/** How `run()`, `start()` and `answer()` end. */
export interface FlowRun<TOutput = any> {
  /** The output of the last step; `undefined` when a step failed or the flow waits. */
  output: TOutput | undefined;
  /** Every step that ended. */
  results: StepResult[];
  context: WorkflowContext;
  /** Only when the flow waits at a `pause()`: what it asks. Go on with {@link AgentFlow.answer}. */
  paused?: FlowPause;
}

/** What {@link AgentFlow} keeps of a run while it works. */
interface RunRecord {
  results: StepResult[];
  /** Where the flow waits for an answer. */
  paused?: FlowPause;
  /** What stopped the flow before its last step. */
  failure?: unknown;
  /** Where the run is saved, with `db`. */
  checkpoint?: FlowCheckpoint;
}

/** Outcome of executing one step (leaf or pattern) inside a run. */
interface NestedStepResult {
  /** Value handed to the next step. */
  output: any;
  /** Leaf StepResults produced, flattened in execution order. */
  results: StepResult[];
  /** The workflow must halt after this step (Python: on_error="stop"). */
  stop: boolean;
  /** It halts because it waits here for an answer. */
  paused?: FlowPause;
  /** It halts only because an agent gave no answer, which a `partial_ok` block may contain (Python: `no_output_stop`). */
  agentFailed?: boolean;
  /** A leaf was skipped: keep feeding the previous value forward. */
  passthrough: boolean;
  /** First error raised by a step in this subtree, if any. */
  error?: unknown;
}

/** Per-run bookkeeping shared by every nested pattern. */
interface RunState {
  originalInput: any;
  /** Recipe names / workflow objects currently being included (cycle detection). */
  visitedIncludes: Set<unknown>;
  /** Position of the step at work among the flow's own steps. */
  position: number;
  /** What the `cache` of the flow has for this run. */
  cached?: Promise<CachedRun>;
  /** The pauses of this run, when it is no included one. */
  pauses?: Pauses;
}

/** What an included flow uses of the cache around it, by the include chain it is given. */
const cachesAround = new WeakMap<Set<unknown>, CacheScope>();

/**
 * AgentFlow - Sequential pipeline execution (renamed from Workflow for Python parity)
 *
 * Steps may be `Task`s, plain functions, agents (anything with `chat()`), or
 * control-flow patterns: `If`, `Parallel`, `Route`, `Include`, `Loop`, `Repeat`.
 *
 * @example
 * ```typescript
 * import { Agent, AgentFlow } from 'praisonai';
 *
 * const researcher = new Agent({ instructions: "Research the topic" });
 * const writer = new Agent({ instructions: "Write based on research" });
 *
 * const flow = new AgentFlow("Research Pipeline")
 *   .agent(researcher, "Research AI trends")
 *   .agent(writer, "Write article based on research");
 *
 * await flow.run("AI in 2025");
 * ```
 *
 * @example Patterns
 * ```typescript
 * const flow = new AgentFlow({
 *   name: 'review',
 *   variables: { score: 90 },
 *   steps: [
 *     new Parallel([summarise, factCheck], 2, 'fail_all'),
 *     when('{{score}} > 80', [approve], [reject]),
 *   ],
 * });
 * ```
 */
export class AgentFlow<TInput = any, TOutput = any> {
  private _id?: string;
  /** Made at the first use: Cloudflare Workers have no random values while a module loads. */
  get id(): string { return (this._id ??= randomUUID()); }
  readonly name: string;
  readonly description: string;
  /** Default variables seeded into `context.metadata` on every run. */
  readonly variables: Record<string, any>;
  /** What the flow works on when `run()` is called without an input. */
  readonly defaultInput?: any;
  private readonly hooks?: WorkflowHooksConfig;
  private readonly keepsHistory: boolean = false;
  private lastHistory: FlowHistoryEntry[] = [];
  private cache?: boolean | StepCacheProtocol;
  /** What the user was told about the cache. */
  private readonly cacheWarnings = new Set<string>();
  private steps: FlowStep[] = [];
  /** Some step is a `pause()`, or includes a flow that may have one. */
  private mayPause = false;

  constructor(nameOrConfig: string | AgentFlowConfig = 'AgentFlow') {
    if (typeof nameOrConfig === 'string') {
      this.name = nameOrConfig;
      this.description = '';
      this.variables = {};
    } else {
      this.name = nameOrConfig.name ?? 'AgentFlow';
      this.description = nameOrConfig.description ?? '';
      this.variables = { ...(nameOrConfig.variables ?? {}) };
      this.defaultInput = nameOrConfig.defaultInput;
      this.hooks = nameOrConfig.hooks;
      this.keepsHistory = nameOrConfig.history ?? false;
      this.cache = checkedCache(nameOrConfig.cache);
      for (const step of nameOrConfig.steps ?? []) {
        this.addStep(step);
      }
    }
  }

  /**
   * Add a step to the workflow.
   *
   * Accepts a `TaskConfig` (wrapped in a `Task`), a ready `Task`, a function,
   * an agent, a `Task({ description, agent })`, or any control-flow pattern (`If`, `Parallel`, `Route`,
   * `Include`, `Loop`, `Repeat`).
   */
  addStep<TStepInput = any, TStepOutput = any>(config: TaskConfig<TStepInput, TStepOutput>): this;
  addStep(step: FlowStep): this;
  addStep(configOrStep: TaskConfig | FlowStep): this {
    if (AgentFlow.isRunnableStep(configOrStep)) {
      this.mayPause ||= holds(configOrStep, [Pause, Include]);
      this.steps.push(configOrStep as FlowStep);
      return this;
    }
    if (AgentFlow.isTaskConfig(configOrStep)) {
      this.steps.push(new Task(configOrStep));
      return this;
    }
    const index = this.steps.length;
    if (typeof configOrStep === 'string') {
      throw new Error(
        `Unsupported workflow step at index ${index}: a bare string ('${configOrStep}') needs an agent to run it; ` +
        'wrap it in a Task or use flow.agent(agent, action).'
      );
    }
    throw new Error(`Unsupported workflow step at index ${index}: ${describeStep(configOrStep)}`);
  }

  /** Add several steps at once (Python: AgentFlow(steps=[...])). */
  addSteps(steps: FlowStep[]): this {
    for (const step of steps) this.addStep(step);
    return this;
  }

  private static isTaskConfig(candidate: unknown): candidate is TaskConfig {
    return candidate !== null && typeof candidate === 'object' && typeof (candidate as TaskConfig).execute === 'function';
  }

  /** True for anything `run()` can execute without wrapping in a `Task` first. */
  private static isRunnableStep(candidate: unknown): boolean {
    if (typeof candidate === 'function') return true;
    if (candidate === null || typeof candidate !== 'object') return false;
    return (
      candidate instanceof Task ||
      isTeamTask(candidate) ||
      candidate instanceof Loop ||
      candidate instanceof Repeat ||
      isControlFlowPattern(candidate) ||
      candidate instanceof Pause ||
      typeof (candidate as AgentLikeStep).chat === 'function'
    );
  }

  /**
   * Add a named step: a function, or an agent, which works on what the step before returned.
   */
  step(name: string, agent: AgentLikeStep): this;
  step<TStepInput = any, TStepOutput = any>(name: string, execute: StepFunction<TStepInput, TStepOutput>): this;
  step(name: string, execute: StepFunction | AgentLikeStep): this {
    if (typeof execute === 'function' || typeof execute?.chat !== 'function') {
      return this.addStep({ name, execute: execute as StepFunction });
    }
    const task = new Task({ name, execute: (input: any, context) => chatInScope(execute, inputPrompt(input, context), context) });
    noteStepAgent(task, execute);
    return this.addStep(task);
  }

  /**
   * Add an agent step to the workflow
   *
   * @example
   * ```typescript
   * import { Agent, Workflow } from 'praisonai';
   *
   * const researcher = new Agent({ instructions: "Research the topic" });
   * const writer = new Agent({ instructions: "Write based on research" });
   *
   * const workflow = new Workflow("Research Pipeline")
   *   .agent(researcher, "Research AI trends")
   *   .agent(writer, "Write article based on research");
   *
   * await workflow.run("AI in 2025");
   * ```
   *
   * `{{name}}` in the task is replaced by the flow's variable (or the output of the
   * step) with that name, `{{input}}` by what the flow was started with, and
   * `{{previous_output}}` by the output of the step before. Without the last one,
   * that output is added at the end.
   */
  agent(agentInstance: { chat: (prompt: string) => Promise<string>; name?: string }, task?: string): this {
    const agentName = (agentInstance as any).name || 'Agent';
    const stepName = task ? `${agentName}: ${task.slice(0, 30)}...` : agentName;

    const step = new Task({
      name: stepName,
      execute: noteContents(async (input: any, context: WorkflowContext) => {
        // Build prompt from task and previous step output
        const prompt = task ? agentStepPrompt(task, input, context) : textOf(input);

        return chatInScope(agentInstance, prompt, context);
      }, { task }),
    });
    noteStepAgent(step, agentInstance);
    return this.addStep(step);
  }

  /**
   * Run the workflow
   */
  async run(
    input?: TInput,
    options: AgentFlowRunOptions = {}
  ): Promise<FlowRun<TOutput>> {
    return this.runOnce(input, options, { results: [] });
  }

  /** The same as {@link run} (Python: `start`). */
  async start(
    input?: TInput,
    options: AgentFlowRunOptions = {}
  ): Promise<FlowRun<TOutput>> {
    return this.run(input, options);
  }

  /**
   * Go on with a run that was saved with `db` and `runId`, also in another process: with a flow
   * made of the same steps, and after the last step that was saved. A step that failed or was
   * cut off runs again.
   *
   * `variables` win over the saved ones, so they can answer a step that waits for something.
   *
   * - A pattern such as `Parallel` or `Loop`, or an included flow, is one step: it runs again as a whole.
   * - An agent remembers its earlier turns only if it has its own `db` and `sessionId`.
   * - An agent without a `name` has another one in each process: name it if a later step reads its answer by name.
   * - Do not resume a run that is still at work: its steps would run twice.
   * - A flow with a `pause()` keeps its run in its `cache` instead: see {@link answer}.
   *
   * @example
   * ```typescript
   * const store = db('sqlite:./runs.db');
   * await flow.run('Draft the contract', { db: store, runId: 'contract-7' }); // a step throws: not approved yet
   * // Later, in another process:
   * const { output } = await flow.resume('contract-7', { db: store, variables: { approved: true } });
   * ```
   */
  async resume(
    runId: string,
    options: AgentFlowRunOptions = {}
  ): Promise<FlowRun<TOutput>> {
    return this.run(undefined, { ...options, resume: runId });
  }

  /**
   * Answer the `pause()` at which the flow waits, and go on from there: also days later, in another
   * process, and with a flow made anew from the same steps and the same `cache`. The steps before
   * the pause come from the cache.
   *
   * Throws, and the answer is not kept, when `data` does not fit the `output` of the pause, when
   * somebody else has answered it, when nothing waits for an answer, or when a step before it has
   * changed, so that something else would be asked now. Then `run()` tells where the flow is.
   *
   * To go on after a later step failed or the program stopped, call `run()`: the answer is kept.
   *
   * @param data - plain data, as JSON holds it.
   * @param input - what `run()` was given.
   * @param options - the `variables` that `run()` was given. `pauseId`, from `paused.id`, makes sure that
   *   an answer that comes late or twice does not count for the next pause.
   */
  async answer(data: unknown, input?: TInput, options: AgentFlowRunOptions & { pauseId?: string } = {}): Promise<FlowRun<TOutput>> {
    const { pauseId, ...rest } = options;
    const answering = { ...rest, answer: { data, pauseId } };
    shareFork(options, answering);
    return this.run(input, answering);
  }

  /**
   * Run the workflow and watch it work: each {@link FlowEvent} says which step it
   * belongs to, also what the agents say and the tools they call. The last event is
   * `finish`, `paused` or `error` and carries the {@link FlowResult}. Breaking out of the loop,
   * or `options.signal`, stops the run.
   *
   * @example
   * ```typescript
   * for await (const event of flow.streamEvents('AI in 2025')) {
   *   if (event.type === 'step_start') console.log(`\n${event.step}`);
   *   else if (event.type === 'text') process.stdout.write(event.delta);
   *   else if (event.type === 'error') console.error(event.error.message);
   * }
   * ```
   */
  streamEvents(input?: TInput, options: AgentFlowRunOptions = {}): AsyncIterable<FlowEvent> {
    return streamRun<FlowEvent>(options.signal, async (emit, signal) => {
      const record: RunRecord = { results: [] };
      let output: any;
      try {
        ({ output } = await this.runOnce(input, { ...options, signal }, record, emit));
      } catch (error) {
        record.failure = error ?? new Error('The workflow failed');
      }
      const { results, failure, paused } = record;
      if (failure === undefined && paused) {
        return emit({ type: 'paused', ...paused, result: { status: 'paused', output: undefined, results, paused } });
      }
      if (failure === undefined) {
        return emit({ type: 'finish', text: textOf(output), result: { status: 'completed', output, results } });
      }
      const error = toError(failure);
      const result: FlowResult = { status: signal.aborted ? 'cancelled' : 'failed', output: undefined, results, error: error.message };
      emit({ type: 'error', error, result });
    });
  }

  /**
   * The steps of the last run, in the order they ended, when the flow was made with
   * `history: true`; otherwise empty (Python: `get_history`).
   */
  getHistory(): FlowHistoryEntry[] {
    return this.lastHistory.map((entry) => ({ ...entry }));
  }

  /** The steps of the flow as a Mermaid flowchart, without running it (Python: `to_mermaid`). */
  async toMermaid(): Promise<string> {
    const { flowToMermaid } = await import('./flow-graph');
    return flowToMermaid(this.name, this.steps);
  }

  /** The steps of the flow as nodes and edges, as plain data, without running it (Python: `to_graph`). */
  async toGraph(): Promise<WorkflowGraph> {
    const { flowToGraph } = await import('./flow-graph');
    return flowToGraph(this.name, this.steps);
  }

  private async runOnce(
    given: TInput | undefined,
    options: AgentFlowRunOptions,
    record: RunRecord,
    emit?: (event: FlowEvent) => void
  ): Promise<FlowRun<TOutput>> {
    const isGiven = given !== undefined && (given as unknown) !== '';
    if (isGiven && options.resume !== undefined) throw new Error(`Run '${options.resume}' goes on with its own input: leave out the input to resume it.`);
    const input = (isGiven ? given : this.defaultInput ?? given) as TInput;
    const link = options.signal && linkAbortSignal(options.signal);
    try {
      const ended = await traced('workflow', this.name, () => ({
        input,
        outcome: ({ output, results }) => ({ output, failed: results[results.length - 1]?.status === 'failed' }),
      }), () => untilAborted(this.runSteps(input, options, link?.signal, record, emit), link?.signal));
      if (record.checkpoint && record.failure !== undefined) await record.checkpoint.fail(record.failure);
      return ended;
    } catch (error) {
      if (record.checkpoint) await record.checkpoint.fail(error);
      throw error;
    } finally {
      link?.unlink();
    }
  }

  private async runSteps(
    input: TInput,
    options: AgentFlowRunOptions,
    signal: AbortSignal | undefined,
    record: RunRecord,
    emit?: (event: FlowEvent) => void
  ): Promise<FlowRun<TOutput>> {
    throwIfCancelled(signal);
    const context = createContext(this.id);
    if (signal) context.signal = signal;
    shareFork(options, context);
    context.input = input;
    Object.assign(context.metadata, this.variables, options.metadata, options.variables);
    const pauses = this.mayPause || options.answer ? await this.openPauses(context, options) : undefined;
    if (options.db || options.runId !== undefined || options.resume !== undefined) {
      const { FlowCheckpoint } = await import('./flow-checkpoint');
      await FlowCheckpoint.open(this.name, this.steps, context, record, options);
    }

    const hooks = emit || this.hooks || this.keepsHistory ? await this.watch(context, emit) : undefined;
    await hooks?.started(context.input);
    try {
      const output = await this.runEach(context.input, context, options, record, pauses);
      if (record.paused && record.checkpoint) throw new Error(NO_DB);
      await pauses?.end(record.paused, record.failure);
      if (record.paused) return { output, results: record.results, context, paused: record.paused };
      await (record.failure === undefined ? hooks?.completed({ output, results: record.results }) : hooks?.failed(toError(record.failure)));
      return { output, results: record.results, context };
    } catch (error) {
      await hooks?.failed(toError(error));
      throw error;
    }
  }

  /** Report the steps of a run to its reader, the `hooks` and the history, besides what already watches it. */
  private async watch(context: WorkflowContext, emit?: (event: FlowEvent) => void): Promise<FlowHooks | undefined> {
    const { FlowHooks, historyObserver, streamObserver } = await import('./flow-run');
    const outer = watchOf(context);
    const hooks = this.hooks && new FlowHooks(this.hooks, {
      id: this.id, name: this.name, steps: this.steps.map((step, i) => (step as { name?: string }).name || `step_${i + 1}`),
    });
    const observers = [...(outer?.observers ?? [])];
    if (hooks) observers.push(hooks);
    if (this.keepsHistory) observers.push(historyObserver(this.lastHistory = []));
    if (emit) observers.push(streamObserver(emit));
    setWatch(context, { observers, emit: emit ?? outer?.emit, steps: outer?.steps ?? { count: 0 } });
    return hooks;
  }

  /** The pauses of a run that starts. A flow that another one includes uses those of that one. */
  private async openPauses(context: WorkflowContext, { includeChain, answer, ...options }: AgentFlowRunOptions): Promise<Pauses | undefined> {
    if (!answer && includeChain && cachesAround.has(includeChain)) return undefined;
    if (!this.mayPause) throw new Error(`Flow ${this.name} has no pause() to answer.`);
    if ((options.db || options.resume !== undefined) && (answer || holds(this.steps, [Pause]))) throw new Error(NO_DB);
    if (!this.cache) {
      if (answer || holds(this.steps, [Pause])) throw new Error(NEEDS_CACHE);
      return undefined;
    }
    const [{ Pauses }, { InMemoryStepCache }] = await Promise.all([import('./pause'), import('./step-cache')]);
    if (this.cache === true) this.cache = new InMemoryStepCache();
    const pauses = await Pauses.open(this.name, this.cache, context, answer);
    if (holds(this.steps, [Pause])) pauses.keepVariables(context);
    return pauses;
  }

  private async runEach(
    input: TInput, context: WorkflowContext, options: AgentFlowRunOptions, record: RunRecord, pauses?: Pauses
  ): Promise<TOutput | undefined> {
    const state: RunState = { originalInput: input, visitedIncludes: options.includeChain ?? new Set(), position: 0, pauses };
    const { checkpoint } = record;
    let { next: i, currentInput, lastOutput } = checkpoint?.start ?? { next: 0, currentInput: input as any, lastOutput: undefined as any };
    let jumps = 0;

    for (; i < this.steps.length; i++) {
      state.position = i;
      const outcome = await this.executeStep(this.steps[i], currentInput, context, 0, i, state);
      record.results.push(...outcome.results);

      if (outcome.paused) {
        record.paused = outcome.paused;
        return undefined;
      }
      if (outcome.stop) {
        record.failure = outcome.error ?? new Error('A step stopped the workflow');
        return undefined;
      }

      if (!outcome.passthrough) {
        currentInput = outcome.output;
        lastOutput = outcome.output;
        const step = this.steps[i];
        const next = step instanceof Task ? step.getNextSteps(outcome.output, context) : null;
        if (next?.length === 0) i = this.steps.length - 1;
        else if (next) {
          i = this.positionOf(next[0], (step as Task).name) - 1;
          if (++jumps > MAX_JUMPS) throw new Error(`The steps of the workflow lead back to '${next[0]}' without an end`);
        }
      }
      if (checkpoint) await checkpoint.save({ next: i + 1, currentInput, lastOutput }, state.position);
    }

    if (checkpoint) await checkpoint.complete();
    return lastOutput;
  }

  private positionOf(name: string, from: string): number {
    const position = this.steps.findIndex((step) => (step as { name?: string }).name === name);
    if (position === -1) throw new Error(`Step '${from}' leads to '${name}', which is not a step of this workflow`);
    return position;
  }

  /**
   * Get step count
   */
  get stepCount(): number {
    return this.steps.length;
  }

  // ==========================================================================
  // Step execution (Python: _execute_single_step_internal and friends)
  // ==========================================================================

  /**
   * Execute one step at a given nesting depth. Patterns recurse with depth + 1;
   * anything deeper than MAX_NESTING_DEPTH throws (Python parity).
   */
  private executeStep(
    step: FlowStep,
    input: any,
    context: WorkflowContext,
    depth: number,
    index: number,
    state: RunState
  ): Promise<NestedStepResult> {
    return tracedStep(step, index, () => this.executeStepUntraced(step, input, context, depth, index, state));
  }

  private async executeStepUntraced(
    step: FlowStep,
    input: any,
    context: WorkflowContext,
    depth: number,
    index: number,
    state: RunState
  ): Promise<NestedStepResult> {
    if (depth > MAX_NESTING_DEPTH) {
      throw new NestingDepthError();
    }
    throwIfCancelled(context.signal);

    if (step instanceof Route) return this.executeRoute(step, input, context, depth, state);
    if (step instanceof Parallel) return this.executeParallel(step, input, context, depth, state);
    if (step instanceof If) return this.executeIf(step, input, context, depth, state);
    if (step instanceof Include) return this.executeInclude(step, input, context, state);
    if (step instanceof Loop) return this.executeLoop(step, input, context, depth, state);
    if (step instanceof Repeat) return this.executeRepeat(step, input, context, depth, state);
    if (step instanceof Pause) return this.executePause(step, input, context, state);

    return this.executeLeaf(step, input, context, index, state);
  }

  /** Run `steps` one after another, chaining outputs. Stops at the first `stop`. */
  private async executeSequence(
    steps: FlowStep[],
    input: any,
    context: WorkflowContext,
    depth: number,
    state: RunState
  ): Promise<NestedStepResult> {
    const results: StepResult[] = [];
    let current = input;
    let error: unknown = undefined;

    for (let i = 0; i < steps.length; i++) {
      const outcome = await this.executeStep(steps[i], current, context, depth, i, state);
      results.push(...outcome.results);
      if (error === undefined && outcome.error !== undefined) error = outcome.error;
      if (!outcome.passthrough) current = outcome.output;
      if (outcome.stop) {
        return { output: current, results, stop: true, paused: outcome.paused, agentFailed: outcome.agentFailed, passthrough: false, error };
      }
    }

    return { output: current, results, stop: false, passthrough: false, error };
  }

  /** Normalise a leaf (Task / function / agent) and run it. Python: _normalize_single_step */
  private async executeLeaf(
    step: FlowStep,
    input: any,
    context: WorkflowContext,
    index: number,
    state: RunState
  ): Promise<NestedStepResult> {
    let checked: { value: unknown } | undefined;
    const task = this.normalizeLeaf(step, index, (value) => { checked = { value }; });
    const place = { index: state.position, total: this.steps.length, input };
    const loading = this.cachedRun(state);
    const cached = loading && await loading;
    const result = await watchedStep(context, place, task.name, agentOfStep(step), async () => {
      const ended = await (cached ? cached.run(step, task, input, context, (value) => { checked = { value }; }) : task.run(input, context));
      if (ended.status === 'completed') Object.assign(ended, checked);
      return isTeamTask(step) ? answerOf(step, ended) : ended;
    });
    // What a cancelled agent said so far is not the output of the step.
    throwIfCancelled(context.signal);
    keepResult(context, task, result);

    if (result.status === 'failed') {
      return {
        output: undefined,
        results: [result],
        stop: true,
        agentFailed: agentOfStep(step) !== undefined,
        passthrough: false,
        error: result.error ?? new Error(`Step ${task.name} failed`),
      };
    }

    if (result.status === 'skipped') {
      // onError='skip' after a failure records the error but does not halt (Python: on_error="continue").
      return { output: input, results: [result], stop: false, passthrough: true, error: result.error };
    }

    return { output: result.output, results: [result], stop: false, passthrough: false };
  }

  /** The cache of this run: that of the flow, else that of the flow that includes it, which also goes before `cache: true` of one that may pause. */
  private cachedRun(state: RunState): Promise<CachedRun> | undefined {
    const outer = cachesAround.get(state.visitedIncludes);
    // An answer often comes to a flow made anew, which has nothing in a memory of its own.
    const around = this.cache && !(this.cache === true && this.mayPause) ? undefined : outer;
    if (!this.cache && !around) return undefined;
    return (state.cached ??= import('./step-cache').then(({ CachedRun, InMemoryStepCache }) => {
      if (this.cache === true && !around) this.cache = new InMemoryStepCache();
      return new CachedRun(this.name, this.steps, this.cacheWarnings, around ?? { store: this.cache as StepCacheProtocol, pauses: outer?.pauses ?? state.pauses });
    }));
  }

  private normalizeLeaf(step: FlowStep, index: number, onValue: (value: unknown) => void): Task {
    if (step instanceof Task) return step;

    if (isTeamTask(step)) {
      return new Task({
        name: step.name || `task_${index + 1}`,
        execute: async (input: any, context) => (await import('./team-task-step')).runTeamTask(step, input, context, onValue),
        onError: step.onError === 'continue' || step.skipOnFailure ? 'skip' : 'fail',
      });
    }

    if (typeof step === 'function') {
      const fn = step as StepFunction;
      return new Task({ name: fn.name || `step_${index + 1}`, execute: fn });
    }

    if (step && typeof (step as AgentLikeStep).chat === 'function') {
      const agent = step as AgentLikeStep;
      return new Task({
        name: agent.name || `agent_${index + 1}`,
        execute: async (input: any, context) => chatInScope(agent, inputPrompt(input, context), context),
      });
    }

    // Nested pattern branches are not validated by addStep(), so guard here too.
    throw new Error(`Unsupported workflow step at index ${index}: ${describeStep(step)}`);
  }

  /** Take the answer that a pause was given, or stop here to wait for one. */
  private async executePause(step: Pause, input: any, context: WorkflowContext, state: RunState): Promise<NestedStepResult> {
    const cached = await this.cachedRun(state);
    if (!cached?.pauses) throw new Error(NEEDS_CACHE);
    const reached = await cached.pauses.reach(step, input, context, cached);
    if (!('status' in reached)) return { output: undefined, results: [], stop: true, paused: reached, passthrough: false };
    await watchedStep(context, { index: state.position, total: this.steps.length, input }, step.name, undefined, async () => reached);
    keepResult(context, step, reached);
    return { output: reached.output, results: [reached], stop: reached.status === 'failed', passthrough: false, error: reached.error };
  }

  /** Python: _execute_route */
  private async executeRoute(
    route: Route,
    previousOutput: any,
    context: WorkflowContext,
    depth: number,
    state: RunState
  ): Promise<NestedStepResult> {
    const key = routeKey(Object.keys(route.routes), previousOutput ? textOf(previousOutput).toLowerCase() : '');
    const matched = key === undefined ? route.default : route.routes[key];

    return withChoice(previousOutput, context, () => this.executeSequence(matched ?? [], previousOutput, context, depth + 1, state));
  }

  /** Python: _execute_if */
  private async executeIf(
    ifStep: If,
    previousOutput: any,
    context: WorkflowContext,
    depth: number,
    state: RunState
  ): Promise<NestedStepResult> {
    const branch = flowCondition(ifStep.condition, context, previousOutput) ? ifStep.thenSteps : ifStep.elseSteps;
    const run = () => this.executeSequence(branch, previousOutput, context, depth + 1, state);
    return /previous_output/.test(ifStep.condition) ? withChoice(previousOutput, context, run) : run();
  }

  /** Python: _execute_parallel */
  private async executeParallel(
    parallelStep: Parallel,
    previousOutput: any,
    context: WorkflowContext,
    depth: number,
    state: RunState
  ): Promise<NestedStepResult> {
    const branches = parallelStep.steps;
    const total = branches.length;
    const workers = effectiveWorkers(parallelStep.maxWorkers, total);

    const branchOutcomes: Array<NestedStepResult | undefined> = new Array(total);
    const shared = sharedAgents(branches);
    const scopes = branches.map(() => forkContext(context, shared));
    // The branches at work stop when the block gives up on them.
    const link = parallelStep.onFailure === 'fail_fast' || parallelStep.timeout !== null ? linkAbortSignal(context.signal) : undefined;
    if (link) for (const scope of scopes) scope.signal = link.signal;
    const errors: ParallelBranchError[] = [];
    let stop = false;
    let aborted = false;
    let next = 0;

    const runBranch = async (idx: number): Promise<void> => {
      let outcome: NestedStepResult | undefined;
      let branchError: unknown = undefined;
      try {
        outcome = await this.executeStep(branches[idx], previousOutput, scopes[idx], depth + 1, idx, state);
        branchError = outcome.error;
        if (outcome.stop && !outcome.agentFailed && !outcome.paused) stop = true;
      } catch (e) {
        // The nesting guard is structural, not a branch failure: always abort.
        if (e instanceof NestingDepthError) throw e;
        branchError = e;
        outcome = undefined;
      }

      if (branchError === undefined) {
        branchOutcomes[idx] = outcome;
        return;
      }

      errors.push({ step: idx, error: branchError });
      if (parallelStep.onFailure === 'fail_fast') {
        aborted = true;
        throw new WorkflowStepError(`Parallel branch ${idx} failed`, branchError, [...errors]);
      }
      // partial_ok / fail_all: keep the failed branch's leaf results, output null.
      branchOutcomes[idx] = {
        output: null,
        results: outcome?.results ?? [failedBranchResult(idx, branchError)],
        stop: outcome?.stop ?? false,
        paused: outcome?.paused,
        passthrough: false,
        error: branchError,
      };
    };

    const worker = async (): Promise<void> => {
      while (!aborted && next < total) {
        const idx = next++;
        await runBranch(idx);
      }
    };

    const work = Promise.all(Array.from({ length: workers }, () => worker()));
    try {
      await (parallelStep.timeout === null ? work : withinTime(work, parallelStep.timeout, () => {
        const running = Array.from({ length: next }, (_, idx) => idx)
          .filter((idx) => !branchOutcomes[idx] && !errors.some(({ step }) => step === idx));
        const timedOut = new Error('timeout');
        return new WorkflowStepError(
          `${total - next + running.length} parallel branch(es) timed out after ${parallelStep.timeout}ms`, timedOut,
          [...running, ...Array.from({ length: total - next }, (_, n) => next + n)].map((step) => ({ step, error: timedOut })));
      }));
    } catch (error) {
      aborted = true;
      if (link) {
        const reason = new Error('Another branch of the parallel block failed');
        expectAbort(reason);
        link.abort(reason);
      }
      throw error;
    } finally {
      link?.unlink();
    }
    throwIfCancelled(context.signal);
    mergeForks(context, scopes);

    if (errors.length > 0 && parallelStep.onFailure === 'fail_all') {
      throw new WorkflowStepError(`${errors.length} parallel branches failed`, errors[0].error, errors);
    }

    const results: StepResult[] = [];
    const outputs: any[] = [];
    for (let idx = 0; idx < total; idx++) {
      const outcome = branchOutcomes[idx];
      if (!outcome) continue;
      results.push(...outcome.results);
      outputs.push(outcome.output);
    }
    const paused = stop ? undefined : pausedIn(branchOutcomes);
    // Agents without an answer do not stop the others, unless none of the branches has one.
    const agentFailed = !stop && !paused && outputs.length > 0 && branchOutcomes.every((outcome) => outcome?.output === null || outcome?.output === undefined)
      && branchOutcomes.some((outcome) => outcome?.stop);

    context.metadata['parallel_outputs'] = outputs;
    return {
      output: combine(outputs),
      results,
      stop: stop || agentFailed || paused !== undefined,
      paused,
      agentFailed,
      passthrough: false,
      error: errors.length > 0 ? errors[0].error : undefined,
    };
  }

  /** Python: _execute_loop (driven here so nested patterns and `parallel` work). */
  private async executeLoop(
    loopStep: Loop,
    previousOutput: any,
    context: WorkflowContext,
    depth: number,
    state: RunState
  ): Promise<NestedStepResult> {
    const { resolveLoopItems } = await import('./loop-items');
    const items = await resolveLoopItems(loopStep, context);
    const total = Math.min(items.length, loopStep.config.maxIterations);
    const steps: FlowStep[] = Array.isArray(loopStep.step) ? loopStep.step : [loopStep.step];
    const varName = loopStep.config.varName;

    const outcomes: Array<NestedStepResult | undefined> = new Array(total);
    let stop = false;
    let firstError: unknown = undefined;

    const runIteration = async (i: number, scope: WorkflowContext): Promise<void> => {
      const item = items[i];
      notAwaited('onIteration', loopStep.config.onIteration(item, i, total));
      scope.metadata[varName] = item;
      scope.metadata['loopIndex'] = i;
      scope.metadata['loop_index'] = i;
      const outcome = await withItem(item, i, scope, () => this.executeSequence(steps, item, scope, depth + 1, state));
      outcomes[i] = outcome;
      if (outcome.error !== undefined) {
        if (firstError === undefined) firstError = outcome.error;
        notAwaited('onError', loopStep.config.onError(outcome.error instanceof Error ? outcome.error : new Error(String(outcome.error)), item));
      }
      if (outcome.stop && !outcome.paused) stop = true;
    };

    if (loopStep.config.parallel && total > 1) {
      const workers = effectiveWorkers(loopStep.config.maxWorkers ?? null, total);
      const scopes: WorkflowContext[] = [];
      await runPool(
        total,
        workers,
        (i) => runIteration(i, (scopes[i] = forkContext(context))),
        () => stop && !loopStep.config.continueOnError,
      );
      throwIfCancelled(context.signal);
      mergeForks(context, scopes, [varName, 'loopIndex', 'loop_index']);
    } else {
      // The names of this loop end with it, so that a loop around it reads its own item again.
      const own = [varName, 'loopIndex', 'loop_index'];
      const before = own.map((name) => [name, name in context.metadata, context.metadata[name]] as const);
      try {
        for (let i = 0; i < total; i++) {
          await runIteration(i, context);
          if (outcomes[i]?.paused || (stop && !loopStep.config.continueOnError)) break;
        }
      } finally {
        for (const [name, had, value] of before) {
          if (had) context.metadata[name] = value;
          else delete context.metadata[name];
        }
      }
    }

    const results: StepResult[] = [];
    const outputs: any[] = [];
    for (const outcome of outcomes) {
      if (!outcome) continue;
      results.push(...outcome.results);
      outputs.push(outcome.output);
    }

    context.metadata[loopStep.config.outputVariable || 'loop_outputs'] = outputs;
    const failed = stop && !loopStep.config.continueOnError;
    const paused = failed ? undefined : pausedIn(outcomes);
    return {
      output: outputs.length > 0 ? combine(outputs) : previousOutput,
      results,
      stop: failed || paused !== undefined,
      paused,
      passthrough: false,
      error: firstError,
    };
  }

  /** Python: _execute_repeat — feeds each iteration the previous iteration's output. */
  private async executeRepeat(
    repeatStep: Repeat,
    previousOutput: any,
    context: WorkflowContext,
    depth: number,
    state: RunState
  ): Promise<NestedStepResult> {
    const results: StepResult[] = [];
    const allResults: string[] = [];
    let current = previousOutput;
    let error: unknown = undefined;
    const { maxIterations, delayMs } = repeatStep.config;
    // Python: a list runs in order, once per round.
    const steps: FlowStep[] = Array.isArray(repeatStep.step) ? repeatStep.step : [repeatStep.step];

    let cached = false;
    for (let i = 0; i < maxIterations; i++) {
      if (i > 0 && delayMs > 0 && !cached) await wait(delayMs, context.signal);
      const outcome = await this.executeSequence(steps, current, context, depth + 1, state);
      results.push(...outcome.results);
      if (outcome.error !== undefined && error === undefined) error = outcome.error;
      if (outcome.stop) {
        return { output: outcome.output, results, stop: true, paused: outcome.paused, passthrough: false, error };
      }
      cached = outcome.results.length > 0 && outcome.results.every((result) => result.cached);
      current = outcome.output;
      const text = textOf(current);
      allResults.push(text);
      context.metadata['repeat_iterations'] = i + 1;
      notAwaited('onIteration', repeatStep.config.onIteration(text, i));

      const shouldStop = await repeatStep.config.until({
        lastResult: text,
        iteration: i,
        allResults: [...allResults],
        metadata: context.metadata,
        workflowContext: context,
      });
      if (shouldStop) break;
    }

    return { output: current, results, stop: false, passthrough: false, error };
  }

  /** Python: _execute_include */
  private async executeInclude(
    includeStep: Include,
    previousOutput: any,
    context: WorkflowContext,
    state: RunState
  ): Promise<NestedStepResult> {
    let workflow: IncludableWorkflow | null = includeStep.workflow;
    const label = includeStep.recipe ?? workflow?.name ?? 'workflow';

    if (!workflow) {
      const recipe = includeStep.recipe as string;
      const resolver = getRecipeResolver();
      if (!resolver) {
        throw new Error(
          `Include: cannot resolve recipe '${recipe}': no recipe resolver is registered. ` +
          'Call setRecipeResolver(recipe => AgentFlow | null) or pass the flow itself: include(null, flow).'
        );
      }
      workflow = (await resolver(recipe)) ?? null;
      if (!workflow) {
        throw new Error(`Recipe not found: ${recipe}`);
      }
    }

    const cycleKey: unknown = includeStep.recipe ?? workflow;
    if (state.visitedIncludes.has(cycleKey)) {
      throw new Error(`Circular include detected: ${label} was already included in this execution chain`);
    }
    const includeChain = new Set(state.visitedIncludes).add(cycleKey);

    let recipeInput: any = includeStep.input || previousOutput || state.originalInput;
    if (recipeInput && typeof recipeInput !== 'string') {
      recipeInput = JSON.stringify(recipeInput);
    }
    if (typeof recipeInput === 'string') {
      recipeInput = substituteWorkflowVariables(recipeInput, context.metadata, previousOutput, state.originalInput);
    }

    const nestedOptions = {
      variables: { ...context.metadata, previous_output: previousOutput },
      includeChain,
      signal: context.signal,
    };
    shareFork(context, nestedOptions);
    const cached = this.cachedRun(state);
    if (cached) cachesAround.set(includeChain, (await cached).inside(includeStep, context));
    const nested = await workflow.run(recipeInput ?? '', nestedOptions);
    if (nested.paused && !cached) throw new Error(NEEDS_CACHE);

    // Merge nested variables back into the parent (Python: {**all_variables, **result.variables}).
    mergeIncluded(context, nested.context);

    const failed = nested.results.find(r => r.status === 'failed');
    return {
      output: nested.output,
      results: nested.results,
      stop: nested.paused !== undefined || (failed !== undefined && nested.output === undefined),
      paused: nested.paused,
      passthrough: false,
      error: failed?.error,
    };
  }
}

// ---------------------------------------------------------------------------
// Execution helpers
// ---------------------------------------------------------------------------

/** How often steps may lead to another by `routing` in one run, so that a circle ends. */
const MAX_JUMPS = 1000;

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function checkedCache(cache: unknown): boolean | StepCacheProtocol {
  const { get, set } = (cache ?? {}) as Partial<StepCacheProtocol>;
  if (cache && cache !== true && (typeof get !== 'function' || typeof set !== 'function')) {
    throw new TypeError('cache must be true, or an object with get() and set().');
  }
  return (cache ?? false) as boolean | StepCacheProtocol;
}

const NEEDS_CACHE = 'A flow with pause() needs a cache, or the steps before it run again: '
  + "new AgentFlow({ cache: new FileStepCache('run.json'), … }), or --cache on the command line.";

const NO_DB = 'A flow with pause() keeps its run in its `cache`, not in a `db`: leave out `db`, `runId` and `resume`, and go on with flow.answer().';

/** Where the first of several branches or items that wait does so. */
const pausedIn = (outcomes: ReadonlyArray<NestedStepResult | undefined>): FlowPause | undefined => outcomes.find((outcome) => outcome?.paused)?.paused;

const toError = (error: unknown): Error => (error instanceof Error ? error : new Error(String(error)));

/** What the next step is given of several outputs. A branch or item that failed has none. */
const combine = (outputs: any[]): string =>
  outputs.filter((output) => output !== null && output !== undefined).map(textOf).join('\n---\n');

function wait(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    const done = () => {
      clearTimeout(timer);
      signal?.removeEventListener('abort', done);
      resolve();
    };
    const timer = setTimeout(done, timerDelay(ms));
    if (signal?.aborted) done();
    else signal?.addEventListener('abort', done);
  });
}

async function withinTime<T>(work: Promise<T>, ms: number, late: () => Error): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      work,
      new Promise<never>((_, reject) => { timer = setTimeout(() => reject(late()), timerDelay(ms)); }),
    ]);
  } finally {
    clearTimeout(timer);
  }
}

/** `text` without the Markdown or quotes around it, with and without a last `.` or `!`. */
function labelForms(text: string): string[] {
  const end = /[.!]+$/;
  const wrapped = /^(\*\*|__|[`*_'"])([\s\S]+)\1$/.exec(text.replace(end, '').trim());
  const label = wrapped ? wrapped[2].trim() : text;
  return [label, label.replace(end, '').trim()];
}

/**
 * The route an answer chooses (Python: `_execute_route`): the one it names as a label,
 * alone, on its first line or before a colon, else the first one it mentions as a word.
 *
 * @param answer - in lower case.
 */
function routeKey(keys: string[], answer: string): string | undefined {
  const routes = keys.filter((key) => key !== 'default');
  const whole = answer.trim();
  const firstLine = whole.split(/\r?\n/, 1)[0].trim();
  const prefix = firstLine.split(':', 1)[0].trim();
  for (const label of [whole, firstLine, ...labelForms(whole), ...labelForms(firstLine), prefix, ...labelForms(prefix)]) {
    const key = label && routes.find((name) => name.toLowerCase() === label);
    if (key) return key;
  }
  return routes.find((key) => new RegExp(`\\b${escapeRegExp(key.toLowerCase())}\\b`).test(answer));
}

function describeStep(step: unknown): string {
  if (step === null) return 'null';
  if (step === undefined) return 'undefined';
  if (typeof step === 'object') {
    if (typeof (step as any).description === 'string' && 'expected_output' in step) {
      return 'a Task without `execute` or `agent` (give it an agent, run it with an AgentTeam, or use flow.agent(agent, description))';
    }
    if (step instanceof Promise) return 'a Promise (parallel() and route() call plain functions at once: use new Parallel([...]) or new Route({...}) for steps)';
    const ctor = (step as any).constructor?.name;
    return ctor && ctor !== 'Object' ? ctor : 'plain object without execute()/chat()';
  }
  return typeof step;
}

function failedBranchResult(idx: number, error: unknown): StepResult {
  const now = Date.now();
  return {
    stepId: '',
    stepName: `parallel_${idx}`,
    status: 'failed',
    error: error instanceof Error ? error : new Error(String(error)),
    duration: 0,
    startedAt: now,
    completedAt: now,
  };
}

/**
 * Workflow - Silent alias for AgentFlow (backward compatibility)
 * @deprecated Use AgentFlow instead
 */
export const Workflow = AgentFlow;

/**
 * Pipeline - Silent alias for AgentFlow (backward compatibility)
 * @deprecated Use AgentFlow instead
 */
export const Pipeline = AgentFlow;

/**
 * Parallel execution helper
 */
export function parallel<T>(tasks: Array<() => Promise<T>>): Promise<T[]>;
/**
 * A step of an AgentFlow that runs agents and other steps at the same time:
 * `parallel([researcher, analyst])`. When all of them are functions, use
 * `new Parallel([...])`: the helper above calls those at once.
 */
export function parallel(steps: FlowStep[], maxWorkers?: number | null, onFailure?: ParallelOnFailure, timeout?: number | null): Parallel;
export function parallel(steps: any[], maxWorkers?: number | null, onFailure?: ParallelOnFailure, timeout?: number | null): any {
  if (maxWorkers !== undefined || onFailure !== undefined || !steps.every((step) => typeof step === 'function')) {
    return new Parallel(steps, maxWorkers, onFailure, timeout);
  }
  return Promise.all(steps.map(async (task) => task()));
}

/**
 * Route helper - Execute based on condition
 */
export function route<T>(
  conditions: Array<{ condition: () => boolean; execute: () => Promise<T> }>,
  defaultExecute?: () => Promise<T>
): Promise<T | undefined>;
/**
 * A step of an AgentFlow that chooses the next steps by the answer before it:
 * `route({ billing: [billingAgent], technical: [techAgent] }, [generalAgent])`.
 */
export function route(routes: Record<string, FlowStep[]>, defaultSteps?: FlowStep[] | null): Route;
export function route(choices: any, otherwise?: any): any {
  return Array.isArray(choices) ? firstTrue(choices, otherwise) : new Route(choices, otherwise);
}

async function firstTrue<T>(
  conditions: Array<{ condition: () => boolean; execute: () => Promise<T> }>,
  defaultExecute?: () => Promise<T>
): Promise<T | undefined> {
  for (const { condition, execute } of conditions) {
    if (condition()) {
      return execute();
    }
  }
  return defaultExecute?.();
}

/**
 * Run an agent, function or step once per item: `loop(agent, { over: 'items' }).run({ items })`.
 */
export function loop<TStep = any, TItem = any>(step: TStep, config?: LoopConfig<TItem>): Loop<TStep, TItem>;
/**
 * Loop helper - Repeat until condition
 */
export function loop<T>(
  execute: (iteration: number) => Promise<T>,
  shouldContinue: (result: T, iteration: number) => boolean,
  maxIterations?: number | { maxIterations?: number }
): Promise<T[]>;
export function loop(step: any, second?: any, third?: number | { maxIterations?: number }): any {
  const maxIterations = typeof third === 'object' && third !== null ? third.maxIterations : third;
  return typeof second === 'function' ? repeatWhile(step, second, maxIterations) : new Loop(step, second);
}

async function repeatWhile<T>(
  execute: (iteration: number) => Promise<T>,
  shouldContinue: (result: T, iteration: number) => boolean,
  maxIterations: number = 100
): Promise<T[]> {
  const results: T[] = [];
  let iteration = 0;

  while (iteration < maxIterations) {
    const result = await execute(iteration);
    results.push(result);

    if (!shouldContinue(result, iteration)) {
      break;
    }
    iteration++;
  }

  return results;
}

/**
 * Repeat helper - Execute N times
 */
export function repeat<T>(execute: (iteration: number) => Promise<T>, times: number): Promise<T[]>;
/**
 * Run an agent, function or step again and again until it is done:
 * `repeat(agent, { until: (ctx) => ctx.iteration >= 2 }).run('Improve this')`.
 */
export function repeat<TStep = any>(step: TStep, config?: RepeatConfig): Repeat<TStep>;
export function repeat(step: any, second?: any): any {
  return typeof second === 'number' ? repeatTimes(step, second) : new Repeat(step, second);
}

async function repeatTimes<T>(execute: (iteration: number) => Promise<T>, times: number): Promise<T[]> {
  const results: T[] = [];
  for (let i = 0; i < times; i++) {
    results.push(await execute(i));
  }
  return results;
}

// ============================================================================
// Python Parity: If/when Conditionals
// ============================================================================

/**
 * ifThen - Callback-style conditional execution.
 *
 * Formerly exported as `If`; that name now belongs to the `If` step class
 * (Python parity). Behaviour is unchanged.
 *
 * @example
 * ```typescript
 * import { ifThen } from 'praisonai/workflows';
 *
 * const result = await ifThen(
 *   () => userType === 'premium',
 *   async () => premiumAgent.chat(query),
 *   async () => basicAgent.chat(query)
 * );
 * ```
 */
export async function ifThen<T>(
  condition: boolean | (() => boolean) | (() => Promise<boolean>),
  thenExecute: () => Promise<T> | T,
  elseExecute?: () => Promise<T> | T
): Promise<T | undefined> {
  const conditionResult = typeof condition === 'function' 
    ? await condition() 
    : condition;
  
  if (conditionResult) {
    return thenExecute();
  } else if (elseExecute) {
    return elseExecute();
  }
  return undefined;
}

/**
 * IfConfig for declarative conditional workflows
 */
export interface IfConfig<T = any> {
  /** Condition to evaluate */
  condition: boolean | (() => boolean) | (() => Promise<boolean>);
  /** Execute if condition is true */
  then: () => Promise<T> | T;
  /** Execute if condition is false */
  else?: () => Promise<T> | T;
}

/**
 * whenValue - Pattern-matching style conditional on a value.
 *
 * Formerly exported as `when`; that name now belongs to the `when()` factory
 * that builds an `If` step (Python parity). Behaviour is unchanged.
 *
 * @example
 * ```typescript
 * import { whenValue } from 'praisonai/workflows';
 *
 * const result = await whenValue(userIntent, {
 *   'search': async () => searchAgent.chat(query),
 *   'create': async () => createAgent.chat(query),
 *   'delete': async () => deleteAgent.chat(query),
 * }, async () => defaultAgent.chat(query));
 * ```
 */
export async function whenValue<TValue, TResult>(
  value: TValue,
  cases: Record<string, () => Promise<TResult> | TResult>,
  defaultCase?: () => Promise<TResult> | TResult
): Promise<TResult | undefined> {
  const key = String(value);
  
  if (key in cases) {
    return cases[key]();
  } else if (defaultCase) {
    return defaultCase();
  }
  return undefined;
}

/**
 * WhenConfig for declarative pattern matching
 */
export interface WhenConfig<TValue = any, TResult = any> {
  /** Value to match against */
  value: TValue;
  /** Cases to match */
  cases: Record<string, () => Promise<TResult> | TResult>;
  /** Default case if no match */
  default?: () => Promise<TResult> | TResult;
}

/**
 * Switch - Multi-condition branching (Python parity)
 * 
 * @example
 * ```typescript
 * import { Switch } from 'praisonai/workflows';
 * 
 * const result = await Switch([
 *   { when: () => score > 90, then: () => 'A' },
 *   { when: () => score > 80, then: () => 'B' },
 *   { when: () => score > 70, then: () => 'C' },
 * ], () => 'F');
 * ```
 */
export async function Switch<T>(
  cases: Array<{
    when: boolean | (() => boolean) | (() => Promise<boolean>);
    then: () => Promise<T> | T;
  }>,
  defaultCase?: () => Promise<T> | T
): Promise<T | undefined> {
  for (const { when: condition, then: execute } of cases) {
    const conditionResult = typeof condition === 'function'
      ? await condition()
      : condition;
    
    if (conditionResult) {
      return execute();
    }
  }
  
  if (defaultCase) {
    return defaultCase();
  }
  return undefined;
}

/**
 * Guard - Execute only if all guards pass (Python parity)
 * 
 * @example
 * ```typescript
 * import { Guard } from 'praisonai/workflows';
 * 
 * const result = await Guard(
 *   [
 *     () => user.isAuthenticated,
 *     () => user.hasPermission('write'),
 *     () => !rateLimiter.isLimited(user.id),
 *   ],
 *   async () => agent.chat(query),
 *   async (failedGuardIndex) => `Guard ${failedGuardIndex} failed`
 * );
 * ```
 */
export async function Guard<T>(
  guards: Array<boolean | (() => boolean) | (() => Promise<boolean>)>,
  execute: () => Promise<T> | T,
  onFail?: (failedGuardIndex: number) => Promise<T> | T
): Promise<T | undefined> {
  for (let i = 0; i < guards.length; i++) {
    const guard = guards[i];
    const result = typeof guard === 'function' ? await guard() : guard;
    
    if (!result) {
      if (onFail) {
        return onFail(i);
      }
      return undefined;
    }
  }
  
  return execute();
}
