/**
 * Workflow control-flow patterns (Python parity).
 *
 * Python reference: praisonaiagents/workflows/workflows.py
 *   - Route            (decision-based branching on the previous output)
 *   - Parallel         (fan-out with a worker cap and three failure modes)
 *   - Include          (run another recipe/workflow as a step)
 *   - If / when / if_  (conditional branching on a "{{var}} > 80" string)
 *   - MAX_NESTING_DEPTH
 *
 * These classes are plain step descriptors, exactly like the Python
 * dataclasses. Execution lives in `AgentFlow.run()` (./index.ts), which walks
 * the step list and interprets each pattern.
 *
 * @example
 * ```typescript
 * import { AgentFlow, when, Parallel, Route } from 'praisonai';
 *
 * const flow = new AgentFlow({
 *   name: 'review',
 *   variables: { score: 90 },
 *   steps: [
 *     new Parallel([summariser, factChecker], 2, 'partial_ok'),
 *     when('{{score}} > 80', [approve], [reject]),
 *     new Route({ approve: [publish], reject: [revise] }),
 *   ],
 * });
 * ```
 */

import { evaluateWhen, nestedValue, valueText } from '../agent/engine/conditions';
import { isSchema } from '../schema/to-json-schema';
import type { StepResult, WorkflowContext, Task } from './index';
import type { Task as TeamTask } from '../agent/types';
import type { Loop } from './loop';
import type { Repeat } from './repeat';

// ============================================================================
// Constants
// ============================================================================

/** Maximum nesting depth for patterns (prevents runaway recursion). Python: MAX_NESTING_DEPTH = 5 */
export const MAX_NESTING_DEPTH = 5;

/** Default cap on concurrent parallel branches. Python: DEFAULT_MAX_PARALLEL_WORKERS = 3 */
export const DEFAULT_MAX_PARALLEL_WORKERS = 3;

/** Failure strategies accepted by {@link Parallel}. */
export type ParallelOnFailure = 'partial_ok' | 'fail_fast' | 'fail_all';

export const PARALLEL_ON_FAILURE_MODES: readonly ParallelOnFailure[] = ['partial_ok', 'fail_fast', 'fail_all'];

// ============================================================================
// Step typing
// ============================================================================

/** Anything with a `chat()` method (an Agent) can be used directly as a step. */
export interface AgentLikeStep {
  chat: (prompt: string, ...rest: any[]) => Promise<any> | any;
  name?: string;
}

/**
 * Minimal surface a workflow needs in order to be nested via {@link Include}.
 * `AgentFlow` satisfies it; so can any user object.
 */
export interface IncludableWorkflow {
  name?: string;
  id?: string;
  run(input: any, options?: { variables?: Record<string, any>; includeChain?: Set<unknown>; signal?: AbortSignal }): Promise<{
    output: any;
    results: StepResult[];
    context: WorkflowContext;
    /** Where it waits for an answer. The flow around it then waits there too. */
    paused?: FlowPause;
  }>;
}

/**
 * A single entry in an `AgentFlow` step list: a leaf (`Task`, function or
 * agent) or a control-flow pattern. The `Task`/`Loop`/`Repeat` references are
 * type-only imports, so this module has no runtime dependency on ./index.
 */
export type FlowStep =
  | Task
  | TeamTask
  | Loop
  | Repeat
  | If
  | Parallel
  | Route
  | Include
  | Pause
  | AgentLikeStep
  | ((input: any, context: WorkflowContext) => any);

// ============================================================================
// Errors
// ============================================================================

/** One failed branch of a {@link Parallel} block. */
export interface ParallelBranchError {
  /** Index of the branch in `Parallel.steps`. */
  step: number;
  error: unknown;
}

/**
 * Raised when a workflow step fails in a way that must abort the run
 * (`Parallel` with `fail_fast` / `fail_all`).
 * Python: WorkflowStepError(message, cause=None, errors=None)
 */
export class WorkflowStepError extends Error {
  readonly cause?: unknown;
  readonly errors: ParallelBranchError[];

  constructor(message: string, cause?: unknown, errors: ParallelBranchError[] = []) {
    super(message);
    this.name = 'WorkflowStepError';
    this.cause = cause;
    this.errors = errors;
  }
}

/**
 * Raised when patterns nest deeper than {@link MAX_NESTING_DEPTH}. Unlike an
 * ordinary branch failure this always aborts the run — a `Parallel` block
 * never records it as a partial result.
 */
export class NestingDepthError extends Error {
  constructor(message?: string) {
    super(message ?? `Maximum nesting depth (${MAX_NESTING_DEPTH}) exceeded. Simplify your workflow or reduce pattern nesting.`);
    this.name = 'NestingDepthError';
  }
}

// ============================================================================
// Route
// ============================================================================

/**
 * Decision-based branching. Routes to different steps based on the previous
 * step's output (word-boundary, case-insensitive key match; `default` otherwise).
 *
 * Python: Route(routes, default=None)
 */
export class Route {
  readonly routes: Record<string, FlowStep[]>;
  /** Steps taken when no key matches. Falls back to `routes.default`, then `[]`. */
  readonly default: FlowStep[];

  constructor(routes: Record<string, FlowStep[]>, defaultSteps: FlowStep[] | null = null) {
    this.routes = routes ?? {};
    // Python: `default or routes.get("default", [])` — an empty list also falls through.
    this.default = defaultSteps && defaultSteps.length > 0
      ? defaultSteps
      : (this.routes['default'] ?? []);
  }
}

// ============================================================================
// Parallel
// ============================================================================

/**
 * Execute multiple steps concurrently and combine their outputs.
 *
 * Failure strategies (Python parity):
 * - `partial_ok` (default): run every branch, and go on without an agent that gave no answer: it is `null` in
 *   `parallel_outputs` and left out of the combined text. As everywhere in a flow, a function or `Task` that throws
 *   still ends the flow once the other branches are done, unless it may fail:
 *   `new Task({ name, execute, onError: 'skip' })`. When no branch has an answer, the flow ends too
 * - `fail_fast`: stop scheduling new branches and throw on the first failure
 * - `fail_all`: wait for every branch, then throw if any failed
 *
 * Python: Parallel(steps, max_workers=None, on_failure="partial_ok", timeout=None)
 */
export class Parallel {
  readonly steps: FlowStep[];
  /** Cap on concurrent branches. `null` = min(DEFAULT_MAX_PARALLEL_WORKERS, steps.length). */
  readonly maxWorkers: number | null;
  readonly onFailure: ParallelOnFailure;
  /** Milliseconds the whole block may take before it throws. `null` = no limit. (Python counts in seconds.) */
  readonly timeout: number | null;

  constructor(
    steps: FlowStep[],
    maxWorkers: number | null = null,
    onFailure: ParallelOnFailure = 'partial_ok',
    timeout: number | null = null
  ) {
    if (!PARALLEL_ON_FAILURE_MODES.includes(onFailure)) {
      throw new Error(
        `Invalid onFailure='${onFailure}'. Must be one of ${JSON.stringify(PARALLEL_ON_FAILURE_MODES)}. ` +
        'See Parallel docstring for semantics.'
      );
    }
    if (timeout !== null && !(timeout > 0)) {
      throw new Error(`Invalid timeout=${timeout}. Must be a positive number of milliseconds, or null for no limit.`);
    }
    this.steps = steps ?? [];
    this.maxWorkers = maxWorkers;
    this.onFailure = onFailure;
    this.timeout = timeout;
  }
}

// ============================================================================
// Include
// ============================================================================

/**
 * Include another recipe or workflow as a workflow step.
 *
 * A `recipe` string is resolved through the resolver registered with
 * {@link setRecipeResolver}; a `workflow` instance is run directly.
 *
 * Python: Include(recipe=None, workflow=None, input=None)
 */
export class Include {
  readonly recipe: string | null;
  readonly workflow: IncludableWorkflow | null;
  /** Input override; supports `{{var}}`, `{{previous_output}}` and `{{input}}`. */
  readonly input: string | null;

  constructor(
    recipe: string | null = null,
    workflow: IncludableWorkflow | null = null,
    input: string | null = null
  ) {
    if (recipe == null && workflow == null) {
      throw new Error("Either 'recipe' or 'workflow' must be provided");
    }
    this.recipe = recipe;
    this.workflow = workflow;
    this.input = input;
  }
}

/**
 * Resolves a recipe name to a runnable workflow. Return `null`/`undefined`
 * when the recipe is unknown.
 */
export type RecipeResolver = (
  recipe: string
) => IncludableWorkflow | null | undefined | Promise<IncludableWorkflow | null | undefined>;

let recipeResolver: RecipeResolver | null = null;

/**
 * Register the resolver used by {@link Include} steps that name a `recipe`.
 * Pass `null` to clear it. Without a resolver, running such a step throws.
 */
export function setRecipeResolver(resolver: RecipeResolver | null): void {
  recipeResolver = resolver;
}

/** The currently registered recipe resolver, if any. */
export function getRecipeResolver(): RecipeResolver | null {
  return recipeResolver;
}

// ============================================================================
// If
// ============================================================================

/**
 * Conditional branching. Evaluates `condition` against the workflow variables
 * and runs `thenSteps` or `elseSteps`. The `{{ }}` can be left out: `score > 80`.
 *
 * Supported condition formats (see {@link evaluateWorkflowCondition}):
 * - Numeric comparison: "{{var}} > 80", "{{var}} >= 50", "{{var}} < 10"
 * - String equality:    "{{var}} == approved", "{{var}} != rejected"
 * - Contains check:     "error in {{message}}", "{{status}} contains success"
 * - Boolean:            "{{flag}}" (truthy check)
 * - Nested property:    "{{item.score}} >= 60"
 *
 * Python: If(condition, then_steps, else_steps=None)
 */
export class If {
  readonly condition: string;
  readonly thenSteps: FlowStep[];
  readonly elseSteps: FlowStep[];

  constructor(condition: string, thenSteps: FlowStep[], elseSteps: FlowStep[] | null = null) {
    this.condition = condition;
    this.thenSteps = thenSteps ?? [];
    this.elseSteps = elseSteps ?? [];
  }
}

// ============================================================================
// Pause
// ============================================================================

export interface PauseConfig {
  /** The name of the step. The data that comes in is found under it: `context.get('check')`, `{{check.ok}}`. */
  name: string;
  /**
   * What is asked, for the person or program that answers. A text may hold `{{previous_output}}`,
   * `{{input}}` and variables. Default: what the step is given, as text.
   */
  message?: string | ((input: any, context: WorkflowContext) => string | Promise<string>);
  /** What the data must look like: a zod schema, another Standard Schema or a JSON Schema. Default: any plain data. */
  output?: unknown;
}

/** The pause at which a flow waits. */
export interface FlowPause {
  /** Name of the pause step. */
  step: string;
  message: string;
  /** Tells this pause from every other one, for example those of the other rounds of a loop. */
  id: string;
}

/** A step at which the flow stops until `flow.answer(data, input)` brings the data. */
export class Pause {
  readonly name: string;
  readonly message: PauseConfig['message'];
  readonly output?: unknown;

  constructor({ name, message, output }: PauseConfig) {
    if (typeof name !== 'string' || !name) throw new TypeError('pause() needs a name.');
    if (output !== undefined && !isSchema(output)) {
      throw new TypeError(`The output of the pause "${name}" must be a zod schema, another Standard Schema or a JSON Schema.`);
    }
    this.name = name;
    this.message = message;
    this.output = output;
  }
}

/**
 * A step that waits for a person or for something outside, also for days. The run ends there with
 * `paused`; {@link AgentFlow.answer} goes on, in any process that has the same `cache`. The data
 * is the output of the step. The flow needs a `cache`, or the steps before it would run again.
 *
 * @example
 * ```typescript
 * const flow = new AgentFlow({
 *   name: 'invoice', cache: new FileStepCache('invoice-42.json'),
 *   steps: [draft, pause({ name: 'check', message: (text) => `Send this?\n${text}`, output: z.object({ ok: z.boolean() }) }), send],
 * });
 * const first = await flow.start('invoice 42');   // { paused: { step: 'check', message: 'Send this?…', id }, output: undefined, … }
 * const done = await flow.answer({ ok: true }, 'invoice 42');
 * ```
 */
export function pause(config: PauseConfig): Pause {
  return new Pause(config);
}

// ============================================================================
// Convenience factories (Python: route(), parallel(), include(), when(), if_())
// ============================================================================

/** Create a routing decision point. Python: route(routes, default=None) */
export function routePattern(routes: Record<string, FlowStep[]>, defaultSteps: FlowStep[] | null = null): Route {
  return new Route(routes, defaultSteps);
}

/** Execute steps in parallel. Python: parallel(steps, max_workers=None, on_failure="partial_ok") */
export function parallelPattern(
  steps: FlowStep[],
  maxWorkers: number | null = null,
  onFailure: ParallelOnFailure = 'partial_ok',
  timeout: number | null = null
): Parallel {
  return new Parallel(steps, maxWorkers, onFailure, timeout);
}

/** Include another recipe or workflow as a step. Python: include(recipe=None, workflow=None, input=None) */
export function include(
  recipe: string | null = null,
  workflow: IncludableWorkflow | null = null,
  input: string | null = null
): Include {
  return new Include(recipe, workflow, input);
}

/**
 * Create a conditional branching step (preferred spelling).
 * Python: when(condition, then_steps, else_steps=None)
 */
export function when(condition: string, thenSteps: FlowStep[], elseSteps: FlowStep[] | null = null): If {
  return new If(condition, thenSteps, elseSteps);
}

/** Alias for {@link when}. Python: if_(condition, then_steps, else_steps=None) */
export function if_(condition: string, thenSteps: FlowStep[], elseSteps: FlowStep[] | null = null): If {
  return new If(condition, thenSteps, elseSteps);
}

/** Alias for {@link if_} with a JS-friendly name. */
export const ifStep = if_;

// ============================================================================
// Conditions and variables
// ============================================================================

/**
 * Evaluate a condition written as text: `{{score}} > 80`, `score > 80`,
 * `{{kind}} == bug`, `{{answer}} contains yes`, `{{premium}}`. What cannot be
 * read is `false`.
 *
 * Python: praisonaiagents.conditions.evaluator.evaluate_condition(condition, variables, previous_output)
 */
export function evaluateWorkflowCondition(
  condition: string,
  variables: Record<string, any>,
  previousOutput: any = null
): boolean {
  return evaluateWhen(condition, variables, previousOutput);
}

/**
 * Substitute `{{var}}`, `{{nested.path}}`, `{{previous_output}}` and `{{input}}`
 * in a template string. Unknown placeholders are left untouched (Python parity:
 * only keys present in `variables` are replaced).
 */
export function substituteWorkflowVariables(
  template: string,
  variables: Record<string, any>,
  previousOutput: any = null,
  input: any = null
): string {
  if (typeof template !== 'string') return template as any;
  const vars = variables ?? {};
  return template.replace(/\{\{([^}]+)\}\}/g, (placeholder, rawName: string) => {
    const name = rawName.trim();
    if (name === 'previous_output') {
      if (previousOutput !== null && previousOutput !== undefined) return valueText(previousOutput);
      if (vars.previous_output !== undefined) return valueText(vars.previous_output);
      return placeholder;
    }
    if (name === 'input') {
      if (input !== null && input !== undefined) return valueText(input);
      if (vars.input !== undefined) return valueText(vars.input);
      return placeholder;
    }
    const value = name.includes('.') ? nestedValue(name, vars) : vars[name];
    return value === undefined ? placeholder : valueText(value);
  });
}

/** True when `step` is one of the pattern descriptors defined in this module. */
export function isControlFlowPattern(step: unknown): step is If | Parallel | Route | Include {
  return step instanceof If || step instanceof Parallel || step instanceof Route || step instanceof Include;
}
