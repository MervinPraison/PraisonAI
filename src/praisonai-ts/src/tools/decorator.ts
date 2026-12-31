/**
 * Tool Decorator and Registry - Type-safe tool creation and management
 *
 * Python parity with praisonaiagents/tools/decorator.py `tool()`.
 */

import { askWhenNeeded } from '../agent/features/approval-gate';
import { isSuspended } from '../agent/run-suspended';
import { approvedArguments } from '../ai/tool-approval';
import { timerDelay } from '../utils/timers';
import {
  INPUT,
  OUTPUT,
  buildToolGuardrails,
  toolGuardrailDenial,
  type ToolGuardrailChain,
  type ToolGuardrailSpec,
} from '../guardrails/tool-guardrails';
import { ToolValidationError } from './base';
import { toToolParameters } from '../schema/to-json-schema';
import { checkArguments } from '../schema/check-arguments';
import { describeFunction } from './from-function';
import type { Infer, InputOf, NotASchema, Schema, Written } from './infer';

export interface ToolParameters {
  type: 'object';
  properties: Record<string, {
    type: string;
    description?: string;
    enum?: string[];
    default?: any;
  }>;
  required?: string[];
}

/** Risk levels accepted by `approval` / `requiresApproval`, mirroring Python's `_VALID_RISK_LEVELS`. */
export const VALID_RISK_LEVELS = ['critical', 'high', 'medium', 'low'] as const;
export type RiskLevel = typeof VALID_RISK_LEVELS[number];

/** Default retryable error classes, mirroring Python `RetryPolicy.retry_on`. */
export const DEFAULT_RETRY_ON = ['timeout', 'rate_limit', 'connection_error'] as const;

/**
 * Retry configuration for tool execution with exponential backoff.
 * Python parity with praisonaiagents/tools/retry.py `RetryPolicy`.
 */
export interface RetryPolicy {
  /** Total attempts including the first (default 3). */
  maxAttempts?: number;
  /** Multiplier applied per attempt (default 2.0). */
  backoffFactor?: number;
  /** Delay before the first retry in ms (default 1000). */
  initialDelayMs?: number;
  /** Upper bound on any delay in ms (default 30000). */
  maxDelayMs?: number;
  /** Error classes that trigger a retry (default timeout, rate_limit, connection_error). */
  retryOn?: string[];
  /** Randomise each delay by +/- jitterFactor (default false). */
  jitter?: boolean;
  /** Jitter amplitude as a fraction of the delay (default 0.25). */
  jitterFactor?: number;
}

export interface ToolConfig<TParams = any, TResult = any> {
  name: string;
  description?: string;
  parameters?: ToolParameters | any; // Support Zod schemas
  category?: string;
  execute: (params: TParams, context?: ToolContext) => Promise<TResult> | TResult;
  /** Python parity: version (str, default "1.0.0"). */
  version?: string;
  /** Python parity: availability (Optional[Callable[[], tuple[bool, str]]], default None). Returns [isAvailable, reason]; unavailable tools are left out of registry definitions. */
  availability?: () => [boolean, string];
  /** Python parity: dynamic_schema_overrides (Optional[Callable[[Dict[str, Any]], Dict[str, Any]]], default None). Applied to the parameters schema whenever a definition is produced. */
  dynamicSchemaOverrides?: (schema: ToolParameters) => ToolParameters;
  /** Python parity: retry_policy (Optional[Any], default None). Exponential-backoff retries around execute(). */
  retryPolicy?: RetryPolicy;
  /** Python parity: approval (Optional[Union[bool, str]], default None). `true` = "high" risk; a risk level string sets it explicitly. Gated through the global ApprovalManager. */
  approval?: boolean | RiskLevel | string;
  /** Python parity: requires_approval (Union[bool, str], default _UNSET). Deprecated alias for `approval`; `approval` wins when both are set. */
  requiresApproval?: boolean | RiskLevel | string;
  /** Python parity: to_model_output (Optional[Callable[[Any], Any]], default None). Shapes the value execute() hands to the model; executeRaw() keeps the full result. */
  toModelOutput?: (result: TResult) => unknown;
  /**
   * Python parity: restart_safe (Optional[bool], default None). Replay
   * contract for durable resume. `true` marks a read-only/idempotent tool
   * that may be re-run after a crash; `false` marks an effectful tool that
   * must never be silently re-executed on resume; `undefined` falls back to
   * the read-only name heuristic ({@link isReadOnlyToolName}). Enforced by
   * `execute()` when the context carries `resumed: true`. An Agent that goes on
   * with a run (`resumeRunId`) runs an undeclared tool again only when its name
   * also begins with `get`, `read`, `list` or `search`, and never an agent or a handoff.
   */
  restartSafe?: boolean;
  /**
   * `false` keeps calls of this tool from overlapping any other call of the
   * same round, for example when it moves a shared browser or cursor.
   */
  parallel?: boolean;
  /**
   * Python parity: input_guardrails (Optional[Any], default None). Guardrails
   * that gate THIS tool's arguments before it runs. A single guardrail or an
   * array; each entry is a function taking the arguments, or an object
   * exposing `validateToolCall()`. A blocked call returns the reason to the
   * model instead of throwing.
   */
  inputGuardrails?: ToolGuardrailSpec | ToolGuardrailSpec[];
  /**
   * Python parity: output_guardrails (Optional[Any], default None). Guardrails
   * that gate THIS tool's raw result before it re-enters the LLM context.
   */
  outputGuardrails?: ToolGuardrailSpec | ToolGuardrailSpec[];
}

export interface ToolContext {
  agentName?: string;
  sessionId?: string;
  /** Id of the run in the journal, when the Agent is `durable`, or works for a tool or a handoff of one that is. */
  runId?: string;
  signal?: AbortSignal;
  /** The model's id for this call, when an Agent runs the tool. */
  toolCallId?: string;
  /**
   * Set with `runId`. The same for every attempt at this call: hand it to a service that can tell repeated requests.
   *
   * An Agent that works for a tool or a handoff of a `durable` one is not in the journal. When that tool runs again (in
   * another attempt, or after a crash when it says `restartSafe`), such an Agent begins anew, and its model decides anew.
   * A call has its old key then when it is the same call: same tool, same arguments, same prompt, and as often before in
   * that run. One that differs in any of them has a new key and is a new request to the service. The other way round, a
   * tool that gives one Agent the same prompt twice on purpose has the same keys both times: say in the prompt what is
   * different. An Agent is known by its `name`, and one without a name by its instructions.
   */
  idempotencyKey?: string;
  /**
   * Set by a durable-resume caller when this call was in flight at the time
   * of a crash and is being replayed. Tools that are not restart-safe refuse
   * to run in that case (Python `DurableRunState.wrap_sync` gate).
   */
  resumed?: boolean;
  /** Set by an Agent whose own `approval` already let this call through, so the tool does not ask again. */
  approved?: boolean;
  /**
   * Set by an Agent: shows its model a picture along with the result. A tool can also
   * just return the picture, as `{ type: 'image', data, mimeType }`, alone or in a list.
   */
  addPicture?: (picture: { type: 'image'; data?: string; image?: string; mimeType?: string }) => void;
}

/**
 * Python parity: `ToolExecutionMixin._is_read_only_tool`. Tools whose names
 * imply mutation (write/edit/delete/create/run/exec/...) are not read-only.
 */
export function isReadOnlyToolName(name: string | undefined | null): boolean {
  if (!name) return true;
  const lower = String(name).toLowerCase();
  const writeMarkers = [
    'write', 'edit', 'append', 'delete', 'remove', 'create', 'mkdir',
    'rm', 'put', 'post', 'patch', 'update', 'insert', 'save', 'move',
    'rename', 'chmod', 'chown', 'exec', 'run', 'shell', 'bash', 'command',
    'kill', 'apply_patch', 'install', 'deploy',
  ];
  return !writeMarkers.some(marker => lower.includes(marker));
}

/**
 * Thrown when a tool that is not restart-safe is asked to re-run a call
 * that was in flight when a durable run crashed. Mirrors Python's
 * `NotSafelyResumable` result.
 */
export class ToolNotRestartSafeError extends Error {
  readonly toolName: string;
  readonly errorType = 'NotSafelyResumable';
  readonly notSafelyResumable = true;
  readonly restartSafe = false;

  constructor(toolName: string) {
    super(
      `Tool '${toolName}' was in-flight when the durable run crashed and is not declared restartSafe; ` +
        'its outcome could not be confirmed. It was not re-executed on resume to avoid a duplicate side effect. ' +
        'Reconcile the external action manually or mark the tool tool({ restartSafe: true }) if it is idempotent.'
    );
    this.name = 'ToolNotRestartSafeError';
    this.toolName = toolName;
  }
}

export interface ToolDefinition {
  name: string;
  description: string;
  parameters: ToolParameters;
  category?: string;
}

/**
 * Map an execution error onto Python's retry error classes
 * ("timeout" | "rate_limit" | "connection_error" | "unknown").
 */
export function classifyToolError(error: unknown): string {
  const err = error as { name?: string; code?: string; status?: number; message?: string } | undefined;
  const name = err?.name ?? '';
  const code = err?.code ?? '';
  const status = err?.status;
  const message = err?.message ?? String(error ?? '');
  if (name === 'AbortError' || name === 'TimeoutError' || code === 'ETIMEDOUT' || /time(d)?[ -]?out/i.test(message)) {
    return 'timeout';
  }
  if (status === 429 || /rate.?limit|too many requests/i.test(message)) {
    return 'rate_limit';
  }
  if (/^E(CONN|NOTFOUND|AI_AGAIN|PIPE|HOSTUNREACH)/.test(code) || /network|fetch failed|connection/i.test(message)) {
    return 'connection_error';
  }
  return 'unknown';
}

/** Delay for `attempt` (0-based) under `policy`, mirroring Python `RetryPolicy.get_delay_ms`. */
export function retryDelayMs(policy: RetryPolicy, attempt: number): number {
  const initial = policy.initialDelayMs ?? 1000;
  const factor = policy.backoffFactor ?? 2.0;
  const max = policy.maxDelayMs ?? 30000;
  let delay = Math.min(initial * Math.pow(factor, attempt), max);
  if (policy.jitter) {
    const range = delay * (policy.jitterFactor ?? 0.25);
    delay = Math.max(0, delay + (Math.random() * 2 - 1) * range);
  }
  return delay;
}

function resolveApproval(
  approval: boolean | string | undefined,
  requiresApproval: boolean | string | undefined,
  toolName: string
): boolean | string | undefined {
  if (requiresApproval !== undefined) {
    console.warn(
      `[praisonai] tool '${toolName}': requiresApproval is deprecated; use approval to match Agent({ approval }).`
    );
  }
  const resolved = approval !== undefined ? approval : requiresApproval;
  if (typeof resolved === 'string' && !(VALID_RISK_LEVELS as readonly string[]).includes(resolved)) {
    throw new Error(
      `Invalid approval risk level '${resolved}' for tool '${toolName}'; expected one of ${VALID_RISK_LEVELS.join(', ')}`
    );
  }
  return resolved;
}

/** A value as text, to tell whether a guardrail changed it. One that cannot be read counts as changed. */
function snapshot(value: unknown): unknown {
  try {
    return JSON.stringify(value, (_, part) => {
      // Written as `{}` whatever they hold, so a change to one would not show.
      if (part instanceof Map || part instanceof Set) throw new TypeError('cannot be compared');
      return part;
    });
  } catch {
    return NaN;
  }
}

/**
 * Tool class - Represents an executable tool
 */
export class FunctionTool<TParams = any, TResult = any> {
  readonly name: string;
  readonly description: string;
  /** Base parameters schema (before dynamicSchemaOverrides). */
  readonly parameters: ToolParameters;
  /** The parameters as given: a schema object checks and types the arguments itself. */
  private readonly schema: unknown;
  readonly category?: string;
  /** Python parity: version (str, default "1.0.0"). */
  readonly version: string;
  /** Python parity: retry_policy. */
  readonly retryPolicy?: RetryPolicy;
  /** Resolved approval requirement: `undefined`/`false` = none, `true` = "high", or an explicit risk level. */
  readonly approval?: boolean | string;
  /** Python parity: restart_safe. */
  readonly restartSafe?: boolean;
  /** `false`: an Agent never runs this tool together with another call. */
  readonly parallel?: boolean;
  private readonly executeFn: (params: TParams, context?: ToolContext) => Promise<TResult> | TResult;
  private readonly availabilityFn?: () => [boolean, string];
  private readonly schemaOverride?: (schema: ToolParameters) => ToolParameters;
  private readonly toModelOutputFn?: (result: TResult) => unknown;
  /** Python parity: coerced at definition time, like `@tool(...)` does. */
  readonly inputGuardrails?: ToolGuardrailChain;
  readonly outputGuardrails?: ToolGuardrailChain;

  constructor(config: ToolConfig<TParams, TResult>) {
    this.name = config.name;
    // Python parity (`FunctionTool.__init__`: `description or func.__doc__ or
    // f"Tool: {self.name}"`). The fallback is not internal text -- it ships in
    // the tool schema the model reads, so a different wording is a different
    // prompt.
    this.description = config.description || `Tool: ${config.name}`;
    // Converted here, once, so a turn never pays for it and a bad schema fails
    // where the tool is written.
    this.parameters = toToolParameters(config.parameters, `Tool '${config.name}'`);
    this.schema = config.parameters;
    this.category = config.category;
    this.executeFn = config.execute;
    this.version = config.version ?? '1.0.0';
    this.availabilityFn = config.availability;
    this.schemaOverride = config.dynamicSchemaOverrides;
    this.retryPolicy = config.retryPolicy;
    this.approval = resolveApproval(config.approval, config.requiresApproval, config.name);
    this.toModelOutputFn = config.toModelOutput;
    this.restartSafe = config.restartSafe;
    this.parallel = config.parallel;
    // Coerce at definition time so a malformed declaration surfaces where it
    // was written, and so the per-call path is a single property read.
    this.inputGuardrails = buildToolGuardrails(config.inputGuardrails, INPUT);
    this.outputGuardrails = buildToolGuardrails(config.outputGuardrails, OUTPUT);
  }

  /**
   * Python parity: `durable._is_restart_safe`. An explicit boolean
   * declaration wins; a malformed (non-boolean) declaration fails closed;
   * an undeclared tool falls back to the read-only name heuristic.
   */
  get isRestartSafe(): boolean {
    if (this.restartSafe !== undefined && this.restartSafe !== null) {
      return typeof this.restartSafe === 'boolean' ? this.restartSafe : false;
    }
    return isReadOnlyToolName(this.name);
  }

  // ---------------------------------------------------------------- availability

  /**
   * Python parity: `FunctionTool.check_availability()`. Returns
   * `[isAvailable, reason]`; a throwing check reports unavailable.
   */
  checkAvailability(): [boolean, string] {
    if (!this.availabilityFn) return [true, ''];
    try {
      return this.availabilityFn();
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      console.warn(`[praisonai] tool '${this.name}' availability check failed: ${reason}`);
      return [false, `Availability check failed: ${reason}`];
    }
  }

  /** `true` when the tool can currently be offered to a model. */
  isAvailable(): boolean {
    return this.checkAvailability()[0];
  }

  // ---------------------------------------------------------------------- schema

  /**
   * The parameters schema after `dynamicSchemaOverrides`. Re-evaluated on
   * every call so the override can react to runtime state; a throwing
   * override falls back to the base schema.
   */
  getParameters(): ToolParameters {
    if (!this.schemaOverride) return this.parameters;
    const base = JSON.parse(JSON.stringify(this.parameters)) as ToolParameters;
    try {
      return this.schemaOverride(base) ?? this.parameters;
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      console.warn(`[praisonai] tool '${this.name}' dynamicSchemaOverrides failed: ${reason}`);
      return this.parameters;
    }
  }

  // ------------------------------------------------------------------- approval

  /** Whether a human must approve each call (AI SDK `needsApproval` shape). */
  get needsApproval(): boolean {
    return this.approval !== undefined && this.approval !== false;
  }

  /** The risk level to report when approval is required (`true` maps to "high"). */
  get riskLevel(): RiskLevel | undefined {
    if (!this.needsApproval) return undefined;
    return typeof this.approval === 'string' ? (this.approval as RiskLevel) : 'high';
  }

  /**
   * Ask now, for a caller that may run the call in another place than `execute()`.
   * Gives the arguments to run it with; `execute()` need not ask about them again.
   * @internal
   */
  async askFirst(params: TParams, context?: ToolContext): Promise<TParams> {
    const schema = this.schemaOverride ? this.getParameters() : this.schema;
    await checkArguments(schema, params, this.name);
    const approved = await this.gateApproval(params, context);
    if (approved !== params) await checkArguments(schema, approved, this.name);
    return approved;
  }

  /** The arguments to run with: those asked about, or those the approver put in place. */
  private async gateApproval(params: TParams, context?: ToolContext): Promise<TParams> {
    if (!this.needsApproval || context?.approved === true) return params;
    return approvedArguments({
      toolName: this.name,
      input: params,
      reason: `Tool '${this.name}' requires approval (risk level: ${this.riskLevel})`,
      riskLevel: this.riskLevel,
    }, context);
  }

  // ------------------------------------------------------------------ execution

  private async runWithRetry(params: TParams, context?: ToolContext): Promise<TResult> {
    const policy = this.retryPolicy;
    if (!policy) return this.executeFn(params, context);
    const maxAttempts = Math.max(1, policy.maxAttempts ?? 3);
    const retryOn = policy.retryOn ?? [...DEFAULT_RETRY_ON];
    let attempt = 0;
    for (;;) {
      try {
        const add = context?.addPicture;
        if (!add) return await this.executeFn(params, context);
        // The pictures of an attempt that fails are not the call's.
        const shown: Parameters<typeof add>[0][] = [];
        const result = await this.executeFn(params, { ...context, addPicture: (picture) => void shown.push(picture) });
        shown.forEach(add);
        return result;
      } catch (error) {
        attempt += 1;
        const kind = classifyToolError(error);
        if (attempt >= maxAttempts || !retryOn.includes(kind) || context?.signal?.aborted || isSuspended(error)) {
          throw error;
        }
        const delay = retryDelayMs(policy, attempt - 1);
        if (delay > 0) {
          const signal = context?.signal;
          const completed = await new Promise<boolean>(resolve => {
            let timer: ReturnType<typeof setTimeout> | undefined;
            const finish = (value: boolean) => {
              if (timer !== undefined) clearTimeout(timer);
              signal?.removeEventListener('abort', onAbort);
              resolve(value);
            };
            const onAbort = () => finish(false);
            timer = setTimeout(() => finish(true), timerDelay(delay));
            signal?.addEventListener('abort', onAbort, { once: true });
            if (signal?.aborted) finish(false);
          });
          // Preserve the existing last-error behavior when cancellation stops retries.
          if (!completed || signal?.aborted) throw error;
        }
      }
    }
  }

  /**
   * Execute and return the full result: the arguments are checked against the
   * schema (a ToolValidationError says what does not fit), then the approval
   * gate, then the function under the retry policy. `toModelOutput` is not
   * applied here.
   */
  async executeRaw(params: TParams, context?: ToolContext): Promise<TResult> {
    if (context?.resumed && !this.isRestartSafe) {
      throw new ToolNotRestartSafeError(this.name);
    }
    // The model saw the overridden schema, if there is one.
    const schema = this.schemaOverride ? this.getParameters() : this.schema;
    params = await checkArguments(schema, params, this.name);
    const approved = await this.gateApproval(params, context);
    if (approved !== params) params = await checkArguments(schema, approved, this.name);

    // Per-tool input guardrail: closest layer to the tool, so it sees the
    // arguments exactly as dispatched and can rewrite them.
    let args = params;
    if (this.inputGuardrails) {
      const [ok, processed] = this.inputGuardrails.validateToolCall(this.name, params);
      if (!ok) {
        console.warn(`[praisonai] Tool '${this.name}' blocked by its input guardrail: ${processed}`);
        // Returned, not thrown: a blocked call is a normal policy outcome, and
        // the reason goes back to the model so it can react. Python does the
        // same (an error dict tagged guardrail_denied).
        return toolGuardrailDenial(this.name, INPUT, String(processed)) as unknown as TResult;
      }
      if (processed && typeof processed === 'object') args = processed as TParams;
    }

    // With an output guardrail, the pictures wait for its verdict.
    const add = this.outputGuardrails ? context?.addPicture : undefined;
    const shown: unknown[] = [];
    const result = await this.runWithRetry(args, add ? { ...context, addPicture: (picture) => void shown.push(picture) } : context);

    // Per-tool output guardrail runs FIRST on the way out, before any
    // agent-wide result handling, so it sees the RAW result.
    if (this.outputGuardrails) {
      // Taken before the check, which may change the object itself.
      const before = shown.length ? snapshot(result) : undefined;
      const [ok, processed] = this.outputGuardrails.validateToolResult(this.name, result);
      if (!ok) {
        console.warn(
          `[praisonai] Tool '${this.name}' result blocked by its output guardrail: ${processed}`,
        );
        return toolGuardrailDenial(this.name, OUTPUT, String(processed)) as unknown as TResult;
      }
      // A result that was changed may have had something taken out: its pictures go too.
      if (add && shown.length && snapshot(processed) === before) shown.forEach((picture) => add(picture as Parameters<typeof add>[0]));
      return processed as TResult;
    }

    return result;
  }

  /**
   * Python parity: `FunctionTool.to_model_output(result)`. The compact,
   * model-facing view of a result; the full result when no shaper is set or
   * the shaper throws.
   */
  toModelOutput(result: TResult): unknown {
    if (!this.toModelOutputFn) return result;
    try {
      return this.toModelOutputFn(result);
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      console.warn(`[praisonai] toModelOutput failed for tool '${this.name}': ${reason}`);
      return result;
    }
  }

  /**
   * Execute the tool and return the model-facing result (after
   * `toModelOutput`). Use {@link executeRaw} for the full value.
   */
  async execute(params: TParams, context?: ToolContext): Promise<TResult> {
    const result = await this.executeRaw(params, context);
    return this.toModelOutput(result) as TResult;
  }

  /**
   * Python parity: `FunctionTool.run(**kwargs)` — the name ported code calls.
   *
   * Returns the FULL result, as Python's `run()` does (the compact,
   * model-facing view is {@link toModelOutput}, applied by {@link execute}),
   * so this is the {@link executeRaw} value under a Python-shaped name.
   *
   * It deliberately runs the SAME gates as `executeRaw` — restart safety, the
   * approval gate, the retry policy — instead of calling the wrapped function
   * directly. Python can afford a raw `run()` because `@tool(approval=...)`
   * also records the requirement in the process-wide ApprovalRegistry, which
   * the agent consults by tool NAME; TypeScript holds the requirement only on
   * this instance, so a raw `run()` here would be an ungated second door onto
   * the same tool.
   */
  async run(params: TParams, context?: ToolContext): Promise<TResult> {
    return this.executeRaw(params, context);
  }

  /**
   * Python parity: `BaseTool.validate()`. Throws {@link ToolValidationError}
   * listing every problem found; returns `true` when the tool is well formed.
   */
  validate(): boolean {
    const errors: string[] = [];
    if (!this.name || typeof this.name !== 'string') {
      errors.push("Tool must have a non-empty string 'name'");
    }
    if (!this.description || typeof this.description !== 'string') {
      errors.push("Tool must have a non-empty string 'description'");
    }
    if (typeof this.executeFn !== 'function') {
      errors.push("Tool must have a callable 'execute'");
    }
    const params = this.getParameters() as unknown;
    if (params !== undefined && params !== null) {
      if (typeof params !== 'object' || Array.isArray(params)) {
        errors.push("'parameters' must be an object");
      } else {
        if (!('type' in (params as object))) errors.push("'parameters' must have a 'type' field");
        if (!('properties' in (params as object))) {
          errors.push("'parameters' must have a 'properties' field for OpenAI compatibility");
        }
      }
    }
    if (errors.length > 0) {
      throw new ToolValidationError(`Tool '${this.name}' validation failed: ${errors.join('; ')}`);
    }
    return true;
  }

  /**
   * Get the tool definition for LLM
   */
  getDefinition(): ToolDefinition {
    return {
      name: this.name,
      description: this.description,
      parameters: this.getParameters(),
      category: this.category,
    };
  }

  /**
   * Get OpenAI-compatible tool format
   */
  toOpenAITool(): { type: 'function'; function: { name: string; description: string; parameters: any } } {
    return {
      type: 'function',
      function: {
        name: this.name,
        description: this.description,
        parameters: this.getParameters(),
      },
    };
  }
}

/**
 * Create a tool from a configuration object.
 *
 * With a schema object as `parameters`, `execute` knows its arguments: their
 * types follow from the schema, and only arguments that fit it get there.
 *
 * @example
 * ```typescript
 * const weather = tool({
 *   name: 'weather',
 *   description: 'Weather for a city',
 *   parameters: z.object({ city: z.string() }),
 *   execute: async ({ city }) => `Sunny in ${city}`,
 * });
 * ```
 */
export function tool<TSchema extends Schema, TResult = any>(
  config: ToolConfig<Infer<TSchema>, TResult> & { parameters: TSchema }
): FunctionTool<InputOf<TSchema>, TResult>;
export function tool<TParams = any, TResult = any>(
  config: ToolConfig<TParams, TResult> & NotASchema
): FunctionTool<TParams, TResult>;
/** With the types written out: `tool<Args, Result>({ ... })`. */
export function tool<TParams = never, TResult = any>(
  config: [TParams] extends [never] ? never : ToolConfig<Written<TParams>, TResult>
): FunctionTool<TParams, TResult>;
export function tool(config: ToolConfig): FunctionTool {
  return new FunctionTool(config);
}

/** Trust levels a registered tool may declare (Python `ToolTrustLevel`). */
export const TOOL_TRUST_LEVELS = ['trusted', 'external'] as const;
export type ToolTrustLevel = typeof TOOL_TRUST_LEVELS[number];

/**
 * Everything {@link ToolRegistry.register} accepts, mirroring Python's
 * `Union[BaseTool, Callable]`: a {@link FunctionTool}, a BaseTool-like object
 * with `run()`/`execute()`, or a plain function.
 */
export type RegisterableTool =
  | FunctionTool
  | { name?: string; description?: string; parameters?: any; run?: Function; execute?: Function }
  | ((...args: any[]) => any);

/**
 * Options for {@link ToolRegistry.register} / {@link registerTool}.
 *
 * Python parity: `ToolRegistry.register(tool, name=None, overwrite=False,
 * trust_level=None, dynamic_schema_overrides=None)`.
 */
export interface RegisterToolOptions {
  /** Register under this name instead of the tool's own (Python `name`). */
  name?: string;
  /** Replace an existing registration under the same name (Python `overwrite`). */
  overwrite?: boolean;
  /** Trust level recorded for the entry (Python `trust_level`); read back with {@link ToolRegistry.getTrustLevel}. */
  trustLevel?: ToolTrustLevel | string;
  /** Per-entry schema shaper applied on top of the tool's own (Python `dynamic_schema_overrides`). */
  dynamicSchemaOverrides?: (schema: ToolParameters) => ToolParameters;
}

/** A registry slot: the tool plus the entry-level metadata (Python `ToolEntry`). */
interface ToolEntry {
  tool: FunctionTool;
  trustLevel?: string;
  schemaOverride?: (schema: ToolParameters) => ToolParameters;
}

/**
 * Wrap a plain function as a {@link FunctionTool}, so
 * `register_tool(myFunction)` works the way it does in Python.
 *
 * The model returns NAMED arguments (`{ city: "Paris" }`) while a plain
 * function takes positional ones, so the wrapper maps the object back onto the
 * declared parameter order — the same mapping `Agent` applies to plain tool
 * functions. A schema is derived from those parameter names when the caller
 * supplies none.
 */
export function functionToTool(
  fn: (...args: any[]) => any,
  options?: { name?: string; description?: string; parameters?: ToolParameters }
): FunctionTool {
  const name = options?.name || fn.name || 'anonymous_tool';
  const described = describeFunction(fn, name);
  return new FunctionTool({
    name,
    description: options?.description,
    parameters: options?.parameters ?? described.parameters,
    execute: described.call,
  });
}

/**
 * Coerce anything Python's registry would accept into a {@link FunctionTool}.
 * A `FunctionTool` passes through untouched, so its approval gate, retry
 * policy and restart-safety declaration are preserved.
 */
export function coerceToFunctionTool(tool: RegisterableTool, name?: string): FunctionTool {
  if (tool instanceof FunctionTool) return tool;

  if (typeof tool === 'function') {
    return functionToTool(tool as (...args: any[]) => any, { name });
  }

  if (tool && typeof tool === 'object') {
    const candidate = tool as {
      name?: string; description?: string; parameters?: any; inputSchema?: any;
      run?: Function; execute?: Function; toOpenAITool?: () => any;
    };
    const impl = typeof candidate.execute === 'function'
      ? candidate.execute
      : typeof candidate.run === 'function'
        ? candidate.run
        : undefined;
    if (impl) {
      const resolved = name || candidate.name;
      if (!resolved) {
        throw new TypeError('Cannot register a tool object without a name');
      }
      return new FunctionTool({
        name: resolved,
        description: candidate.description,
        // A tool of this SDK checks its arguments against its own schema.
        parameters: typeof candidate.toOpenAITool === 'function'
          ? candidate.toOpenAITool().function?.parameters
          : candidate.parameters ?? candidate.inputSchema,
        execute: async (params: any, context?: ToolContext) => impl.call(candidate, await askWhenNeeded(resolved, candidate, params, context), context),
      });
    }
  }

  throw new TypeError(
    `Cannot register ${typeof tool}, expected a FunctionTool, a tool object with run()/execute(), or a function`
  );
}

/**
 * Tool Registry — the Python-equivalent registry (`praisonaiagents/tools/registry.py`).
 *
 * Holds ready-to-run tools looked up BY NAME. This is the registry the
 * snake_case parity names ({@link get_registry}, {@link register_tool},
 * {@link get_tool}) resolve to. The separate `tools/registry/` module is a
 * registry of tool FACTORIES with a different contract; see
 * `getToolsRegistry()` there.
 */
export class ToolRegistry {
  private tools: Map<string, ToolEntry> = new Map();

  /**
   * Register a tool. Accepts a {@link FunctionTool}, a BaseTool-like object,
   * or a plain function (Python `register(tool, name, overwrite, trust_level,
   * dynamic_schema_overrides)`); anything that is not already a `FunctionTool`
   * is wrapped in one.
   *
   * Throws when the name is taken and `overwrite` is not set — the global
   * {@link registerTool} helper follows Python and skips instead.
   */
  register(tool: RegisterableTool, options?: RegisterToolOptions): this {
    const trustLevel = options?.trustLevel;
    if (trustLevel !== undefined && !(TOOL_TRUST_LEVELS as readonly string[]).includes(trustLevel)) {
      throw new Error(
        `Invalid trustLevel '${trustLevel}'. Use one of ${TOOL_TRUST_LEVELS.join(', ')}.`
      );
    }
    const coerced = coerceToFunctionTool(tool, options?.name);
    const key = options?.name || coerced.name;
    if (this.tools.has(key) && !options?.overwrite) {
      throw new Error(`Tool '${key}' is already registered. Use { overwrite: true } to replace.`);
    }
    this.tools.set(key, {
      tool: coerced,
      trustLevel,
      schemaOverride: options?.dynamicSchemaOverrides,
    });
    return this;
  }

  get(name: string): FunctionTool | undefined {
    return this.tools.get(name)?.tool;
  }

  has(name: string): boolean {
    return this.tools.has(name);
  }

  /** Remove a tool; `true` if one was removed (Python `unregister`). */
  unregister(name: string): boolean {
    return this.tools.delete(name);
  }

  /** The names under which tools are registered (Python `list_tools`). */
  listTools(): string[] {
    return Array.from(this.tools.keys());
  }

  /** Every registered tool keyed by its registration name (Python `get_all`). */
  getAll(): Record<string, FunctionTool> {
    return Object.fromEntries(Array.from(this.tools, ([name, entry]) => [name, entry.tool]));
  }

  /** The trust level recorded for a registration, if any (Python `get_trust_level`). */
  getTrustLevel(name: string): string | undefined {
    return this.tools.get(name)?.trustLevel;
  }

  /** Every registered tool, available or not. */
  list(): FunctionTool[] {
    return Array.from(this.tools.values(), entry => entry.tool);
  }

  /** Registered tools whose availability check passes. */
  listAvailable(): FunctionTool[] {
    return this.list().filter(t => t.isAvailable());
  }

  /** Registered tools that are currently unavailable, with the reason each gave. */
  listUnavailable(): Array<{ tool: FunctionTool; reason: string }> {
    const out: Array<{ tool: FunctionTool; reason: string }> = [];
    for (const t of this.list()) {
      const [ok, reason] = t.checkAvailability();
      if (!ok) out.push({ tool: t, reason });
    }
    return out;
  }

  getByCategory(category: string): FunctionTool[] {
    return this.list().filter(t => t.category === category);
  }

  /** Registered tools that may be re-run after a durable-resume crash ({@link FunctionTool.isRestartSafe}). */
  listRestartSafe(): FunctionTool[] {
    return this.list().filter(t => t.isRestartSafe);
  }

  /** The entry's parameters schema, with the entry-level override applied last. */
  private entryParameters(entry: ToolEntry): ToolParameters {
    const base = entry.tool.getParameters();
    if (!entry.schemaOverride) return base;
    try {
      return entry.schemaOverride(JSON.parse(JSON.stringify(base)) as ToolParameters) ?? base;
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      console.warn(`[praisonai] dynamicSchemaOverrides failed for tool '${entry.tool.name}': ${reason}`);
      return base;
    }
  }

  /**
   * Available entries paired with the NAME they are registered under.
   *
   * A tool registered with `{ name: 'renamed' }` is keyed as `'renamed'` even
   * though its own `.name` is unchanged. Model definitions must advertise the
   * registration key, because that is the name the agent dispatches on — see
   * {@link get}, which looks up by key. Advertising `entry.tool.name` would
   * offer a name the registry cannot resolve.
   */
  private availableNamedEntries(): Array<[string, ToolEntry]> {
    return Array.from(this.tools.entries()).filter(([, entry]) => entry.tool.isAvailable());
  }

  /** Definitions offered to a model: unavailable tools are excluded. */
  getDefinitions(): ToolDefinition[] {
    return this.availableNamedEntries().map(([name, entry]) => ({
      name,
      description: entry.tool.description,
      parameters: this.entryParameters(entry),
      category: entry.tool.category,
    }));
  }

  /** OpenAI tool payloads offered to a model: unavailable tools are excluded. */
  toOpenAITools(): Array<{ type: 'function'; function: any }> {
    return this.availableNamedEntries().map(([name, entry]) => ({
      type: 'function' as const,
      function: {
        name,
        description: entry.tool.description,
        parameters: this.entryParameters(entry),
      },
    }));
  }

  delete(name: string): boolean {
    return this.tools.delete(name);
  }

  clear(): void {
    this.tools.clear();
  }

  get size(): number {
    return this.tools.size;
  }
}

// Global registry instance
let globalRegistry: ToolRegistry | null = null;

/**
 * The process-wide tool registry (Python `get_registry`).
 */
export function getRegistry(): ToolRegistry {
  if (!globalRegistry) {
    globalRegistry = new ToolRegistry();
  }
  return globalRegistry;
}

/**
 * Register a tool with the global registry (Python `register_tool`).
 *
 * Accepts what Python accepts — a {@link FunctionTool}, a BaseTool-like
 * object, or a plain function — and, like Python, SKIPS a name that is
 * already taken unless `overwrite` is set, rather than throwing.
 */
export function registerTool(tool: RegisterableTool, options?: RegisterToolOptions): void {
  const registry = getRegistry();
  const key = options?.name
    || (tool instanceof FunctionTool ? tool.name : undefined)
    || (typeof tool === 'function' ? tool.name : (tool as { name?: string })?.name);
  if (key && registry.has(key) && !options?.overwrite) {
    // Python parity: `ToolRegistry.register` logs and returns on a duplicate.
    console.debug(`[praisonai] tool '${key}' already registered, skipping`);
    return;
  }
  registry.register(tool, options);
}

/** Look a tool up by name in the global registry (Python `get_tool`). */
export function getTool(name: string): FunctionTool | undefined {
  return getRegistry().get(name);
}

/** Whether a name is registered globally (Python `has_tool`). */
export function hasTool(name: string): boolean {
  return getRegistry().has(name);
}

/** Remove a tool from the global registry (Python `remove_tool`). */
export function removeTool(name: string): boolean {
  return getRegistry().unregister(name);
}

/** Names of every globally registered tool (Python `list_tools`). */
export function listTools(): string[] {
  return getRegistry().listTools();
}

/** OpenAI tool definitions for every available global tool (Python `get_tool_definitions`). */
export function getToolDefinitions(): ToolDefinition[] {
  return getRegistry().getDefinitions();
}

// ---------------------------------------------------------------------------
// Python-shaped aliases
//
// These are the names the Python docs use. They resolve to THIS registry —
// the one whose semantics match `praisonaiagents/tools/registry.py`. The
// factory registry in `tools/registry/` is reached through its own,
// unambiguous names (`getToolsRegistry`, `registerToolFactory`, ...).
// ---------------------------------------------------------------------------

/** Python `get_registry()`. */
export const get_registry = getRegistry;
/** Python `register_tool(tool, name=None, trust_level=None, dynamic_schema_overrides=None)`. */
export const register_tool = registerTool;
/** Python `get_tool(name)`. */
export const get_tool = getTool;
/** Python `has_tool(name)`. */
export const has_tool = hasTool;
/** Python `remove_tool(name)`. */
export const remove_tool = removeTool;
/** Python `list_tools()`. */
export const list_tools = listTools;
/** Python `get_tool_definitions()`. */
export const get_tool_definitions = getToolDefinitions;
/** Python `add_tool(...)` — the simplified alias for `register_tool`. */
export const add_tool = registerTool;
