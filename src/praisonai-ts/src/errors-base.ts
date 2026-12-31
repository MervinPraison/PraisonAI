/**
 * The error base: kinds, context protocol, `PraisonAIError` and `LLMError`.
 *
 * Split out of `errors.ts` so a module that only throws (agent/handoff.ts, the
 * tool registry) does not drag the whole error module onto the agent's graph.
 * praisonai/mobile bundles that graph against a lazy-size budget, and the
 * subclasses plus the failover helpers are 11kB nothing there ever calls.
 * `errors.ts` re-exports everything here, so imports from it are unchanged.
 *
 * Python parity: praisonaiagents/errors.py.
 */


import { randomUUID } from './utils/uuid';

// ============================================================================
// Error taxonomy
// ============================================================================

/**
 * Closed error taxonomy for typed failure classification.
 * Python parity: praisonaiagents/errors.py:18-22 (`AgentErrorKind`)
 */
export const AGENT_ERROR_KINDS = [
  'auth',
  'auth_permanent',
  'rate_limit',
  'overloaded',
  'context_overflow',
  'idle_timeout',
  'billing',
  'model_not_found',
  'empty_response',
  'format_error',
  'unknown',
] as const;

/** Python parity: praisonaiagents/errors.py:18 (`AgentErrorKind` Literal). */
export type AgentErrorKind = (typeof AGENT_ERROR_KINDS)[number];

/**
 * Legacy error categories still accepted (with a deprecation warning) and
 * mapped onto the closed taxonomy.
 * Python parity: praisonaiagents/errors.py:25-32 (`LEGACY_ERROR_CATEGORY_MAP`)
 */
export const LEGACY_ERROR_CATEGORY_MAP: Readonly<Record<string, AgentErrorKind>> = Object.freeze({
  tool: 'unknown',
  llm: 'unknown',
  budget: 'billing',
  validation: 'format_error',
  network: 'unknown',
  handoff: 'unknown',
});

/** A legacy category name accepted by `resolveErrorCategory`. */
export type LegacyErrorCategory = keyof typeof LEGACY_ERROR_CATEGORY_MAP;

/** Runtime check that a string is one of the closed `AgentErrorKind` values. */
export function isAgentErrorKind(value: unknown): value is AgentErrorKind {
  return typeof value === 'string' && (AGENT_ERROR_KINDS as readonly string[]).includes(value);
}

/**
 * Emit a deprecation warning the way Python's `warnings.warn(...,
 * DeprecationWarning)` does. Uses `process.emitWarning` when running under
 * Node, otherwise falls back to `console.warn` (browsers/webviews).
 */
function emitDeprecationWarning(message: string): void {
  const proc = (globalThis as any).process;
  if (proc && typeof proc.emitWarning === 'function') {
    proc.emitWarning(message, 'DeprecationWarning');
    return;
  }
  if (typeof console !== 'undefined' && typeof console.warn === 'function') {
    console.warn(`DeprecationWarning: ${message}`);
  }
}

/**
 * Resolve a user-supplied error category to the closed taxonomy.
 *
 * Mirrors the branch in `PraisonAIError.__init__`
 * (praisonaiagents/errors.py:101-116): `undefined`/`null` -> "unknown", a
 * known kind passes through, a legacy name is mapped with a deprecation
 * warning, anything else throws.
 */
export function resolveErrorCategory(errorCategory?: string | null): AgentErrorKind {
  if (errorCategory === undefined || errorCategory === null) {
    return 'unknown';
  }
  if (isAgentErrorKind(errorCategory)) {
    return errorCategory;
  }
  if (Object.prototype.hasOwnProperty.call(LEGACY_ERROR_CATEGORY_MAP, errorCategory)) {
    const mapped = LEGACY_ERROR_CATEGORY_MAP[errorCategory];
    emitDeprecationWarning(
      `error_category='${errorCategory}' is deprecated; use '${mapped}' instead.`
    );
    return mapped;
  }
  throw new Error(`Unsupported error_category: '${errorCategory}'`);
}

// ============================================================================
// Failover / breaker helpers
// ============================================================================

/**
 * Structured error context propagated by every PraisonAI error.
 * Python parity: praisonaiagents/errors.py:69-76 (`ErrorContextProtocol`)
 */
export interface ErrorContextProtocol {
  agentId: string;
  runId: string;
  isRetryable: boolean;
  errorCategory: AgentErrorKind;
}

/**
 * Structural check mirroring Python's `@runtime_checkable` protocol test
 * (`isinstance(obj, ErrorContextProtocol)`).
 */
export function isErrorContext(value: unknown): value is ErrorContextProtocol {
  if (value === null || typeof value !== 'object') return false;
  const v = value as Record<string, unknown>;
  return (
    typeof v.agentId === 'string' &&
    typeof v.runId === 'string' &&
    typeof v.isRetryable === 'boolean' &&
    typeof v.errorCategory === 'string'
  );
}

// ============================================================================
// Base error
// ============================================================================

/**
 * Keyword options of `PraisonAIError`.
 * Python parity: praisonaiagents/errors.py:87-95 (`PraisonAIError.__init__`)
 */
export interface PraisonAIErrorOptions {
  /** Identifier of the agent that raised the error. Default `"unknown"`. */
  agentId?: string;
  /** Run identifier; a fresh UUID4 is generated when omitted. */
  runId?: string;
  /** Closed taxonomy kind, or a legacy name (mapped with a warning). Default `"unknown"`. */
  errorCategory?: AgentErrorKind | LegacyErrorCategory | string;
  /** Whether a retry may succeed. Default `false`. */
  isRetryable?: boolean;
  /** Arbitrary structured metadata (snake_case keys, as in Python). */
  context?: Record<string, any>;
}

/**
 * The classes besides its own that an error is an `instanceof`. A refusal from
 * OpenAI is a `RateLimitError` of the `openai` package and an `LLMError` too.
 */
export const COUNTS_AS = Symbol('praisonai.countsAs');

/**
 * Base error class with structured context for the PraisonAI SDK.
 *
 * All PraisonAI errors inherit from this to ensure uniform error handling,
 * context propagation and observability hooks.
 * Python parity: praisonaiagents/errors.py:79-122 (`PraisonAIError`)
 */
export class PraisonAIError extends Error implements ErrorContextProtocol {
  readonly agentId: string;
  readonly runId: string;
  readonly errorCategory: AgentErrorKind;
  readonly isRetryable: boolean;
  readonly context: Record<string, any>;

  constructor(message: string, options: PraisonAIErrorOptions = {}) {
    super(message);
    // Restore the subclass prototype (lost by ES5 `Error` subclassing) so
    // `instanceof` works for every class in the hierarchy.
    Object.setPrototypeOf(this, new.target.prototype);
    this.name = 'PraisonAIError';
    this.agentId = options.agentId ?? 'unknown';
    this.runId = options.runId ?? randomUUID();
    this.errorCategory = resolveErrorCategory(options.errorCategory);
    this.isRetryable = options.isRetryable ?? false;
    this.context = options.context ?? {};
    if (typeof (Error as any).captureStackTrace === 'function') {
      (Error as any).captureStackTrace(this, new.target);
    }
  }

  /** An error may also say itself which classes it counts as: see {@link COUNTS_AS}. */
  static [Symbol.hasInstance](value: unknown): boolean {
    return Function.prototype[Symbol.hasInstance].call(this, value)
      || Boolean((value as { [COUNTS_AS]?: unknown[] } | null | undefined)?.[COUNTS_AS]?.includes(this));
  }

  /**
   * Python parity: `PraisonAIError.__str__`
   * (`[category] message (agent: x, run: y)`). `message` itself stays raw.
   */
  toString(): string {
    return `[${this.errorCategory}] ${this.message} (agent: ${this.agentId}, run: ${this.runId})`;
  }

  /**
   * Serialise the structured context. Keys are snake_case to match the
   * attribute names on the Python side.
   */
  toDict(): Record<string, any> {
    return {
      name: this.name,
      message: this.message,
      agent_id: this.agentId,
      run_id: this.runId,
      error_category: this.errorCategory,
      is_retryable: this.isRetryable,
      context: { ...this.context },
    };
  }
}

/**
 * Say in `error` which agent failed, and in which of its runs. An error that names one
 * already is left alone: the agent that a handoff or a tool asked has done so. By its
 * fields and not its class, which the other module format has a second time.
 */
export function nameAgent(error: unknown, ids: { agentId: string; runId: string }): unknown {
  if (!isErrorContext(error) || error.agentId !== 'unknown' || Object.isFrozen(error)) return error;
  const { agentId, runId } = ids;
  Object.assign(error, { agentId, runId });
  const { context } = error as Partial<PraisonAIError>;
  if (context && !Object.isFrozen(context)) {
    if ('agent_id' in context) context.agent_id = agentId;
    if ('run_id' in context) context.run_id = runId;
  }
  return error;
}

/**
 * Keyword options of `LLMError`.
 * Python parity: praisonaiagents/errors.py:163-172
 */
export interface LLMErrorOptions {
  /** Model that produced the failure. Default `"unknown"`. */
  modelName?: string;
  /** Who serves the model, such as `openai`, `anthropic` or `google`. */
  provider?: string;
  /** HTTP status of the answer, when there was one. */
  status?: number;
  /** The error this one was made from. */
  cause?: unknown;
  agentId?: string;
  runId?: string;
  errorCategory?: AgentErrorKind | LegacyErrorCategory | string;
  /** Non-retryable unless specified. Default `false`. */
  isRetryable?: boolean;
  context?: Record<string, any>;
}

/**
 * A model call failed. Every provider's failures are of this class, whatever
 * else they are: `errorCategory` says what kind, `isRetryable` whether trying
 * again can help.
 * Python parity: praisonaiagents/errors.py:155-183 (`LLMError`)
 */
export class LLMError extends PraisonAIError {
  readonly modelName: string;
  readonly provider?: string;
  readonly status?: number;
  readonly cause?: unknown;

  constructor(message: string, options: LLMErrorOptions = {}) {
    const { modelName = 'unknown', provider, status, cause } = options;
    super(message, { ...options, context: { ...options.context, model_name: modelName } });
    this.name = 'LLMError';
    this.modelName = modelName;
    // Only what is known, so that the error prints short.
    if (provider !== undefined) this.provider = provider;
    if (status !== undefined) this.status = status;
    if (cause !== undefined) this.cause = cause;
  }
}

/** The failed model call that `error` is, or was made from. The AI SDK has names of its own for one. */
export function modelErrorIn(error: any): any {
  for (let depth = 0; error && depth < 10; depth++, error = error.cause) {
    if (error instanceof LLMError || /^AI_(APICall|Retry)Error$/.test(error.name)) return error;
  }
}

/** On the event of a tool that failed because a model call did: that error. Not a text, so it is not sent along as JSON. */
export const MODEL_FAILURE = Symbol('praisonai.modelFailure');
