/**
 * Tool Approval - Human-in-the-Loop Tool Execution
 * 
 * Provides utilities for requiring human approval before tool execution.
 * Compatible with AI SDK v6's needsApproval pattern.
 */

import { matchesRegex } from '../utils/matches-regex';
import { randomUUID } from '../utils/uuid';
import { timerDelay } from '../utils/timers';

// ============================================================================
// Internal Event Emitter
// ============================================================================

/**
 * Listener callback for {@link SimpleEventEmitter}.
 */
type EventListener = (...args: any[]) => void;

/**
 * Minimal, browser-safe event emitter.
 *
 * Implements the small slice of the Node `EventEmitter` API that
 * {@link ApprovalManager} relies on, so the Agent import graph stays free of
 * the Node `events` builtin and remains bundleable for browser/webview targets.
 */
class SimpleEventEmitter {
  protected listeners = new Map<string, EventListener[]>();

  on(event: string, listener: EventListener): this {
    const existing = this.listeners.get(event);
    if (existing) {
      existing.push(listener);
    } else {
      this.listeners.set(event, [listener]);
    }
    return this;
  }

  once(event: string, listener: EventListener): this {
    const wrapper: EventListener & { listener?: EventListener } = (...args: any[]) => {
      this.off(event, wrapper);
      listener(...args);
    };
    wrapper.listener = listener;
    return this.on(event, wrapper);
  }

  off(event: string, listener: EventListener): this {
    const existing = this.listeners.get(event);
    if (existing) {
      const idx = existing.findIndex((candidate) =>
        candidate === listener ||
        (candidate as EventListener & { listener?: EventListener }).listener === listener
      );
      if (idx !== -1) existing.splice(idx, 1);
      if (existing.length === 0) this.listeners.delete(event);
    }
    return this;
  }

  removeAllListeners(event?: string): this {
    if (event === undefined) {
      this.listeners.clear();
    } else {
      this.listeners.delete(event);
    }
    return this;
  }

  emit(event: string, ...args: any[]): boolean {
    const existing = this.listeners.get(event);
    if (!existing || existing.length === 0) return false;
    for (const listener of existing.slice()) {
      listener(...args);
    }
    return true;
  }
}


// ============================================================================
// Types
// ============================================================================

/**
 * Tool approval configuration.
 */
export interface ToolApprovalConfig {
  /** Tool name */
  name: string;
  /** Tool description */
  description?: string;
  /** Whether approval is needed - can be boolean or async function */
  needsApproval?: boolean | ((input: unknown) => boolean | Promise<boolean>);
  /** Timeout for approval in ms (default: 5 minutes) */
  approvalTimeout?: number;
  /** Auto-approve patterns (regex or function) */
  autoApprove?: RegExp | ((input: unknown) => boolean);
  /** Auto-deny patterns (regex or function) */
  autoDeny?: RegExp | ((input: unknown) => boolean);
}

/**
 * Tool approval request.
 */
export interface ToolApprovalRequest {
  /** Unique ID for this approval request */
  requestId: string;
  /** Tool invocation ID */
  toolInvocationId: string;
  /** Tool name */
  toolName: string;
  /** Tool input arguments */
  input: unknown;
  /** Timestamp when request was created */
  timestamp: number;
  /** Optional context about why approval is needed */
  reason?: string;
  /** Name of the agent whose call it is */
  agentName?: string;
  /** How risky the tool says it is */
  riskLevel?: string;
}

/** What an approval backend may say besides yes or no. */
export interface ToolApprovalDetails {
  /** Arguments to run the tool with instead; empty for the ones asked about */
  modifiedArgs?: Record<string, unknown>;
  /** What the agent should do instead, or why the call was denied */
  feedback?: string | null;
}

/**
 * Tool approval response.
 */
export interface ToolApprovalResponse {
  /** Request ID being responded to */
  requestId: string;
  /** Whether the tool call is approved */
  approved: boolean;
  /** Optional message from approver */
  message?: string;
  /** Who approved/denied (for audit) */
  approver?: string;
  /** Timestamp of response */
  timestamp: number;
}

/**
 * Approval state for tracking pending approvals.
 */
export type ApprovalState = 'pending' | 'approved' | 'denied' | 'timeout' | 'auto-approved' | 'auto-denied';

/**
 * Approval handler function type. `context.signal` is set when the run asking
 * for approval can be cancelled; `context.onDetails` takes changed arguments or
 * feedback for the agent; `context.owner` is the agent, the same object for all
 * of its calls, so that "for this session" can be remembered for it alone.
 */
export type ApprovalHandler = (
  request: ToolApprovalRequest,
  context?: { signal?: AbortSignal; onDetails?: (details: ToolApprovalDetails) => void; owner?: object }
) => Promise<boolean>;

/** Settle with `decision`, or with `false` as soon as `signal` aborts. */
function decideUnlessAborted(decision: Promise<boolean>, signal: AbortSignal): Promise<boolean> {
  return new Promise((resolve, reject) => {
    const onAbort = () => resolve(false);
    // An 'abort' listener added after the abort is never called.
    if (signal.aborted) onAbort();
    else signal.addEventListener('abort', onAbort, { once: true });
    decision.then(resolve, reject).finally(() => signal.removeEventListener('abort', onAbort));
  });
}

interface AutoRule {
  toolName: string | RegExp;
  inputPattern?: RegExp | ((input: unknown) => boolean);
}

/** Whether one of the rules is for this call. */
function matchesRule(rules: AutoRule[], toolName: string, input: unknown): boolean {
  for (const { toolName: name, inputPattern } of rules) {
    if (typeof name === 'string' ? name !== toolName : !matchesRegex(name, toolName)) continue;
    if (!inputPattern) return true;
    if (typeof inputPattern === 'function' ? inputPattern(input) : matchesRegex(inputPattern, JSON.stringify(input))) return true;
  }
  return false;
}

// ============================================================================
// Approval Manager
// ============================================================================

/**
 * Manages tool approval requests and responses.
 * 
 * @example Basic usage
 * ```typescript
 * const manager = new ApprovalManager();
 * 
 * // Register a handler
 * manager.onApprovalRequest(async (request) => {
 *   console.log(`Tool ${request.toolName} wants to run with:`, request.input);
 *   return await askUser(`Approve ${request.toolName}?`);
 * });
 * 
 * // Request approval
 * const approved = await manager.requestApproval({
 *   toolName: 'deleteFile',
 *   input: { path: '/important/file.txt' }
 * });
 * ```
 */
export class ApprovalManager extends SimpleEventEmitter {
  private pendingRequests = new Map<string, {
    request: ToolApprovalRequest;
    resolve: (approved: boolean) => void;
    reject: (error: Error) => void;
    timeout?: NodeJS.Timeout;
  }>();
  
  /** @internal Set by `setApprovalBackend()`: true while a backend answers for this manager. */
  hasBackend = false;
  /** @internal Stays among the handlers when the backend is taken away, and then answers nothing. */
  backendHandler?: ApprovalHandler;

  private handlers: ApprovalHandler[] = [];
  private defaultTimeout: number;
  private autoApprovePatterns: AutoRule[] = [];
  private autoDenyPatterns: AutoRule[] = [];

  constructor(options?: { defaultTimeout?: number }) {
    super();
    this.defaultTimeout = options?.defaultTimeout ?? 5 * 60 * 1000; // 5 minutes
  }

  /**
   * Register an approval handler.
   */
  onApprovalRequest(handler: ApprovalHandler): void {
    this.handlers.push(handler);
  }

  /**
   * Add auto-approve pattern.
   */
  addAutoApprove(toolName: string | RegExp, inputPattern?: RegExp | ((input: unknown) => boolean)): void {
    this.autoApprovePatterns.push({ toolName, inputPattern });
  }

  /**
   * Add auto-deny pattern.
   */
  addAutoDeny(toolName: string | RegExp, inputPattern?: RegExp | ((input: unknown) => boolean)): void {
    this.autoDenyPatterns.push({ toolName, inputPattern });
  }

  /**
   * Request approval for a tool call.
   */
  async requestApproval(options: {
    toolInvocationId?: string;
    toolName: string;
    input: unknown;
    reason?: string;
    timeout?: number;
    /** Stops waiting, and denies, when the run is cancelled. */
    signal?: AbortSignal;
    /** @internal Asked when no rule, handler or listener can answer, instead of waiting for the timeout. */
    fallback?: ApprovalHandler;
    /** Name of the agent that wants to run the tool. */
    agentName?: string;
    /** How risky the tool says it is: "low" to "critical". */
    riskLevel?: string;
    /** The agent itself: what a session approval belongs to. */
    owner?: object;
    /** @internal Approve the call unless a rule denies it: the agent's autonomy level lets it through. */
    autoApprove?: boolean;
    /** Told about changed arguments or feedback, before this method answers. */
    onDetails?: (details: ToolApprovalDetails) => void;
    /** @internal Told that no rule decides. Nobody is asked then, and this method answers `false`. */
    onUndecided?: () => void;
  }): Promise<boolean> {
    const { signal, fallback, owner } = options;
    if (signal?.aborted) return false;
    const requestId = randomUUID();
    const toolInvocationId = options.toolInvocationId || randomUUID();
    
    // Check auto-deny first (safety)
    if (matchesRule(this.autoDenyPatterns, options.toolName, options.input)) {
      this.emit('auto-denied', { toolName: options.toolName, input: options.input });
      return false;
    }
    
    // Check auto-approve
    const autoApproved = options.autoApprove || matchesRule(this.autoApprovePatterns, options.toolName, options.input);
    // A rule's own check may have cancelled the run.
    if (signal?.aborted) return false;
    if (autoApproved) {
      this.emit('auto-approved', { toolName: options.toolName, input: options.input });
      return true;
    }
    if (options.onUndecided) {
      options.onUndecided();
      return false;
    }

    const request: ToolApprovalRequest = {
      requestId,
      toolInvocationId,
      toolName: options.toolName,
      input: options.input,
      timestamp: Date.now(),
      reason: options.reason,
      ...(options.agentName ? { agentName: options.agentName } : {}),
      ...(options.riskLevel ? { riskLevel: options.riskLevel } : {}),
    };

    // If we have handlers, use them
    const turn = this === globalApprovalManager ? turnApproval() : undefined;
    const hasOwn = this.hasBackend || this.handlers.some((one) => one !== this.backendHandler) || this.listeners.has('approval-request');
    const inTurn = turn?.isDefault && hasOwn ? undefined : turn?.ask;
    const handlers = inTurn ? [inTurn]
      : this.handlers.length === 0 && fallback && !this.listeners.has('approval-request')
        ? [fallback]
        : this.handlers;
    if (handlers.length > 0) {
      for (const handler of handlers) {
        let details: ToolApprovalDetails | undefined;
        const context = options.onDetails
          ? { signal, owner, onDetails: (told: ToolApprovalDetails) => { details = told; } }
          : { signal, owner };
        try {
          const approved = signal
            ? await decideUnlessAborted(Promise.resolve(handler(request, context)), signal)
            : await (options.onDetails || owner ? handler(request, context) : handler(request));
          if (signal?.aborted) return false;
          const changed = details?.modifiedArgs;
          // The rule was only asked about the first arguments.
          if (approved && changed && matchesRule(this.autoDenyPatterns, options.toolName, changed)) {
            this.emit('auto-denied', { toolName: options.toolName, input: changed });
            return false;
          }
          if (details) options.onDetails?.(details);
          if (approved) return true;
        } catch (error) {
          // Handler failed, continue to next
        }
      }
      return false;
    }

    // Otherwise, emit event and wait for response
    const onAbort = () => this.cancel(requestId);
    signal?.addEventListener('abort', onAbort, { once: true });
    return new Promise<boolean>((resolve, reject) => {
      const timeout = setTimeout(() => {
        this.pendingRequests.delete(requestId);
        this.emit('timeout', request);
        resolve(false); // Default to deny on timeout
      }, timerDelay(options.timeout ?? this.defaultTimeout));

      this.pendingRequests.set(requestId, {
        request,
        resolve,
        reject,
        timeout,
      });

      this.emit('approval-request', request);
    }).finally(() => signal?.removeEventListener('abort', onAbort));
  }

  /**
   * Respond to an approval request.
   */
  respond(response: ToolApprovalResponse): void {
    const pending = this.pendingRequests.get(response.requestId);
    if (!pending) {
      throw new Error(`No pending request with ID: ${response.requestId}`);
    }

    if (pending.timeout) {
      clearTimeout(pending.timeout);
    }

    this.pendingRequests.delete(response.requestId);
    this.emit('approval-response', response);
    pending.resolve(response.approved);
  }

  /**
   * Get all pending approval requests.
   */
  getPendingRequests(): ToolApprovalRequest[] {
    return Array.from(this.pendingRequests.values()).map(p => p.request);
  }

  /**
   * Cancel a pending request.
   */
  cancel(requestId: string): void {
    const pending = this.pendingRequests.get(requestId);
    if (pending) {
      if (pending.timeout) {
        clearTimeout(pending.timeout);
      }
      this.pendingRequests.delete(requestId);
      pending.resolve(false);
    }
  }

  /**
   * Cancel all pending requests.
   */
  cancelAll(): void {
    for (const [requestId] of this.pendingRequests) {
      this.cancel(requestId);
    }
  }
}

// ============================================================================
// Global Instance
// ============================================================================

let globalApprovalManager: ApprovalManager | null = null;

/** @internal Who answers during one turn, for a chat bot that asks in its chat. */
export interface TurnApproval {
  /** Answers in place of the handlers of the shared manager. Its rules still count. */
  ask?: ApprovalHandler;
  /** The program's own handlers, listeners and backend come first: nobody wrote down that this bot is to ask in their place. */
  isDefault?: boolean;
  /** Asked about every tool of agents without an `approval` of their own. */
  gate?: ApprovalManager;
}

interface Turns { run<R>(turn: TurnApproval, body: () => R): R; getStore(): TurnApproval | undefined }
/** One for the process: `require('praisonai')` and `import 'praisonai'` each have their own copy of this module. */
const shared = globalThis as { [TURNS]?: Turns };
const TURNS = Symbol.for('praisonai.approvalTurns');

/** @internal The turns of all bots that ask in their chat. The first one makes the store; without one nothing is looked up. */
export const openTurns = (make: () => Turns): Turns => (shared[TURNS] ??= make());

/** @internal */
export const turnApproval = (): TurnApproval | undefined => shared[TURNS]?.getStore();

/**
 * Get the global approval manager.
 */
export function getApprovalManager(): ApprovalManager {
  if (!globalApprovalManager) {
    globalApprovalManager = new ApprovalManager();
  }
  return globalApprovalManager;
}

/**
 * Set a custom global approval manager.
 */
export function setApprovalManager(manager: ApprovalManager): void {
  globalApprovalManager = manager;
}

/**
 * For a tool that asks in its own `execute()`: ask the global manager, and give the arguments to
 * run with, which are those asked about or those the approver put in place. Throws on a refusal.
 * @internal
 */
export async function approvedArguments<T>(
  call: { toolName: string; input: T; reason: string; riskLevel?: string },
  context?: { agentName?: string; runId?: string; signal?: AbortSignal },
): Promise<T> {
  let details: ToolApprovalDetails = {};
  const approved = await getApprovalManager().requestApproval({
    ...call,
    toolInvocationId: context?.runId,
    agentName: context?.agentName,
    onDetails: (told) => { details = told; },
    signal: context?.signal,
    // Nobody to ask in code: the terminal is asked, and without one the call is refused.
    fallback: createCLIApprovalPrompt(),
  });
  const { modifiedArgs, feedback } = details;
  if (!approved) throw new ToolApprovalDeniedError(call.toolName, call.input, feedback);
  return modifiedArgs && Object.keys(modifiedArgs).length > 0 ? modifiedArgs as T : call.input;
}

// ============================================================================
// Tool Wrapper
// ============================================================================

/**
 * Wrap a tool with approval requirement.
 * 
 * @example
 * ```typescript
 * const deleteFile = withApproval({
 *   name: 'deleteFile',
 *   needsApproval: true,
 *   execute: async (args) => {
 *     await fs.unlink(args.path);
 *     return { success: true };
 *   }
 * });
 * ```
 */
export function withApproval<TInput, TOutput>(options: {
  name: string;
  description?: string;
  needsApproval?: boolean | ((input: TInput) => boolean | Promise<boolean>);
  execute: (input: TInput) => Promise<TOutput>;
  onDenied?: (input: TInput) => TOutput | Promise<TOutput>;
  approvalManager?: ApprovalManager;
}): (input: TInput) => Promise<TOutput> {
  const manager = options.approvalManager || getApprovalManager();

  return async (input: TInput): Promise<TOutput> => {
    // Check if approval is needed
    let needsApproval = false;
    if (typeof options.needsApproval === 'function') {
      needsApproval = await options.needsApproval(input);
    } else {
      needsApproval = options.needsApproval ?? false;
    }

    if (needsApproval) {
      const approved = await manager.requestApproval({
        toolName: options.name,
        input,
        reason: options.description,
        onDetails: ({ modifiedArgs }) => {
          if (modifiedArgs && Object.keys(modifiedArgs).length > 0) input = modifiedArgs as TInput;
        },
        // A manager passed in is answered by its owner; the shared one may have nobody to ask.
        fallback: options.approvalManager ? undefined : createCLIApprovalPrompt(),
      });

      if (!approved) {
        if (options.onDenied) {
          return options.onDenied(input);
        }
        throw new ToolApprovalDeniedError(options.name, input);
      }
    }

    return options.execute(input);
  };
}

// ============================================================================
// Errors
// ============================================================================

/**
 * Error thrown when tool approval is denied.
 */
export class ToolApprovalDeniedError extends Error {
  readonly toolName: string;
  readonly input: unknown;

  constructor(toolName: string, input: unknown, feedback?: string | null) {
    super(`Tool approval denied for: ${toolName}${feedback ? `. Do not retry it as it is. Guidance: ${feedback}` : ''}`);
    this.name = 'ToolApprovalDeniedError';
    this.toolName = toolName;
    this.input = input;
  }
}

/**
 * Error thrown when tool approval times out.
 */
export class ToolApprovalTimeoutError extends Error {
  readonly toolName: string;
  readonly input: unknown;

  constructor(toolName: string, input: unknown) {
    super(`Tool approval timed out for: ${toolName}`);
    this.name = 'ToolApprovalTimeoutError';
    this.toolName = toolName;
    this.input = input;
  }
}

// ============================================================================
// CLI Approval Prompt
// ============================================================================

let warnedNoTerminal = false;

/** Nobody can answer a prompt here: refuse, and say once how to answer without a terminal. */
function refuseWithoutTerminal(toolName: string): false {
  if (!warnedNoTerminal) {
    warnedNoTerminal = true;
    console.warn(
      `[praisonai] Tool "${toolName}" was refused: it needs approval and there is no terminal to ask on. ` +
      'Call setApprovalBackend(...) or pass your own ApprovalManager to answer in code.'
    );
  }
  return false;
}

/** The question being asked on each input: two at once would share one answer. */
const asking = new WeakMap<object, Promise<unknown>>();

/** @internal Ask once the questions before it on the same input are answered. */
export function askInTurn<T>(input: object, ask: () => Promise<T>): Promise<T> {
  const answer = (asking.get(input) ?? Promise.resolve()).then(ask);
  asking.set(input, answer.catch(() => undefined));
  return answer;
}

/**
 * @internal Text as the terminal can show it: characters that move the cursor, change
 * colours or turn the reading direction are written out, so that what is asked
 * about cannot hide or replace a part of the question. Line ends and tabs stay.
 */
export function printable(text: string): string {
  // eslint-disable-next-line no-control-regex
  return text.replace(/[\x00-\x08\x0b-\x1f\x7f-\x9f\u061c\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff]/g, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, '0')}`);
}

/**
 * Create a CLI-based approval prompt. Questions on the same input are asked one
 * after the other.
 *
 * Without a terminal on stdin it refuses instead of waiting for an answer that
 * cannot come. Pass `input` to read answers from another stream, or from a pipe
 * (`input: process.stdin`); the end of that stream counts as a refusal.
 * 
 * @example
 * ```typescript
 * const manager = getApprovalManager();
 * manager.onApprovalRequest(createCLIApprovalPrompt());
 * ```
 */
export function createCLIApprovalPrompt(options?: {
  /** Custom prompt message */
  promptMessage?: (request: ToolApprovalRequest) => string;
  /** Input stream (default: process.stdin) */
  input?: NodeJS.ReadableStream;
  /** Output stream (default: process.stdout) */
  output?: NodeJS.WritableStream;
}): ApprovalHandler {
  const ask: ApprovalHandler = async (request, context) => {
    const readline = await import('readline');
    const rl = readline.createInterface({
      input: options?.input || process.stdin,
      output: options?.output || process.stdout,
    });

    const message = options?.promptMessage
      ? options.promptMessage(request)
      : printable(
        `\n🔐 Tool "${request.toolName}" requires approval.\n` +
        `   Input: ${JSON.stringify(request.input, null, 2)}\n` +
        (request.reason ? `   Reason: ${request.reason}\n` : '') +
        `\nApprove? (y/n): `
      );

    const { signal } = context ?? {};
    const close = () => rl.close();
    return new Promise<boolean>((resolve) => {
      // Ctrl+D, the end of the input or a cancelled run: no answer is a no.
      rl.once('close', () => resolve(false));
      signal?.addEventListener('abort', close, { once: true });
      if (signal?.aborted) close();
      else rl.question(message, (answer) => {
        const approved = answer.toLowerCase().startsWith('y');
        resolve(approved);
        rl.close();
        console.log(approved ? '✅ Approved' : '❌ Denied');
      });
    }).finally(() => signal?.removeEventListener('abort', close));
  };

  return async (request, context): Promise<boolean> => {
    if (!options?.input && !(typeof process !== 'undefined' && process.stdin?.isTTY)) {
      return refuseWithoutTerminal(request.toolName);
    }
    return askInTurn(options?.input ?? process.stdin, () => ask(request, context));
  };
}

// ============================================================================
// Dangerous Tool Patterns
// ============================================================================

/**
 * Common dangerous patterns that should require approval.
 */
export const DANGEROUS_PATTERNS = {
  /** File deletion patterns */
  fileDelete: /\b(rm|delete|remove|unlink)\b.*\b(file|dir|folder|path)\b/i,
  /** Database destructive patterns */
  dbDestructive: /\b(DROP|DELETE|TRUNCATE|ALTER)\b/i,
  /** Shell command patterns */
  shellDangerous: /\b(rm\s+-rf|sudo|chmod|chown|mkfs|dd\s+if=)\b/i,
  /** Network patterns */
  networkSensitive: /\b(curl|wget|fetch)\b.*\b(password|token|secret|key)\b/i,
};

/**
 * Check if input matches any dangerous pattern.
 */
export function isDangerous(input: unknown): boolean {
  const str = typeof input === 'string' ? input : JSON.stringify(input);
  return Object.values(DANGEROUS_PATTERNS).some(pattern => pattern.test(str));
}

/**
 * Create a needsApproval function that checks for dangerous patterns.
 */
export function createDangerousPatternChecker(
  additionalPatterns?: RegExp[]
): (input: unknown) => boolean {
  const patterns = [
    ...Object.values(DANGEROUS_PATTERNS),
    ...(additionalPatterns || []),
  ];

  return (input: unknown): boolean => {
    const str = typeof input === 'string' ? input : JSON.stringify(input);
    return patterns.some(pattern => matchesRegex(pattern, str));
  };
}
