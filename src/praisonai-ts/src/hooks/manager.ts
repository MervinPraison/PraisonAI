/**
 * HooksManager - Cascade Hooks System for PraisonAI TypeScript
 * 
 * Provides event hooks similar to Python HooksManager, allowing custom actions
 * before/after agent operations.
 * 
 * Features:
 * - Pre/post hooks for read, write, command, prompt, LLM, and tool operations
 * - JSON configuration support
 * - Async/sync hook execution
 * - Multi-agent safe
 * 
 * @example
 * ```typescript
 * import { HooksManager, createHooksManager } from 'praisonai';
 * 
 * const hooks = createHooksManager();
 * 
 * hooks.register('pre_llm_call', async (context) => {
 *   console.log('Before LLM call:', context.prompt);
 *   return context; // Can modify
 * });
 * 
 * hooks.register('post_tool_call', async (context) => {
 *   console.log('Tool result:', context.result);
 * });
 * ```
 */

import { randomUUID } from '../utils/uuid';
import { timerDelay } from '../utils/timers';
import { Logger } from '../utils/logger';

/**
 * The moments at which an {@link Agent} runs hooks.
 *
 * Every context holds `agent`, `agentName`, `agentId` (all the agent's name) and
 * `sessionId`, and what is listed below. A handler may return the context, changed
 * or not; one that returns nothing leaves the context as it is, with any change
 * made to it. Returning `null` from an event marked "can block" stops the
 * operation: a tool call is refused and the model is told so, anything else fails
 * the run. From the other events `null` changes nothing.
 *
 * A handler that throws, or takes longer than its `timeout`, is skipped: a warning
 * is logged and the operation goes on. One that guards something should stop it
 * instead. Give it `blockOnFailure: true`, in the third argument of
 * {@link HooksManager.register} or beside `handler` in an Agent's `hooks` list.
 *
 * One turn, in order:
 *
 * | Event | When | Context | A handler can |
 * | --- | --- | --- | --- |
 * | `run_started` | before anything else of a run | `prompt` | block |
 * | `pre_user_prompt` | the prompt arrived; the changed one is also what is remembered | `prompt` | change `prompt`, block |
 * | `agent_start` | the turn begins; a change is only sent, not remembered | `prompt`, `taskName`... | change `prompt`, block |
 * | `pre_llm_call` | before each request to the model | `model`, `prompt` (the newest user message), `messages`, `temperature`, `tools` | change `prompt`, `messages`, `temperature` for this request, block |
 * | `post_llm_call` | after each request, also a failed one | the same, and `response`, `toolCalls`, `usage`, `finishReason`, `durationMs`, or `error` | change `response` |
 * | `pre_tool_call` | before each tool call, and before approval is asked | `toolName`, `name`, `args`, `callId` | change `args`, block |
 * | `pre_mcp_tool_use` | the same, for a tool of an MCP server | the same | change `args`, block |
 * | `pre_run_command` | the same, for `execute_command`, `run_command`, `bash`, `shell` | the same, and `command` | change `command` or `args`, block |
 * | `pre_read_code` | the same, for `read_file`, `read_code` | the same, and `filePath` | change `filePath` or `args`, block |
 * | `pre_write_code` | the same, for `write_file`, `edit_file`, `create_file`, `apply_patch`, `write_code` | the same, and `filePath`, `content` | change those or `args`, block |
 * | `post_mcp_tool_use`, `post_run_command`, `post_read_code`, `post_write_code` | after such a call, also a failed one | as before it, and `result` or `error`, `durationMs` | change `result` |
 * | `post_tool_call` | after each tool call that ran, also a failed one | `toolName`, `name`, `args`, `callId`, `result` or `error`, `durationMs` | change `result` |
 * | `agent_complete` | the answer passed the guardrails and is about to be kept | `prompt`, `response`, `taskName`... | change `response` |
 * | `post_user_prompt` | the prompt was answered | `prompt`, `response` | watch |
 * | `run_completed` | the end of every run that started, also a failed or cancelled one | `prompt`, `status` (`completed`, `error`, `cancelled`), `response` or `error`, `durationMs` | watch |
 *
 * The file and command events go by the name of the tool (`readFile` counts as
 * `read_file`, `acp_edit_file` as `edit_file`). Tokens that were already streamed cannot be
 * taken back, so a changed `response` then only changes the answer that is
 * returned and kept; use `stream: false` to change it before anyone sees it.
 * With a managed `backend` or a `runtime` the tools and model calls run
 * elsewhere: only the run, prompt and agent events fire.
 */
export type HookEvent = typeof HOOK_EVENTS[number];

/** Every {@link HookEvent}. */
export const HOOK_EVENTS = [
    'pre_read_code', 'post_read_code',
    'pre_write_code', 'post_write_code',
    'pre_run_command', 'post_run_command',
    'pre_user_prompt', 'post_user_prompt',
    'pre_mcp_tool_use', 'post_mcp_tool_use',
    'pre_llm_call', 'post_llm_call',
    'pre_tool_call', 'post_tool_call',
    'agent_start', 'agent_complete',
    'run_started', 'run_completed',
] as const;

/**
 * Hook handler function type
 */
export type HookHandler<T = any> = (
    context: T
) => Promise<T | null | void> | T | null | void;

/**
 * Result of hook execution
 */
export interface HookResult {
    success: boolean;
    blocked: boolean;
    modifiedContext?: any;
    error?: string;
    duration: number;
}

/**
 * Single hook configuration
 */
export interface HookConfig {
    id: string;
    event: HookEvent;
    handler: HookHandler;
    enabled: boolean;
    priority: number;
    timeout: number;
    /** Whether a failure of the handler blocks, at the events that can block (default: false). */
    blockOnFailure: boolean;
}

/** What {@link HooksManager.register} takes besides the event and its handler. */
export type HookOptions = Partial<Omit<HookConfig, 'id' | 'event' | 'handler'>>;

/**
 * HooksManager configuration
 */
export interface HooksManagerConfig {
    /** Global timeout in ms */
    timeout?: number;
    /** Enable all hooks */
    enabled?: boolean;
    /** Enable logging */
    logging?: boolean;
    /** Workspace path for config file discovery */
    workspacePath?: string;
}

let hookCount = 0;

/**
 * HooksManager - Central hook orchestration
 */
export class HooksManager {
    private _id?: string;
    private hooks: Map<HookEvent, HookConfig[]> = new Map();
    private config: Required<HooksManagerConfig>;
    private loaded: boolean = false;

    constructor(config: HooksManagerConfig = {}) {
        this.config = {
            timeout: config.timeout ?? 30000,
            enabled: config.enabled ?? true,
            logging: config.logging ?? false,
            workspacePath: config.workspacePath ?? globalThis.process?.cwd?.() ?? '', // A page and a Worker have no folder.
        };
    }

    /** Made when first read: Cloudflare Workers allow no random values where an agent at module level is made. */
    get id(): string {
        return this._id ??= randomUUID();
    }

    /**
     * Register a hook handler for an event
     */
    register(
        event: HookEvent,
        handler: HookHandler,
        options: HookOptions = {}
    ): string {
        const hookConfig: HookConfig = {
            id: `hook-${++hookCount}`,
            event,
            handler,
            enabled: options.enabled ?? true,
            priority: options.priority ?? 0,
            timeout: options.timeout ?? this.config.timeout,
            blockOnFailure: options.blockOnFailure ?? false,
        };

        if (!this.hooks.has(event)) {
            this.hooks.set(event, []);
        }

        const eventHooks = this.hooks.get(event)!;
        eventHooks.push(hookConfig);

        // Sort by priority (higher first)
        eventHooks.sort((a, b) => b.priority - a.priority);

        this.log(`Registered hook for ${event}: ${hookConfig.id}`);
        return hookConfig.id;
    }

    /**
     * Unregister a hook by ID
     */
    unregister(hookId: string): boolean {
        for (const [event, hooks] of this.hooks) {
            const index = hooks.findIndex(h => h.id === hookId);
            if (index !== -1) {
                hooks.splice(index, 1);
                this.log(`Unregistered hook: ${hookId}`);
                return true;
            }
        }
        return false;
    }

    /**
     * Execute all hooks for an event
     */
    async execute<T = any>(event: HookEvent, context: T): Promise<HookResult> {
        if (!this.config.enabled) {
            return { success: true, blocked: false, modifiedContext: context, duration: 0 };
        }

        const startTime = Date.now();
        let currentContext = context;
        let blocked = false;

        const eventHooks = this.hooks.get(event) ?? [];

        for (const hook of eventHooks) {
            if (!hook.enabled) continue;

            try {
                const result = await this.executeWithTimeout(
                    hook.handler(currentContext),
                    hook.timeout
                );

                if (result === null) {
                    // Hook returned null - block the operation
                    blocked = true;
                    this.log(`Hook ${hook.id} blocked ${event}`);
                    break;
                }

                // `(ctx) => seen.push(ctx)` returns a number, which is no context.
                if (typeof result === 'object' || (result !== undefined && typeof currentContext !== 'object')) {
                    currentContext = result as T;
                }

                this.log(`Hook ${hook.id} executed for ${event}`);
            } catch (error) {
                const errorMsg = error instanceof Error ? error.message : String(error);
                void Logger.warnAlways(`A ${event} hook failed${hook.blockOnFailure ? '' : ' and was skipped'}: ${errorMsg}`);

                if (hook.blockOnFailure) {
                    return {
                        success: false,
                        blocked: true,
                        error: errorMsg,
                        duration: Date.now() - startTime,
                    };
                }
            }
        }

        return {
            success: true,
            blocked,
            modifiedContext: currentContext,
            duration: Date.now() - startTime,
        };
    }

    /**
     * Execute with timeout
     */
    private async executeWithTimeout<T>(
        promise: Promise<T> | T,
        timeout: number
    ): Promise<T> {
        if (!(promise instanceof Promise)) {
            return promise;
        }

        let timer: ReturnType<typeof setTimeout> | undefined;
        try {
            return await Promise.race([
                promise,
                new Promise<T>((_, reject) => {
                    timer = setTimeout(() => reject(new Error(`Hook timeout after ${timeout}ms`)), timerDelay(timeout));
                }),
            ]);
        } finally {
            if (timer !== undefined) clearTimeout(timer);
        }
    }

    /**
     * Check if any hooks are registered for an event
     */
    hasHooks(event: HookEvent): boolean {
        const hooks = this.hooks.get(event);
        return hooks !== undefined && hooks.some(h => h.enabled);
    }

    /**
     * Get all registered hooks for an event
     */
    getHooks(event: HookEvent): readonly HookConfig[] {
        return Object.freeze([...(this.hooks.get(event) ?? [])]);
    }

    /**
     * Get all registered events
     */
    getEvents(): HookEvent[] {
        return Array.from(this.hooks.keys());
    }

    /**
     * Enable/disable a specific hook
     */
    setEnabled(hookId: string, enabled: boolean): boolean {
        for (const hooks of this.hooks.values()) {
            const hook = hooks.find(h => h.id === hookId);
            if (hook) {
                hook.enabled = enabled;
                return true;
            }
        }
        return false;
    }

    /**
     * Enable/disable all hooks
     */
    setGlobalEnabled(enabled: boolean): void {
        this.config.enabled = enabled;
    }

    /**
     * Clear all hooks for an event or all events
     */
    clear(event?: HookEvent): void {
        if (event) {
            this.hooks.delete(event);
        } else {
            this.hooks.clear();
        }
    }

    /**
     * Get statistics
     */
    getStats(): {
        enabled: boolean;
        totalHooks: number;
        events: string[];
        hooksByEvent: Record<string, number>;
    } {
        const hooksByEvent: Record<string, number> = {};
        let totalHooks = 0;

        for (const [event, hooks] of this.hooks) {
            hooksByEvent[event] = hooks.length;
            totalHooks += hooks.length;
        }

        return {
            enabled: this.config.enabled,
            totalHooks,
            events: Array.from(this.hooks.keys()),
            hooksByEvent,
        };
    }

    /**
     * Load script hooks from a JSON file: `configPath`, else `.praisonai/hooks.json`
     * or `.praison/hooks.json` in the workspace. Does nothing when there is none.
     *
     * ```json
     * { "timeout": 30, "hooks": { "pre_run_command": "./check.sh",
     *   "post_write_code": { "command": "./format.sh", "block_on_failure": false } } }
     * ```
     *
     * Each command runs without a shell, in the workspace, with the context in
     * `PRAISON_HOOK_CONTEXT` (JSON) and its simple fields in `PRAISON_HOOK_<NAME>`.
     * With `block_on_failure` an exit code other than 0 blocks. Output starting with
     * `MODIFIED:` replaces the command, prompt, content or response, or, when it is a
     * JSON object, those fields of the context. Timeouts are in seconds, as in Python;
     * in a `.praison/hooks.json` they stay in milliseconds.
     */
    async loadConfig(configPath?: string): Promise<void> {
        const { readHooksConfig } = await import('./script-hooks');
        const config = await readHooksConfig(this.config.workspacePath, configPath);
        this.loaded = true;
        if (!config) return;
        this.config.enabled = config.enabled ?? this.config.enabled;
        this.config.timeout = config.timeout ?? this.config.timeout;
        for (const { event, handler, ...options } of config.hooks) this.register(event, handler, options);
        this.log(`Loaded ${config.hooks.length} hooks from ${config.path}`);
    }

    private log(message: string, level: 'info' | 'error' = 'info'): void {
        if (this.config.logging) {
            const prefix = `[HooksManager]`;
            if (level === 'error') {
                console.error(`${prefix} ${message}`);
            } else {
                console.log(`${prefix} ${message}`);
            }
        }
    }
}

/** Managers that every agent listens to, besides the one in its own `hooks` option. */
export const sharedHooks: HooksManager[] = [];

/** Let every agent run the hooks of `manager` too (plugins do). The function returned takes it out again. */
export function shareHooks(manager: HooksManager): () => void {
    if (!sharedHooks.includes(manager)) sharedHooks.push(manager);
    return () => {
        const at = sharedHooks.indexOf(manager);
        if (at !== -1) sharedHooks.splice(at, 1);
    };
}

/**
 * Create a HooksManager instance
 */
export function createHooksManager(config?: HooksManagerConfig): HooksManager {
    return new HooksManager(config);
}

/**
 * Create pre-configured hooks for common patterns
 */
export function createLoggingHooks(
    logger: (event: string, context: any) => void = console.log
): HooksManager {
    const manager = new HooksManager({ logging: true });

    const events: HookEvent[] = [
        'pre_llm_call', 'post_llm_call',
        'pre_tool_call', 'post_tool_call',
        'agent_start', 'agent_complete',
    ];

    for (const event of events) {
        manager.register(event, (ctx) => {
            logger(event, ctx);
            return ctx;
        });
    }

    return manager;
}

/**
 * Create hooks with validation
 */
export function createValidationHooks(
    validator: (event: HookEvent, context: any) => boolean | { valid: boolean; reason?: string }
): HooksManager {
    const manager = new HooksManager();

    const preEvents: HookEvent[] = [
        'pre_llm_call', 'pre_tool_call', 'pre_write_code', 'pre_run_command',
    ];

    for (const event of preEvents) {
        manager.register(event, (ctx) => {
            const result = validator(event, ctx);
            const isValid = typeof result === 'boolean' ? result : result.valid;

            if (!isValid) {
                const reason = typeof result === 'object' ? result.reason : 'Validation failed';
                console.warn(`[Hooks] Validation failed for ${event}: ${reason}`);
                return null; // Block the operation
            }

            return ctx;
        }, { blockOnFailure: true });
    }

    return manager;
}

// Default export
export default HooksManager;
