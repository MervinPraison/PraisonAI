/**
 * Callback Registry - Global callback system for PraisonAI TypeScript
 * 
 * Provides display and approval callbacks matching Python's callback system.
 * 
 * @example
 * ```typescript
 * import { registerDisplayCallback, registerApprovalCallback } from 'praisonai';
 * 
 * // Called for every answer of every agent
 * registerDisplayCallback('interaction', (data) => {
 *   console.log(`${data.agentName}:`, data.content);
 * });
 * 
 * // Asked by requestApproval() in your own code, not by an agent
 * registerApprovalCallback(async (action) => ({ approved: action.risk === 'low' }));
 * ```
 */

import { HooksManager, shareHooks, type HookEvent } from './manager';

/**
 * Display callback function type
 */
export type DisplayCallbackFn = (data: DisplayCallbackData) => void | Promise<void>;

/**
 * Display callback data
 */
export interface DisplayCallbackData {
    type: string;
    content?: string;
    agentName?: string;
    toolName?: string;
    timestamp: number;
    metadata?: Record<string, any>;
}

/**
 * Approval request
 */
export interface ApprovalRequest {
    action: string;
    arguments: Record<string, any>;
    risk: 'low' | 'medium' | 'high' | 'critical';
    toolName?: string;
    agentName?: string;
    description?: string;
}

/**
 * Approval decision
 */
export interface ApprovalDecision {
    approved: boolean;
    reason?: string;
    modifiedArgs?: Record<string, any>;
}

/**
 * Approval callback function type
 */
export type ApprovalCallbackFn = (
    request: ApprovalRequest
) => ApprovalDecision | Promise<ApprovalDecision>;

// Global callback registries
const syncDisplayCallbacks = new Map<string, DisplayCallbackFn[]>();
const asyncDisplayCallbacks = new Map<string, DisplayCallbackFn[]>();
let approvalCallback: ApprovalCallbackFn | null = null;

/** The types that agents fire, as in Python: the hook event, and what of its context is told. */
const AGENT_EVENTS: Record<string, { event: HookEvent; tell: (context: any) => Partial<DisplayCallbackData> | undefined }> = {
    interaction: {
        event: 'run_completed',
        tell: ({ status, prompt, response, durationMs }) =>
            (status === 'completed' ? { content: response, metadata: { prompt, durationMs } } : undefined),
    },
    error: {
        event: 'run_completed',
        tell: ({ status, prompt, error }) => (status === 'error' ? { content: error, metadata: { prompt } } : undefined),
    },
    tool_call: {
        event: 'post_tool_call',
        tell: ({ toolName, args, result, error, durationMs }) => ({ toolName, metadata: { args, result, error, durationMs } }),
    },
    llm_start: { event: 'pre_llm_call', tell: ({ model }) => ({ metadata: { model } }) },
    llm_end: {
        event: 'post_llm_call',
        tell: ({ model, response, usage, error, durationMs }) => ({ content: response, metadata: { model, usage, error, durationMs } }),
    },
};

let stopListening: (() => void) | undefined;

/** Let agents run hooks for the types above that have a callback, and for no others. */
function listenToAgents(): void {
    stopListening?.();
    stopListening = undefined;
    const wanted = Object.keys(AGENT_EVENTS).filter((type) =>
        syncDisplayCallbacks.get(type)?.length || asyncDisplayCallbacks.get(type)?.length);
    if (wanted.length === 0) return;
    const hooks = new HooksManager({ workspacePath: '' }); // no process.cwd() in a webview
    for (const type of wanted) {
        const { event, tell } = AGENT_EVENTS[type];
        hooks.register(event, (context) => {
            const data = tell(context);
            // Not awaited: a callback watches, and must not hold up the agent.
            if (data) void executeCallback(type, { agentName: context.agentName, ...data });
        });
    }
    stopListening = shareHooks(hooks);
}

/** Run a callback. What it throws, now or later, is logged and does not reach the caller. */
async function run(callback: DisplayCallbackFn, data: DisplayCallbackData): Promise<void> {
    try {
        await callback(data);
    } catch (error) {
        console.error(`[Callback] Error in ${data.type} callback:`, error);
    }
}

/**
 * Register a display callback for a specific type.
 *
 * Every agent of the process fires five types, those of Python: `interaction` (an answer;
 * `metadata.prompt` is the question), `error` (a failed run), `tool_call` (after each call,
 * with `metadata.args` and `metadata.result`), `llm_start` and `llm_end`. Any other type
 * is fired only by your own `executeCallback()`. With `isAsync`, `executeCallback()` waits
 * for the callback; an agent never does.
 *
 * The display module has a function of the same name, without a type, which the package
 * exports as `registerDisplay`.
 */
export function registerDisplayCallback(
    displayType: string,
    callback: DisplayCallbackFn,
    isAsync: boolean = false
): void {
    const registry = isAsync ? asyncDisplayCallbacks : syncDisplayCallbacks;

    if (!registry.has(displayType)) {
        registry.set(displayType, []);
    }

    registry.get(displayType)!.push(callback);
    listenToAgents();
}

/**
 * Unregister a display callback
 */
export function unregisterDisplayCallback(
    displayType: string,
    callback: DisplayCallbackFn
): boolean {
    for (const registry of [syncDisplayCallbacks, asyncDisplayCallbacks]) {
        const callbacks = registry.get(displayType);
        if (callbacks) {
            const index = callbacks.indexOf(callback);
            if (index !== -1) {
                callbacks.splice(index, 1);
                listenToAgents();
                return true;
            }
        }
    }
    return false;
}

/**
 * Register the function that answers {@link requestApproval} in your own code. An agent
 * does not ask it (in Python neither): for tool calls use the `approval` option of the
 * agent, or `setApprovalBackend()`.
 */
export function registerApprovalCallback(callback: ApprovalCallbackFn): void {
    approvalCallback = callback;
}

/**
 * Clear approval callback
 */
export function clearApprovalCallback(): void {
    approvalCallback = null;
}

/**
 * Execute sync callbacks for a display type
 */
export function executeSyncCallback(
    displayType: string,
    data: Omit<DisplayCallbackData, 'type' | 'timestamp'>
): void {
    const callbacks = syncDisplayCallbacks.get(displayType);
    if (!callbacks) return;

    const fullData: DisplayCallbackData = {
        type: displayType,
        timestamp: Date.now(),
        ...data,
    };

    for (const callback of callbacks) {
        void run(callback, fullData);
    }
}

/**
 * Execute all callbacks (sync and async) for a display type
 */
export async function executeCallback(
    displayType: string,
    data: Omit<DisplayCallbackData, 'type' | 'timestamp'>
): Promise<void> {
    const fullData: DisplayCallbackData = {
        type: displayType,
        timestamp: Date.now(),
        ...data,
    };

    // Execute sync callbacks
    const syncCallbacks = syncDisplayCallbacks.get(displayType) ?? [];
    for (const callback of syncCallbacks) {
        void run(callback, fullData);
    }

    // Execute async callbacks
    const asyncCallbacks = asyncDisplayCallbacks.get(displayType) ?? [];
    await Promise.all(asyncCallbacks.map((callback) => run(callback, fullData)));
}

/**
 * Request approval for an action
 */
export async function requestApproval(
    request: ApprovalRequest
): Promise<ApprovalDecision> {
    if (!approvalCallback) {
        // No callback registered - default behavior by risk level
        if (request.risk === 'low') {
            return { approved: true };
        }
        console.warn(
            `[Approval] No callback registered. Denying ${request.risk} risk action: ${request.action}`
        );
        return { approved: false, reason: 'No approval callback registered' };
    }

    try {
        return await approvalCallback(request);
    } catch (error) {
        console.error(`[Approval] Error in approval callback:`, error);
        return { approved: false, reason: 'Approval callback error' };
    }
}

/**
 * Check if approval callback is registered
 */
export function hasApprovalCallback(): boolean {
    return approvalCallback !== null;
}

/**
 * Get registered display types
 */
export function getRegisteredDisplayTypes(): string[] {
    const types = new Set<string>();
    for (const key of syncDisplayCallbacks.keys()) types.add(key);
    for (const key of asyncDisplayCallbacks.keys()) types.add(key);
    return Array.from(types);
}

/**
 * Clear all callbacks
 */
export function clearAllCallbacks(): void {
    syncDisplayCallbacks.clear();
    asyncDisplayCallbacks.clear();
    listenToAgents();
    approvalCallback = null;
}

/**
 * Common display types. Agents fire the first five; the others are names for your own use.
 */
export const DisplayTypes = {
    INTERACTION: 'interaction',
    ERROR: 'error',
    TOOL_CALL: 'tool_call',
    LLM_START: 'llm_start',
    LLM_END: 'llm_end',
    AGENT_OUTPUT: 'agent_output',
    AGENT_THINKING: 'agent_thinking',
    TOOL_RESULT: 'tool_result',
    LLM_REQUEST: 'llm_request',
    LLM_RESPONSE: 'llm_response',
    WARNING: 'warning',
    INFO: 'info',
    DEBUG: 'debug',
    WORKFLOW_START: 'workflow_start',
    WORKFLOW_COMPLETE: 'workflow_complete',
    STEP_START: 'step_start',
    STEP_COMPLETE: 'step_complete',
} as const;

export type DisplayType = typeof DisplayTypes[keyof typeof DisplayTypes];

// Default export for convenience
export default {
    registerDisplayCallback,
    unregisterDisplayCallback,
    registerApprovalCallback,
    clearApprovalCallback,
    executeSyncCallback,
    executeCallback,
    requestApproval,
    hasApprovalCallback,
    getRegisteredDisplayTypes,
    clearAllCallbacks,
    DisplayTypes,
};
