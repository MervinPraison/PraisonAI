/**
 * The hooks of an agent. They come from two places: its own `hooks` option, and
 * the managers every agent listens to (`shareHooks()`, used by plugins). Without
 * either, each point below costs one check; with one, `hook-points.ts` is loaded
 * and does the work. When each event fires is described on `HookEvent`.
 */
import { HOOK_EVENTS, HooksManager, sharedHooks, type HookEvent, type HookHandler, type HookOptions } from '../../hooks/manager';
import { Logger } from '../../utils/logger';

type Context = Record<string, any>;

// ----------------------------------------------------------- the `hooks` option

/** The names of Python's `hooks` package (and of `PluginHook`) for the same moments. */
export const PYTHON_HOOK_EVENTS = {
  before_agent: 'agent_start',
  after_agent: 'agent_complete',
  before_tool: 'pre_tool_call',
  after_tool: 'post_tool_call',
  before_llm: 'pre_llm_call',
  after_llm: 'post_llm_call',
} as const satisfies Record<string, HookEvent>;

export type PythonHookEvent = keyof typeof PYTHON_HOOK_EVENTS;

/** `HooksConfig` (`beforeTool`, ...): handlers called with a name and a value, which only watch. */
const CONFIG_HOOKS: Record<string, { event: HookEvent; args: (context: Context) => unknown[] }> = {
  beforeTool: { event: 'pre_tool_call', args: (context) => [context.toolName, context.args] },
  afterTool: { event: 'post_tool_call', args: (context) => [context.toolName, context.result] },
  beforeAgent: { event: 'agent_start', args: (context) => [context.agentName, context.prompt] },
  afterAgent: { event: 'agent_complete', args: (context) => [context.agentName, context.response] },
};

/** The manager behind an agent's `hooks` option. A name that never fires is said aloud. */
export function resolveAgentHooks(hooks: unknown, agentName: string): HooksManager | undefined {
  if (!hooks) return undefined;
  const unknown = (event: string) => void Logger.warnAlways(
    `Agent ${agentName}: no hook event is called "${event}", so its handler never runs. Events: ${HOOK_EVENTS.join(', ')}.`);
  // Recognised by shape too: `instanceof` fails across two copies of the package.
  if (hooks instanceof HooksManager || typeof (hooks as HooksManager).execute === 'function') {
    const manager = hooks as HooksManager;
    for (const event of manager.getEvents()) if (!HOOK_EVENTS.includes(event)) unknown(event);
    return manager;
  }
  const manager = new HooksManager();
  const pairs: Array<[string, unknown, HookOptions?]> = Array.isArray(hooks)
    ? hooks.map(({ event, handler, ...options }) => [event, handler, options])
    : Object.entries(hooks as object);
  for (const [name, handlers, options] of pairs) {
    const config = Object.prototype.hasOwnProperty.call(CONFIG_HOOKS, name) ? CONFIG_HOOKS[name] : undefined;
    const event = config?.event ?? (PYTHON_HOOK_EVENTS as Record<string, HookEvent>)[name] ?? (name as HookEvent);
    if (!HOOK_EVENTS.includes(event)) {
      unknown(name);
      continue;
    }
    for (const handler of Array.isArray(handlers) ? handlers : [handlers]) {
      if (typeof handler !== 'function') continue;
      manager.register(event, config
        ? async (context) => { await handler(...config.args(context)); }
        : handler as HookHandler, options);
    }
  }
  return manager;
}

/** The agent whose hooks run. */
export interface HookedAgent {
  name: string;
  getHooks(): HooksManager | undefined;
  getSessionId(): string;
  lastStopReason?: unknown;
}

function managersOf(own: HooksManager | undefined): HooksManager[] {
  if (!own) return [...sharedHooks];
  return [own, ...sharedHooks.filter((manager) => manager !== own)];
}

/** Whether any hook waits for one of `events`. */
export function hasAnyHook(own: HooksManager | undefined, ...events: HookEvent[]): boolean {
  if (!own && sharedHooks.length === 0) return false;
  return managersOf(own).some((manager) => events.some((event) => manager.hasHooks(event)));
}

/** Run the hooks of `event`, each seeing what the one before returned. `null` means that one blocked. */
export async function runHooks<T extends Context>(own: HooksManager | undefined, event: HookEvent, context: T): Promise<T | null> {
  if (!own && sharedHooks.length === 0) return context;
  for (const manager of managersOf(own)) {
    if (!manager.hasHooks(event)) continue;
    const result = await manager.execute(event, context);
    if (result.blocked) return null;
    context = result.modifiedContext ?? context;
  }
  return context;
}

const points = () => import('./hook-points');
const isIdle = (own: HooksManager | undefined) => !own && sharedHooks.length === 0;

/** Run a turn between `run_started` and `run_completed`; `run` gets the prompt as `pre_user_prompt` left it. */
export function runWithHooks(
  agent: HookedAgent, prompt: string, signal: AbortSignal | undefined, run: (prompt: string) => Promise<string>,
): Promise<string> {
  if (isIdle(agent.getHooks())) return run(prompt);
  return points().then((loaded) => loaded.hookRun(agent, prompt, signal, run));
}

/** `agent_start`: the prompt to go on with. Throws when a hook blocks the run. */
export async function startHooks(agent: HookedAgent, prompt: string, extra?: Context): Promise<string> {
  if (!hasAnyHook(agent.getHooks(), 'agent_start')) return prompt;
  return (await points()).hookStart(agent, prompt, extra);
}

/** `agent_complete`: the answer to go on with. */
export async function completeHooks(agent: HookedAgent, prompt: string, response: string, extra?: Context): Promise<string> {
  if (!hasAnyHook(agent.getHooks(), 'agent_complete')) return response;
  return (await points()).hookComplete(agent, prompt, response, extra);
}

export interface HookedCall {
  name: string;
  args: Record<string, unknown>;
  callId?: string;
  /** The tool object behind the call, when it is not a plain function. */
  tool?: unknown;
}

/** The `pre_` hooks of a tool call: the arguments to go on with, or the event whose hook blocked it. */
export async function beforeTool(agent: HookedAgent, call: HookedCall): Promise<{ args: Record<string, unknown>; blockedBy?: HookEvent }> {
  if (isIdle(agent.getHooks())) return { args: call.args };
  return (await points()).hookBeforeTool(agent, call);
}

/** Run a tool and then its `post_` hooks. */
export async function runToolWithHooks(agent: HookedAgent, call: HookedCall, signal: AbortSignal | undefined, run: () => Promise<unknown>): Promise<unknown> {
  const work = async () => {
    const result = await run();
    // The run is over: nobody is waiting for this result any more.
    if (signal?.aborted) throw signal.reason;
    return result;
  };
  return isIdle(agent.getHooks()) ? work() : (await points()).hookTool(agent, call, signal, work);
}

/** The last chunk of a stream whose answer a `post_llm_call` hook changed. */
export interface HookedChunk {
  replacesText?: string;
}

const MODEL_CALLS = new Set(['generateText', 'generateObject', 'streamText', 'generateChat', 'streamChat', 'streamChatWithTools']);

/** `target` itself while no hook waits for model calls, else one that runs them around each request. */
export function hookedModel<T extends object>(agent: HookedAgent, model: string, target: T): T {
  if (!hasAnyHook(agent.getHooks(), 'pre_llm_call', 'post_llm_call')) return target;
  return new Proxy(target, {
    get: (obj, prop) => {
      // Read on the object itself, so a client with private fields works.
      const value = Reflect.get(obj, prop);
      if (typeof value !== 'function' || prop === 'constructor') return value;
      if (typeof prop !== 'string' || !MODEL_CALLS.has(prop)) return value.bind(obj);
      return async (...args: any[]) => (await points()).hookModelCall(agent, model, obj, prop, args);
    },
  });
}
