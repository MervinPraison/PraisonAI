/** What is known about a tool besides its function. A module of its own, so that a bot reads it without loading the agent. */
import type { Handoff } from '../handoff';
import type { DurableCall } from './durable';

/** One for the process: `require('praisonai')` and `import 'praisonai'` each have their own copy of this module. */
const shared = <K extends object, V>(name: string): WeakMap<K, V> =>
  ((globalThis as Record<symbol, unknown>)[Symbol.for(`praisonai.${name}`)] ??= new WeakMap()) as WeakMap<K, V>;

/** The tool object behind each registered `execute`, which also takes a call context. */
export const toolObjects = shared<Function, { parallel?: boolean; needsApproval?: unknown }>('toolObjects');
/** The Handoff behind each transfer tool, so the call can be given its run. The function belongs to one agent. */
export const handoffTools = shared<Function, Handoff>('handoffTools');
/** The agent behind each tool that `asTool()` made. It runs tools of its own. */
export const agentsAsTools = shared<object, object>('agentsAsTools');

/**
 * Set by the first `durable` run (loop/durable.ts), for the tools of an agent that works inside a tool call of a
 * `durable` run. Here, so that an agent without `durable` does not load that file.
 */
export const durableCalls: {
  /** The key of a call of such an agent, or nothing when it is not inside one. */
  inside?(agent: object, prompt: string | undefined, turn: { run?: object } | undefined, name: string, args: unknown): DurableCall | undefined;
  /** Do the work of `call`. */
  during?<T>(call: DurableCall, work: () => Promise<T>): Promise<T>;
} = {};
/** The agent that the function of a tool hands its work to: one made with `asTool()`, or the target of a handoff. */
export function agentBehind(run: Function | undefined): { durable?: boolean } | undefined {
  return run && (handoffTools.get(run)?.targetAgent ?? agentsAsTools.get(toolObjects.get(run) ?? run));
}

/** Notes that `tool` passes its work to the same agent as `from`, if that has one. */
export function sameAgent<T extends object>(from: object, tool: T): T {
  const agent = agentsAsTools.get(from);
  if (agent) agentsAsTools.set(tool, agent);
  return tool;
}
