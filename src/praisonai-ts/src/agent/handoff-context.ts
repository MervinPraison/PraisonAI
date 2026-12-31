/**
 * The parts of a handoff that decide *what the target sees* and *whether the
 * handoff is allowed to happen at all*: the context-policy filter, the
 * invocation-scoped history seeding, and the per-chain state that cycle and
 * depth checks read.
 *
 * This lives beside `handoff.ts` rather than inside it so the handoff class
 * gains calls instead of blocks. Nothing here imports `handoff.ts`: the policy
 * is taken as a plain string and the errors are raised by the caller, which
 * keeps the two modules acyclic under CommonJS.
 *
 * Python parity with praisonaiagents/agent/handoff.py:
 * - `Handoff._prepare_context`   -> `selectHandoffMessages`
 * - `Handoff._seed_target_history` -> `withSeededHistory`
 * - `_handoff_chain_var` / `_get_handoff_chain` / `_push_handoff`
 *                                 -> `currentHandoffChain` / `runWithHandoffChain`
 */

import { estimateMessageTokens } from '../context/token-estimate';
import { createAsyncStore, type AsyncStore } from './run-scope';

// ============================================================================
// Context policy
// ============================================================================

/**
 * How many non-system messages the `summary` policy keeps, as in Python;
 * `maxContextMessages` applies to `last_n` only. Tool calls and results do not
 * count, they come along: one turn with a tool would otherwise fill the three
 * places, and the target would not see what the user said.
 */
export const SUMMARY_MESSAGE_COUNT = 3;

/** The settings `selectHandoffMessages` reads off a resolved handoff config. */
export interface HandoffContextSelection {
  /** One of `full` | `summary` | `none` | `last_n` (Python: `ContextPolicy`). */
  contextPolicy: string;
  /** Messages kept by the `last_n` policy. */
  maxContextMessages: number;
  /** Token ceiling for the selected context; `<= 0` disables the ceiling. */
  maxContextTokens: number;
  /** Keep `system` messages regardless of the slice. */
  preserveSystem: boolean;
}

/** Python: `isinstance(m, dict) and m.get('role') == 'system'`. */
function isSystemMessage(message: unknown): boolean {
  return (
    !!message &&
    typeof message === 'object' &&
    !Array.isArray(message) &&
    (message as Record<string, unknown>).role === 'system'
  );
}

/**
 * `arr[-n:]` as Python evaluates it for the counts `_prepare_context` uses.
 * `n <= 0` keeps everything: Python's `arr[-0:]` is `arr[0:]`, the whole list,
 * and a handoff configured with `maxContextMessages: 0` therefore does *not*
 * mean "no messages" — that is what `contextPolicy: 'none'` is for.
 */
function lastN<T>(items: readonly T[], n: number): T[] {
  if (!(n > 0)) return [...items];
  return items.slice(Math.max(0, items.length - n));
}

/** How many messages from the end hold the last `n` that are not a tool call or a tool result. */
function rowsOfLastSpoken(messages: readonly any[], n: number): number {
  let from = messages.length;
  for (let left = n; left > 0 && from > 0; ) {
    const message = messages[--from];
    if (message?.role !== 'tool' && !message?.tool_calls?.length) left--;
  }
  return messages.length - from;
}

/** What `estimateMessagesTokens` adds for the list itself. */
const LIST_TOKENS = 3;

/**
 * Trim a message list to `maxTokens` estimated tokens by dropping the oldest
 * messages first. With `preserveSystem` the `system` messages are never
 * dropped, so a system prompt larger than the budget is kept in full rather
 * than leaving the target with no instructions at all.
 *
 * The estimate is the SDK's own heuristic (`estimateMessagesTokens`), the same
 * one the context-compaction policy uses, so a handoff and a compaction agree
 * about how big a conversation is.
 *
 * Note on parity: Python declares `HandoffConfig.max_context_tokens`,
 * serialises it in `to_dict()` and never reads it — no code path in
 * praisonaiagents consults the field. TypeScript honours the documented
 * meaning ("Maximum tokens to include in context") instead of copying the
 * omission, so this is the one handoff setting where TypeScript does more
 * than Python rather than the same.
 */
export function fitToTokenBudget<T>(messages: readonly T[], maxTokens: number, preserveSystem: boolean): T[] {
  if (!(maxTokens > 0)) return [...messages];
  const tokensOf = (message: T) => estimateMessageTokens(message as Record<string, any>);
  const isProtected = (message: T) => preserveSystem && isSystemMessage(message);

  // Counted from the newest back, so a long conversation is not read in full.
  let left = maxTokens - LIST_TOKENS;
  for (const message of messages) if (isProtected(message)) left -= tokensOf(message);
  let first = messages.length;
  for (let i = messages.length - 1; i >= 0; i--) {
    if (isProtected(messages[i])) continue;
    left -= tokensOf(messages[i]);
    if (left < 0) break;
    first = i;
  }
  return messages.filter((message, i) => i >= first || isProtected(message));
}

/**
 * The messages a handoff target should see, from the source conversation and
 * the configured context policy. Python parity with the policy block of
 * `Handoff._prepare_context`:
 *
 * - `none`    -> nothing
 * - `last_n`  -> the last `maxContextMessages`
 * - `summary` -> the last {@link SUMMARY_MESSAGE_COUNT}, with the tool rounds between them
 * - `full`    -> everything
 *
 * With `preserveSystem` (the default) the slice is taken over the non-system
 * messages and every `system` message is prepended, so trimming a long
 * conversation never silently drops the target's instructions. Without it the
 * slice is taken over the raw list, exactly as Python does.
 *
 * `maxContextTokens` is applied last, to whatever the policy selected.
 */
export function selectHandoffMessages(
  messages: readonly any[] | null | undefined,
  selection: HandoffContextSelection
): any[] {
  if (!Array.isArray(messages) || messages.length === 0) return [];

  const { contextPolicy, preserveSystem } = selection;
  let selected: any[];

  if (contextPolicy === 'none') {
    return [];
  } else if (contextPolicy === 'last_n' || contextPolicy === 'summary') {
    const system = preserveSystem ? messages.filter(isSystemMessage) : [];
    const other = preserveSystem ? messages.filter(message => !isSystemMessage(message)) : messages;
    const n = contextPolicy === 'last_n'
      ? selection.maxContextMessages
      : rowsOfLastSpoken(other, SUMMARY_MESSAGE_COUNT);
    selected = [...system, ...lastN(other, n)];
  } else {
    // ContextPolicy.FULL (and any unknown value, as in Python's else branch).
    selected = [...messages];
  }

  return fitToTokenBudget(selected, selection.maxContextTokens, preserveSystem);
}

// ============================================================================
// Invocation-scoped history seeding
// ============================================================================

/** Structural view of the history APIs a handoff target may expose. */
type SeedableAgent = {
  chatHistory?: unknown;
  chat_history?: unknown;
  getHistory?: () => unknown;
  setHistory?: (messages: readonly any[]) => void;
};

function sameHead(existing: readonly any[], prior: readonly any[]): boolean {
  if (existing.length < prior.length) return false;
  try {
    return JSON.stringify(existing.slice(0, prior.length)) === JSON.stringify(prior);
  } catch {
    return false; // circular or otherwise unserialisable: seed rather than guess
  }
}

/**
 * Per-target serialisation gate. Seeding mutates the target agent's shared
 * conversation, snapshots it, runs, then restores it. Two handoffs to the same
 * target — even from two different `Handoff` instances, whose per-instance
 * `maxConcurrent` semaphores do not know about each other — must not interleave
 * that sequence: one call could read the other's seeded context, and either
 * restore could put a stale snapshot back over the other's live history. A
 * timed-out handoff whose abandoned call settles late is the same hazard.
 *
 * A `WeakMap` keyed on the target holds a tail promise; each seeding chains onto
 * it so snapshot/seed/run/restore for one target happens strictly one at a
 * time. The map is weak so a target that goes out of scope is not retained.
 * Targets with no restorable history never enter the gate.
 */
const seedTails = new WeakMap<object, Promise<unknown>>();

function serialisePerTarget<T>(target: object, task: () => Promise<T>): Promise<T> {
  const previous = seedTails.get(target) ?? Promise.resolve();
  const run = previous.then(task, task);
  // Keep the chain alive but never let a prior rejection reject the next link.
  seedTails.set(target, run.then(() => undefined, () => undefined));
  return run;
}

/**
 * Run `fn` with `prior` prepended to the target agent's conversation, then put
 * the agent's history back exactly as it was — on failure too. Python parity
 * with the `_seed_target_history` context manager.
 *
 * Without this the target only ever sees the handoff prompt string and the
 * configured context policy has nothing to act on. The seeding is
 * invocation-scoped so handoff context cannot leak into the next handoff or
 * into an ordinary chat that reuses the same agent. Seeding is also serialised
 * per target (see {@link serialisePerTarget}) so concurrent handoffs to one
 * agent cannot read each other's context or restore a stale snapshot.
 *
 * Two history shapes are supported: a plain `chatHistory`/`chat_history` array
 * (Python's shape, and what a stub target uses) and the simple `Agent`'s
 * `getHistory()`/`setHistory()` pair. `setHistory` validates what it is given
 * and throws on a history it cannot represent (a second `system` message, an
 * orphaned tool result); such a seed is skipped rather than failing the
 * handoff. An agent with neither shape — an `EnhancedAgent`, whose messages
 * live in a `Session` with no restore API — runs unseeded.
 */
export async function withSeededHistory<T>(
  agent: unknown,
  prior: readonly any[],
  fn: () => Promise<T>
): Promise<T> {
  if (!agent || typeof agent !== 'object' || prior.length === 0) return fn();
  const target = agent as SeedableAgent & Record<string, any>;

  const arrayKey = Array.isArray(target.chatHistory)
    ? 'chatHistory'
    : Array.isArray(target.chat_history)
      ? 'chat_history'
      : null;

  if (arrayKey) {
    return serialisePerTarget(target, async () => {
      const original = target[arrayKey] as any[];
      if (sameHead(original, prior)) return fn();
      target[arrayKey] = [...prior, ...original];
      try {
        return await fn();
      } finally {
        target[arrayKey] = original;
      }
    });
  }

  if (typeof target.getHistory === 'function' && typeof target.setHistory === 'function') {
    return serialisePerTarget(target, async () => {
      let original: any[];
      try {
        const current = target.getHistory!();
        original = Array.isArray(current) ? current : [];
        if (sameHead(original, prior)) return fn();
        target.setHistory!([...prior, ...original]);
      } catch {
        return fn(); // a history the agent refuses to hold is not worth failing over
      }
      try {
        return await fn();
      } finally {
        try {
          target.setHistory!(original);
        } catch {
          /* restoring a history the agent just held should not mask the result */
        }
      }
    });
  }

  return fn();
}

// ============================================================================
// Handoff chain (cycle detection and depth limiting)
// ============================================================================

/**
 * The chain of agents that have handed off to reach the current point, as
 * Python keeps it in a `contextvars.ContextVar`.
 *
 * `AsyncLocalStorage` is the equivalent isolation in JavaScript: without it
 * one module-level array is shared by every concurrent handoff, so sibling
 * fan-outs would see each other's pushes and invent cycles that do not exist.
 *
 * `createAsyncStore` reaches it through `process.getBuiltinModule` (Node
 * 20.16+/22.3+) rather than `require('async_hooks')` or a static import, and
 * that is deliberate: this module is on the mobile graph, where a bare `require(...)`
 * earns the ESM shim's `createRequire` banner — a top-level await esbuild
 * refuses to lower for the WebView floor — and a static import of a Node
 * builtin would be left unresolved in a React Native bundle.
 *
 * A runtime without it (Node 18, a browser bundle) falls back to one
 * module-level chain: nesting is still tracked correctly, only isolation
 * between *concurrently running* handoffs is lost. The scope counter below
 * bounds the damage — a chain a sibling restored over cannot outlive the last
 * handoff — and `parallelHandoffs` passes each sibling an explicit
 * `handoffChain` so the fan-out case does not depend on the ambient value.
 */
let asyncStore: AsyncStore<readonly string[]> | null | undefined;
let fallbackChain: readonly string[] = [];
let activeScopes = 0;

function store(): AsyncStore<readonly string[]> | null {
  if (asyncStore === undefined) asyncStore = createAsyncStore();
  return asyncStore;
}

/** The chain in force for the current execution. Python: `_get_handoff_chain()`. */
export function currentHandoffChain(): readonly string[] {
  const als = store();
  if (als) return als.getStore() ?? [];
  return fallbackChain;
}

/**
 * The chain for a run that was not told its own. Unlike
 * {@link currentHandoffChain} it never reads the shared fallback, which on a
 * runtime without `AsyncLocalStorage` may belong to an unrelated request.
 */
export function ambientHandoffChain(): readonly string[] {
  return store()?.getStore() ?? [];
}

/** How deep the current execution already is. Python: `_get_handoff_depth()`. */
export function currentHandoffDepth(): number {
  return currentHandoffChain().length;
}

/**
 * Run `fn` with `chain` as the current handoff chain, restoring the previous
 * one afterwards. Python's `_push_handoff`/`_pop_handoff` pair, expressed as a
 * scope so no `finally` can be forgotten, and copy-on-write for the same
 * reason Python is: a push inside a nested handoff must not leak back out.
 */
export function runWithHandoffChain<T>(chain: readonly string[], fn: () => Promise<T>): Promise<T> {
  const als = store();
  if (als) return als.run(chain, fn);

  const previous = fallbackChain;
  fallbackChain = chain;
  activeScopes++;
  const close = () => {
    activeScopes--;
    // One shared chain cannot survive interleaving intact: a sibling may have
    // restored over this scope's value already. Emptying it once the last
    // scope closes at least stops a stale chain from being read as real depth
    // by the next, unrelated handoff.
    fallbackChain = activeScopes === 0 ? [] : previous;
  };

  try {
    return fn().finally(close);
  } catch (error) {
    close();
    throw error;
  }
}

/** Test helper: forget any chain left behind by the fallback path. */
export function resetHandoffChain(): void {
  fallbackChain = [];
  activeScopes = 0;
}
