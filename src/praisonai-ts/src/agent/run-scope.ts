/**
 * State that belongs to one run of an agent rather than to the agent.
 *
 * An `Agent` keeps one conversation: every ordinary turn reads it and adds to
 * it. Some callers need a turn that does not: a team task, a scheduled check,
 * a handoff. They mark the per-call options with a `RunScope`, and
 * the agent runs that turn without touching its own conversation, its saved
 * session or its response cache.
 *
 * The mark lives beside the options object (a WeakMap), not in it, so nothing
 * is added to the public option types and nothing can be sent to a backend.
 */
import { nodeBuiltin } from '../utils/node-builtin';
import { completeToolRounds } from './features/conversation-window';
import type { DurableRun } from './loop/durable';
import type { RunLog, TurnNotes } from './loop/record';
import type { SavedTurn } from './loop/saved-turn';

/** How one run differs from an ordinary turn. An empty scope means "do not keep this turn". */
export interface RunScope {
  /** The conversation this run starts from. Default: the agent's own, read only. */
  history?: readonly any[];
  /** The agents already traversed to reach this run, oldest first. */
  handoffChain?: readonly string[];
  /** The only tools this run may execute. Default: no limit. */
  allowedTools?: ReadonlySet<string>;
  /**
   * This run is one branch of the agent's conversation, not a separate one: it
   * may use the response cache, and its messages are saved with the session as a
   * record, marked so that they are not loaded as the agent's own chat. The
   * agent's own history stays as it was.
   */
  branch?: boolean;
  /** Receives the tool calls and results of the turn once it is kept, for the caller that keeps `history`. */
  toolRounds?: any[];
}

const scopes = new WeakMap<object, RunScope>();
const scopedAgents = new WeakSet<object>();

/** Called by agents whose `chat`/`start` honour a {@link RunScope}. */
export function registerScopedAgent(agent: object): void {
  scopedAgents.add(agent);
}

export function supportsRunScope(agent: unknown): boolean {
  return typeof agent === 'object' && agent !== null && scopedAgents.has(agent);
}

/** A copy of `options` that carries `scope`. */
export function withRunScope<T extends object>(options: T | undefined, scope: RunScope): T {
  const scoped = { ...options } as T;
  scopes.set(scoped, scope);
  return scoped;
}

export function runScopeOf(options: object | undefined): RunScope | undefined {
  return options && scopes.get(options);
}

/** One turn of a run that takes several (`autonomous-run.ts`, `planned-run.ts`). It is kept in the conversation. */
export interface RunStep {
  /** The run has its plan already: `planning` does not make another. */
  planned?: boolean;
  /** Not the final answer: an output schema does not apply to it. */
  draft?: boolean;
  /** The run waits for words that have no place in an answer to a schema. */
  ownWords?: boolean;
  /** The same object in every turn of the run. */
  run?: object;
  /** Receives the tool calls and results of the turn. */
  toolRounds: any[];
  /** Receives what the model wrote, of which an output schema keeps only the JSON. */
  said?: string;
  /** Gives, once, the saved run that this turn goes on with. */
  saved?(): SavedTurn | undefined;
}

const steps = new WeakMap<object, RunStep>();

/** A copy of `options` that marks a turn as `step`. */
export function withRunStep<T extends object>(options: T | undefined, step: RunStep): T {
  const marked = { ...options } as T;
  steps.set(marked, step);
  return marked;
}

export function runStepOf(options: object | undefined): RunStep | undefined {
  return options && steps.get(options);
}

/** What `agent.run()` and `returnOutcome` ask of a run. */
export interface RunMark {
  /** Prints nothing, whatever the agent's `output` is. */
  silent?: boolean;
  /** Nobody looks at the answer before it is whole. */
  whole?: boolean;
  /** Receives what the run does. */
  log?: RunLog;
  /** Receives what is noted about each turn, also without a `log`. */
  turns?: TurnNotes[];
  /** Writes down what the run does, with `durable`. */
  durable?: DurableRun;
}

// Under a symbol, so that it stays on the copies that a run makes of its options. JSON leaves it out.
const MARK = Symbol('praisonai.run');

/** A copy of `options` with `mark` added. */
export function withRunMark<T extends object>(options: T | undefined, mark: RunMark): T {
  const marked = { ...options, [MARK]: { ...runMarkOf(options), ...mark } } as unknown as T;
  const scope = runScopeOf(options);
  const step = runStepOf(options);
  if (scope) scopes.set(marked, scope);
  if (step) steps.set(marked, step);
  return marked;
}

export function runMarkOf(options: object | undefined): RunMark | undefined {
  return (options as { [MARK]?: RunMark } | undefined)?.[MARK];
}

/**
 * Run one piece of work on an agent without adding it to the agent's
 * conversation. Anything that is not an `Agent` gets a plain `start()`.
 */
export async function startWithoutHistory(agent: { start(...args: any[]): unknown }, prompt: string): Promise<any> {
  return supportsRunScope(agent)
    ? agent.start(prompt, undefined, undefined, undefined, undefined, withRunScope(undefined, {}))
    : agent.start(prompt);
}

/**
 * The part of a conversation a model accepts as history: no `system` messages
 * (the agent sends its own), and no tool call or tool result whose other half
 * was cut off by a context policy.
 */
export function replayableHistory(messages: readonly any[]): any[] {
  return completeToolRounds(messages.filter((m) => m && typeof m === 'object' && m.role && m.role !== 'system'));
}

// ---------------------------------------------------------------------------
// Values that follow the async call chain
// ---------------------------------------------------------------------------

/** The part of `AsyncLocalStorage` the agent uses. */
export interface AsyncStore<T> {
  getStore(): T | undefined;
  run<R>(value: T, fn: () => Promise<R>): Promise<R>;
}

/**
 * An `AsyncLocalStorage`, or `null` where the runtime has none. Reached through
 * `process.getBuiltinModule` (Node 20.16+/22.3+) because this file is on the
 * mobile graph, where a static import or `require` of a Node builtin fails.
 *
 * It is switched off again when the last `run` settles: before Node 24 one
 * store in use makes every `await` in the process about four times slower.
 *
 * @param storage The class itself, from code that runs on Node only and can import it (Node 18).
 */
export function createAsyncStore<T>(storage: new () => AsyncStore<T>): AsyncStore<T>;
export function createAsyncStore<T>(): AsyncStore<T> | null;
export function createAsyncStore<T>(storage?: new () => any): AsyncStore<T> | null {
  try {
    const proc = (globalThis as { process?: { getBuiltinModule?: (name: string) => any } }).process;
    const AsyncLocalStorage = storage ?? proc?.getBuiltinModule?.('async_hooks')?.AsyncLocalStorage;
    return typeof AsyncLocalStorage === 'function' ? releasedWhenIdle<T>(new AsyncLocalStorage()) : null;
  } catch {
    return null;
  }
}

/** The same for code that can wait: Node 18, and Node 20 before 20.16, give the class only to an import. */
export async function openAsyncStore<T>(): Promise<AsyncStore<T> | null> {
  return createAsyncStore<T>()
    ?? nodeBuiltin('async_hooks').then((hooks) => createAsyncStore<T>(hooks.AsyncLocalStorage as never), () => null);
}

function releasedWhenIdle<T>(store: AsyncStore<T> & { disable?(): void }): AsyncStore<T> {
  let running = 0;
  const release = () => {
    if (--running > 0) return;
    try {
      store.disable?.();
    } catch {
      // Not every runtime can switch a store off; it then simply stays on.
    }
  };
  return {
    getStore: () => store.getStore(),
    run: (value, fn) => {
      running++;
      try {
        const result = store.run(value, fn);
        Promise.resolve(result).then(release, release);
        return result;
      } catch (error) {
        release();
        throw error;
      }
    },
  };
}

/**
 * The per-call `seed` of the run in flight on `agent`. It is read where the
 * request body is written, far below the turn, and one agent may have several
 * runs in flight. Runs without a seed pay nothing.
 */
let seeds: AsyncStore<{ agent: object; seed?: number }> | null | undefined;
const fallbackSeeds = new WeakMap<object, number>();
/** Copies of an agent, and the original whose model client writes their requests. */
const seedOwners = new WeakMap<object, object>();

/** `copy` sends its requests through the model client of `original`. */
export function shareTurnSeed(copy: object, original: object): void {
  seedOwners.set(copy, seedOwners.get(original) ?? original);
}

export function withTurnSeed<R>(agent: object, seed: number | undefined, fn: () => Promise<R>): Promise<R> {
  if (seed === undefined && !seeds?.getStore()) return fn();
  agent = seedOwners.get(agent) ?? agent;
  if (seeds === undefined) seeds = createAsyncStore();
  if (seeds) return seeds.run({ agent, seed }, fn);
  if (seed === undefined) return fn();
  fallbackSeeds.set(agent, seed);
  return fn().finally(() => fallbackSeeds.delete(agent));
}

export function currentTurnSeed(agent: object): number | undefined {
  agent = seedOwners.get(agent) ?? agent;
  const current = seeds?.getStore();
  if (seeds) return current?.agent === agent ? current.seed : undefined;
  return fallbackSeeds.get(agent);
}
