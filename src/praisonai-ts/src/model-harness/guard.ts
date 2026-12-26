/**
 * A global switch that blocks real provider calls, for test suites.
 *
 * Python parity: `praisonaiagents.model_harness.guard`
 * (`allow_model_requests`, `no_model_requests`, `ModelRequestBlocked`).
 *
 * ```ts
 * // test setup
 * allowModelRequests(false);   // nothing in this suite may reach a provider
 * ```
 *
 * A blocked call throws {@link ModelRequestBlocked} naming the offending call
 * site, so an accidental live call in a test is loud rather than slow and
 * billed.
 */

/** Thrown when a real provider call is attempted while requests are blocked. */
export class ModelRequestBlocked extends Error {
  readonly model?: string;
  readonly callSite?: string;

  constructor(model?: string, callSite?: string) {
    const where = callSite ? ` Called from ${callSite}.` : '';
    super(
      `Blocked a real request to model '${model ?? 'unknown'}': model requests are ` +
        `turned off (allowModelRequests(false)).${where} ` +
        `Script the reply instead -- new Agent({ llm: new ScriptedModel([...]) }) -- ` +
        `or call allowModelRequests(true) if this call really should reach the network.`
    );
    this.name = 'ModelRequestBlocked';
    this.model = model;
    this.callSite = callSite;
  }
}

interface Guard {
  allowed: boolean;
  /**
   * Count of open `noModelRequests()` scopes. Deliberately a counter rather than
   * a saved-and-restored boolean: with a shared snapshot, an inner scope exiting
   * first restores `true` while an outer scope is still open, letting a real call
   * through -- exactly the leak the guard exists to prevent. Requests stay
   * blocked until every scope has closed.
   */
  blockDepth: number;
}

/** One for the process: `require('praisonai')` and `import 'praisonai'` each have their own copy of this module. */
const guard = (): Guard =>
  ((globalThis as Record<symbol, unknown>)[Symbol.for('praisonai.modelRequests')] ??= { allowed: true, blockDepth: 0 } satisfies Guard) as Guard;

/** Turn real provider calls on or off for the whole process. */
export function allowModelRequests(value: boolean = true): void {
  guard().allowed = value;
}

/** Whether a real provider call is currently permitted. */
export function modelRequestsAllowed(): boolean {
  const { allowed, blockDepth } = guard();
  return allowed && blockDepth === 0;
}

/**
 * Block real provider calls for the duration of `fn`. Nests and composes with
 * {@link allowModelRequests}; requests stay blocked until every open scope has
 * exited, including across interleaved async scopes.
 */
export async function noModelRequests<T>(fn: () => T | Promise<T>): Promise<T> {
  guard().blockDepth += 1;
  try {
    return await fn();
  } finally {
    guard().blockDepth -= 1;
  }
}

/** A stack frame with its path in one form: `D:/app/x.js`, from `D:\app\x.js` and from `file:///D:/app/x.js`. */
const plain = (frame: string): string => frame
  .replace(/file:\/\/(\S+)/, (url, path: string) => { try { return decodeURIComponent(path); } catch { return url; } })
  .replace(/\\/g, '/').replace(/\/(?=[A-Za-z]:\/)/, '');

/** Best-effort caller location, skipping this package's own frames. */
function describeCallSite(): string | undefined {
  // The caller sits below several of this package's frames, past V8's default of 10.
  const limit = Error.stackTraceLimit;
  Error.stackTraceLimit = 50;
  const stack = new Error().stack;
  Error.stackTraceLimit = limit;
  if (!stack) return undefined;
  const frames = stack.split('\n').map((line) => line.trim()).filter((line) => line.startsWith('at '));
  // This file's own frame gives the folder this package is loaded from. The ESM build,
  // in `esm` inside that folder, joins this file with others. Both can be in one stack: an address and a path.
  const root = /^at (?:.*\()?(.*?\/)(?:esm\/)?(?:model-harness\/guard|joined\/\w+)\.[cm]?[jt]s/.exec(plain(frames[0] ?? ''))?.[1];
  const caller = frames.find(
    (line) => !/\bnode:/.test(line) && !line.endsWith('(<anonymous>)') &&
      !(root ? plain(line).includes(root) : /[\\/]model-harness[\\/]/.test(line))
  );
  return caller?.slice(3);
}

/** Throw if requests are blocked. Called at the provider boundary. */
export function checkModelRequest(model?: string): void {
  if (modelRequestsAllowed()) return;
  throw new ModelRequestBlocked(model, describeCallSite());
}

/**
 * The same check for an AI SDK model object. A mock passes: the ones from
 * `ai/test` report the provider `mock-provider`, and a hand-written one may
 * leave `provider` out or start it with mock, fake, test or scripted.
 */
export function checkModelObject(model: { provider?: string; modelId?: string }): void {
  if (!model?.provider || /^(mock|fake|test|scripted)/i.test(model.provider)) return;
  checkModelRequest(`${model.provider}/${model.modelId ?? 'unknown'}`);
}
