/**
 * The `cache` of an `AgentFlow`: a later run takes the steps that are done from it
 * (Python: `workflows/step_cache.py`). Loaded by the first run of a flow that has one.
 */

import { checkedTaskOutput } from '../agent/engine/task-output';
import { throwIfCancelled } from '../agent/cancelled';
import { supportsRunScope } from '../agent/run-scope';
import type { Agent } from '../agent/simple';
import type { Task as TeamTask } from '../agent/types';
import { isSchema, isSchemaObject, jsonSchemaOf } from '../schema/to-json-schema';
import { Logger } from '../utils/logger';
import { nodeBuiltin } from '../utils/node-builtin';
import type { StepResult, Task, WorkflowContext } from './index';
import { agentOfStep, childSteps, contentsOf, conversationOf, isTeamTask, reporterOf, savedConversation, sharedVariable, writtenIn } from './loop-scope';
import { Pause, type FlowStep } from './patterns';
import type { Pauses } from './pause';
import { roundsOf, routedBy, textOf } from './step-prompt';

/** What a cache keeps of a step that completed: plain data, as JSON holds it. */
export interface StepCacheEntry {
  /** What the step returned. Missing when that was nothing. */
  output?: unknown;
  /** The variable that is the very object the step returned, in place of `output`. */
  outputIn?: string;
  /** The variables it wrote. */
  variables: Record<string, unknown>;
  /** The names of the variables it deleted. */
  deleted?: string[];
  /** Of an agent: the conversation it had, as a hash, and the messages that the step added to it. */
  conversation?: { before: string; turns: number; said: Array<Record<string, unknown>> };
}
type Conversation = NonNullable<StepCacheEntry['conversation']>;

/** A cache for the steps of an {@link AgentFlow}. Any object with these two will do; they may be async. */
export interface StepCacheProtocol {
  get(key: string): StepCacheEntry | undefined | null | Promise<StepCacheEntry | undefined | null>;
  set(key: string, value: StepCacheEntry): unknown;
  /**
   * Store `value` unless there is an entry under `key`, in one step, and say whether it was stored.
   * Without it, two answers to a `pause()` that arrive at the same moment may both count.
   */
  add?(key: string, value: StepCacheEntry): boolean | Promise<boolean>;
}

/**
 * Keeps the steps of a flow in memory. When it is full, the entry that was not used for
 * the longest time goes first.
 *
 * ```ts
 * const cache = new InMemoryStepCache(1000);
 * const flow = new AgentFlow({ name: 'report', steps, cache });
 * ```
 */
export class InMemoryStepCache implements StepCacheProtocol {
  private readonly entries = new Map<string, StepCacheEntry>();

  constructor(private readonly maxEntries: number = 128) {
    if (!Number.isInteger(maxEntries) || maxEntries < 1) throw new RangeError('maxEntries must be a whole number above 0.');
  }

  get(key: string): StepCacheEntry | undefined {
    const entry = this.entries.get(key);
    if (entry) this.set(key, entry);
    return entry;
  }

  set(key: string, value: StepCacheEntry): void {
    this.entries.delete(key);
    this.entries.set(key, value);
    if (this.entries.size > this.maxEntries) this.entries.delete(this.entries.keys().next().value!);
  }

  add(key: string, value: StepCacheEntry): boolean {
    if (this.entries.has(key)) return false;
    this.set(key, value);
    return true;
  }

  clear(): void {
    this.entries.clear();
  }

  /** How many entries it holds. */
  get size(): number {
    return this.entries.size;
  }
}

/** What a run shares with the flows it includes. */
export interface CacheScope {
  store: StepCacheProtocol;
  /** Where the flow stands in those around it. */
  path?: readonly string[];
  /** Names that agents got because they have none, which differ in every process. */
  generated?: readonly string[];
  /** How often this run came to a step with the same key. */
  seen?: Map<number, number>;
  /** The pauses of the outermost flow. */
  pauses?: Pauses;
}

/** One run of a flow that has a cache. */
export class CachedRun {
  readonly pauses?: Pauses;
  private readonly store: StepCacheProtocol;
  private readonly path: readonly string[];
  private readonly generated: string[];
  private readonly seen: Map<number, number>;
  private readonly places = new Map<unknown, string>();
  private readonly agents = new Set<unknown>();
  private readonly sessions = new Map<unknown, Promise<any[]>>();

  /** @param warned - what the user was told already, by any run of this flow. */
  constructor(private readonly name: string, steps: readonly FlowStep[], private readonly warned: Set<string>, scope: CacheScope) {
    this.store = scope.store;
    this.pauses = scope.pauses;
    this.path = [...(scope.path ?? []), name];
    this.generated = [...(scope.generated ?? [])];
    this.seen = scope.seen ?? new Map();
    steps.forEach((step, i) => this.place(step, `${i}`));
  }

  /** For the flow that `include` runs in `context`. */
  inside(include: unknown, context: WorkflowContext): CacheScope {
    const { store, generated, seen, pauses } = this;
    return { store, generated, seen, pauses, path: [...this.path, this.places.get(include) ?? '', ...roundsOf(context).map(String)] };
  }

  /** Note where a step stands, with those inside it. One that stands in several places has the first. */
  private place(step: any, at: string): void {
    if (!step || (typeof step !== 'object' && typeof step !== 'function') || this.places.has(step)) return;
    this.places.set(step, at);
    const agent = agentIn(step);
    if (agent) this.noteGenerated(agent);
    else if (typeof step === 'object' && typeof step.execute !== 'function' && !isTeamTask(step)) {
      childSteps(step).forEach((child, i) => this.place(child, `${at}.${i}`));
    }
  }

  /** Note the names of `agent` and of those it can hand off to. */
  private noteGenerated(agent: any): void {
    if (!agent || this.agents.has(agent)) return;
    this.agents.add(agent);
    if (agent._generatedName) this.generated.push(agent._generatedName);
    for (const { targetAgent } of agent.handoffs ?? []) this.noteGenerated(targetAgent);
  }

  /**
   * Run `task`, which stands for the leaf `step`, or take what it returned from the cache.
   * Only the work itself is replaced: the condition, the quality check, `output` and so on
   * are applied as always.
   */
  async run(
    step: FlowStep, task: Task, input: unknown, context: WorkflowContext, onValue: (value: unknown) => void,
  ): Promise<StepResult> {
    const agent = agentIn(step);
    let attempts = 0;
    let hit = false;
    let key: string | undefined;
    let made: ReturnType<typeof attemptTo<StepCacheEntry>> | undefined;
    let start: { variables: Map<string, string>; earlier: Map<string, string>; written: Set<string>; talk?: () => any[]; turns: any[]; said: number } | undefined;

    const ended = await task.run(input, context, async (given, scope) => {
      const attempt = ++attempts;
      hit = false;
      if (attempt === 1) {
        try {
          const variables = variablesOf(scope);
          // In the order the steps start, so before anything is waited for.
          const text = this.numbered(this.describe(step, task, given, scope, variables));
          // A task of a team reads the agent's own conversation, also in a branch, and adds nothing to it.
          const talk = await conversationOf(agent, isTeamTask(step) ? undefined : scope);
          start = { variables, earlier: earlierIn(given, scope), written: new Set(writtenIn(scope)), talk, turns: talk ? turnsIn(talk()) : [], said: talk?.().length ?? 0 };
          key = await digest(text);
        } catch (error) {
          await this.warnOnce('key', `the step "${task.name}" cannot be cached: ${messageOf(error)}`);
        }
        const entry = key && await this.read(key);
        throwIfCancelled(scope.signal);
        if (entry && await this.restore(entry, step, scope, start!, onValue)) {
          hit = true;
          return entry.outputIn === undefined ? entry.output : scope.metadata[entry.outputIn];
        }
      }
      const output = await task.execute(given, scope);
      if (key && start && attempt === attempts) {
        const { talk, turns, said, variables, earlier, written } = start;
        // Copied now: a later step may change what this one returned.
        made = attemptTo(() => {
          const now = variablesOf(scope);
          const other = [...now.keys()].filter((name) => now.get(name) !== variables.get(name));
          // What each branch added to one list cannot be told apart, and the last list put back would win.
          const shared = other.find((name) => sharedVariable(scope, name));
          if (shared) throw new Error(`its variable "${shared}" is one object for several branches or items, and one of them changed it. Let each return what it adds`);
          const changed = [...now.keys()].filter((name) => other.includes(name) || (writtenIn(scope)?.has(name) && !written.has(name)));
          const later = earlierIn(given, scope);
          const spoiled = [...earlier].find(([name, text]) => later.get(name) !== text)?.[0];
          if (spoiled !== undefined) throw new Error(`it changed ${spoiled}, which a later run would not see. Let it return what is new`);
          const outputIn = typeof output === 'object' && output !== null ? changed.find((name) => scope.metadata[name] === output) : undefined;
          const parts = outputIn === undefined ? changed.find((name) => shareAnObject(output, scope.metadata[name])) : undefined;
          if (parts !== undefined) throw new Error(`its output and its variable "${parts}" hold the same object, which would be two in a later run`);
          const deleted = [...variables.keys()].filter((name) => !now.has(name));
          const messages = talk?.().slice(said) ?? [];
          messages.forEach((message) => saidInFlows.add(message));
          return {
            ...(outputIn !== undefined ? { outputIn } : output !== undefined && { output: plain(output, '') }),
            variables: Object.fromEntries(changed.map((name) => [name, plain(scope.metadata[name], `its variable "${name}"`)])),
            ...(deleted.length > 0 && { deleted }),
            ...(talk && { conversation: { before: this.nameless(turnsText(turns)), turns: turns.length, said: plain(messages, 'its conversation') as any[] } }),
          };
        });
      }
      return output;
    });

    if (ended.status !== 'completed') return ended;
    if (hit) ended.cached = true;
    // A task that `shouldRun` left out is `completed` too, with an empty answer.
    const leftOut = isTeamTask(step) && step.shouldRun && ended.output === '';
    if (!hit && key && made && !leftOut && !context.signal?.aborted) await this.keep(key, made, task.name);
    return ended;
  }

  private async keep(key: string, made: { value: StepCacheEntry } | { error: unknown }, step: string): Promise<void> {
    if ('error' in made) {
      const why = messageOf(made.error);
      return this.warnOnce(`kept ${step}`, `the result of step "${step}" is not kept, because ${made.error instanceof TypeError ? `it is no plain data (${why})` : why}.`);
    }
    const { conversation } = made.value;
    try {
      if (conversation) conversation.before = await digest(conversation.before);
      await this.store.set(key, made.value);
    } catch (error) {
      await this.warnOnce('set', `the step cache could not be written: ${messageOf(error)}`);
    }
  }

  /** A copy of the entry, so that what a step does to it does not change the cache. */
  private async read(key: string): Promise<StepCacheEntry | undefined> {
    try {
      const entry = await this.store.get(key);
      return entry && isEntry(entry) ? plain(entry, '') as StepCacheEntry : undefined;
    } catch (error) {
      await this.warnOnce('get', `the step cache could not be read: ${messageOf(error)}`);
      return undefined;
    }
  }

  /** Put back what the step did. `false`, with nothing changed, when the entry does not fit after all. */
  private async restore(
    entry: StepCacheEntry, step: FlowStep, context: WorkflowContext, { talk, turns }: { talk?: () => any[]; turns: any[] }, onValue: (value: unknown) => void,
  ): Promise<boolean> {
    const { conversation, outputIn } = entry;
    const output = outputIn === undefined ? entry.output : entry.variables[outputIn];
    let toSay: any[] = [];
    if (talk) {
      if (!conversation) return false;
      const said = turnsIn(conversation.said);
      if (turns.length === conversation.turns && await this.fits(conversation, turns, turns.length)) toSay = conversation.said;
      // The conversation goes on after this turn when the same process, or a saved session, had it already.
      else if (said.length > 0) {
        if (!(await this.holds(turns, conversation, said) || await this.holds(await this.saved(agentIn(step), context), conversation, said))) return false;
      } else if (!(await this.fits(conversation, turns, conversation.turns)) || !turns.slice(conversation.turns).every((message) => saidInFlows.has(message))) return false;
    }
    if (isTeamTask(step) && !(await restoreTask(step, textOf(output), onValue))) return false;

    // An attempt that took too long must not write into the one after it.
    throwIfCancelled(context.signal);
    toSay.forEach((message) => saidInFlows.add(message));
    talk?.().push(...toSay);
    for (const [name, value] of Object.entries(entry.variables)) context.set(name, value);
    for (const name of entry.deleted ?? []) delete context.metadata[name];
    if (agentIn(step) && output) reporterOf(context)?.({ type: 'text', delta: textOf(output) });
    return true;
  }

  /** Whether the agent was told the same before the turn at `end` as before the turn that is kept. */
  private async fits({ turns, before }: Conversation, all: readonly any[], end: number): Promise<boolean> {
    return end >= turns && await digest(this.nameless(turnsText(all.slice(end - turns, end)))) === before;
  }

  /** Whether `all` has what was `said`, after the same turns. A long conversation may have been read from its middle. */
  private async holds(all: readonly any[], conversation: Conversation, said: readonly any[]): Promise<boolean> {
    const text = turnsText(said);
    for (let at = all.length - said.length; at >= conversation.turns; at--) {
      if (all[at].content === said[0].content && turnsText(all.slice(at, at + said.length)) === text && await this.fits(conversation, all, at)) return true;
    }
    return false;
  }

  /** What was asked and answered in the saved session of `agent`, read once in a run. */
  private saved(agent: object | undefined, context: WorkflowContext): Promise<any[]> {
    let reading = this.sessions.get(agent);
    if (!reading) this.sessions.set(agent, reading = savedConversation(agent, context).then(turnsIn).catch(() => []));
    return reading;
  }

  /** The key of a pause at which this run arrives. The same question after the same steps has the same one in every process. */
  pauseKey(step: Pause, given: unknown, context: WorkflowContext): Promise<string> {
    return digest(this.numbered(this.describe(step, step, given, context, variablesOf(context))));
  }

  /** All that the answer of a step may depend on, as far as it can be seen. */
  private describe(step: FlowStep, task: Pick<Task, 'name'>, given: unknown, context: WorkflowContext, variables: Map<string, string>): string {
    return this.nameless(stable([
      'praisonai step 1', this.path, this.places.get(step), task.name, definitionOf(step), given, context.input, [...variables],
      [...context.stepResults].map(([name, { status, output }]) => [name, status, output]), routedBy(context),
    ]));
  }

  /** `text` with the names that agents got because they have none replaced by their number. */
  private nameless(text: string): string {
    // The tool that hands off to an agent has its name in lower case.
    return this.generated.reduce((all, name, i) => all.replace(new RegExp(name, 'gi'), `agent ${i + 1}`), text);
  }

  /**
   * A step that a run comes to again with the same key, such as one that waits for
   * something, is another step: else the run would answer it from itself.
   */
  private numbered(text: string): string {
    let hash = 0x811c9dc5;
    for (let i = 0; i < text.length; i++) hash = Math.imul(hash ^ text.charCodeAt(i), 0x01000193);
    const turn = this.seen.get(hash) ?? 0;
    this.seen.set(hash, turn + 1);
    return turn ? `${turn} ${text}` : text;
  }

  private async warnOnce(about: string, message: string): Promise<void> {
    if (this.warned.has(about)) return;
    this.warned.add(about);
    await Logger.warnAlways(`Flow ${this.name}: ${message}`);
  }
}

const messageOf = (error: unknown): string => (error as Error | undefined)?.message ?? String(error);

function attemptTo<T>(make: () => T): { value: T } | { error: unknown } {
  try {
    return { value: make() };
  } catch (error) {
    return { error };
  }
}

/** A file may hold something else, for example after somebody has edited it. */
const isEntry = ({ variables, deleted = [], conversation }: Partial<StepCacheEntry>): boolean =>
  typeof variables === 'object' && variables !== null && Array.isArray(deleted) && (!conversation || Array.isArray(conversation.said));

/** The first half of a SHA-256. Where a page has no crypto, the text itself, which does as well in memory. */
export async function digest(text: string): Promise<string> {
  // Node 18 has no `crypto` without an import.
  const subtle = (globalThis.crypto ?? (await nodeBuiltin('crypto').catch(() => undefined))?.webcrypto)?.subtle;
  if (!subtle) return text;
  const bytes = new Uint8Array(await subtle.digest('SHA-256', new TextEncoder().encode(text)));
  return Array.from(bytes.subarray(0, 16), (byte) => byte.toString(16).padStart(2, '0')).join('');
}

// ------------------------------------------------------------ conversations

/** Messages that a step of a flow with a cache added to a conversation. */
const saidInFlows = new WeakSet<object>();

/** What was asked and answered. A saved session may have lost the tool calls between. */
const turnsIn = (messages: readonly any[]): any[] => messages.filter(({ role, content }) => content && (role === 'user' || role === 'assistant'));
const turnsText = (turns: readonly any[]): string => stable(turns.map(({ role, content }) => [role, content]));

/** Give a `Task({ description, agent })` its answer back. `false` when the answer does not fit its schema any more. */
async function restoreTask(task: TeamTask, raw: string, onValue: (value: unknown) => void): Promise<boolean> {
  if (task.shouldRun && !(await task.shouldExecute().catch(() => true))) return false;
  const problems = task.nonFatalErrors.length;
  const output = await checkedTaskOutput(task, raw, task.agent?.name);
  if (isSchema(task.outputJson ?? task.outputPydantic) && !('value' in output)) {
    task.nonFatalErrors.length = problems;
    return false;
  }
  task.result = output;
  task.status = 'completed';
  if ('value' in output) onValue(output.value);
  return true;
}

// ------------------------------------------------------------ what a step is

const sourceOf = (fn: Function): string => Function.prototype.toString.call(fn);

/** What a step does, as far as it can be seen: a changed step is another one. */
function definitionOf(step: any): unknown {
  if (typeof step === 'function') return sourceOf(step);
  if (step instanceof Pause) return ['pause', step.message, step.output];
  if (isTeamTask(step)) {
    const { description, expected_output, agent, tools, context, images, handler, guardrail, variables, agentConfig, outputVariable } = step;
    return {
      description, expected_output, agent: agentParts(agent), tools: namesOf(tools), context: context.map((item) => (typeof item === 'string' ? item : item.description)),
      images, handler, guardrail, variables, agentConfig, outputVariable, schema: step.outputJson ?? step.outputPydantic,
    };
  }
  if (agentOfStep(step) === step) return agentParts(step);
  const { agent, ...holds } = contentsOf(step.execute) ?? {};
  return [sourceOf(step.execute), holds, agentParts(agentOfStep(step) ?? agent)];
}

/** The agent of a step, also of one that {@link agentOfStep} does not know. */
const agentIn = (step: any): object | undefined =>
  agentOfStep(step) ?? (typeof step.execute === 'function' ? contentsOf(step.execute)?.agent : undefined);

const namesOf = (tools: unknown): string[] =>
  (Array.isArray(tools) ? tools : []).map((tool) => (typeof tool === 'string' ? tool : tool?.function?.name ?? tool?.name ?? '')).sort();

/** The tools and the session an agent was made with. Its first turn may add tools, such as those that read its skills, and the id of a session. */
const madeWith = new WeakMap<object, { tools: string[]; session?: string }>();

function agentParts(agent: any): unknown {
  if (!agent) return undefined;
  // Of an object of one's own only the settings: what it notes while it works must not make it another one.
  if (!supportsRunScope(agent)) return [sourceOf(agent.chat), ...['name', 'role', 'goal', 'instructions', 'llm', 'model'].map((key) => typeof agent[key] === 'string' && agent[key])];
  let made = madeWith.get(agent);
  if (!made) madeWith.set(agent, made = { tools: [...new Set([...namesOf(agent['tools']), ...agent['_toolsetToolNames']])].sort(), session: agent['_sessionId'] });
  const { name, role, goal, backstory, reasoningEffort, handoffs } = agent as Agent;
  return {
    name, role, goal, backstory, reasoningEffort, ...made, user: agent['_memorySource']?.userId, instructions: agent['instructions'], persona: agent['_persona'], model: agent['llm'],
    temperature: agent['defaultTemperature'], maxTokens: agent['defaultMaxTokens'], schema: agent['outputSchema'], templates: agent['_templates'],
    handoffs: handoffs.map(({ targetAgent }) => targetAgent), retries: agent['maxGuardrailRetries'],
    guardrails: agent['guardrails'].map((one: any) => [one.name, one.description, one.onFail, one.given]),
  };
}

/** The variables of the run by name, each as {@link stable} text. */
function variablesOf({ metadata }: WorkflowContext): Map<string, string> {
  return new Map(Object.keys(metadata).sort().filter((name) => metadata[name] !== undefined).map((name) => [name, textOfVariable(name, metadata[name])]));
}

function textOfVariable(name: string, value: unknown): string {
  try {
    return stable(value);
  } catch (error) {
    throw new Error(`its variable "${name}" cannot be read: ${messageOf(error)}`);
  }
}

/** What the steps before had made, and what the flow was started with, as text. A step may change it in place. */
function earlierIn(given: unknown, { input, stepResults }: WorkflowContext): Map<string, string> {
  const texts = new Map([['its input', stable(given)], ['the input of the flow', stable(input)]]);
  for (const [name, { output }] of stepResults) if (typeof output === 'object') texts.set(`the result of "${name}"`, stable(output));
  return texts;
}

function objectsIn(value: unknown, found = new Set<unknown>()): Set<unknown> {
  if (typeof value !== 'object' || value === null || found.has(value)) return found;
  found.add(value);
  for (const item of Object.values(value)) objectsIn(item, found);
  return found;
}

function shareAnObject(one: unknown, other: unknown): boolean {
  const objects = objectsIn(one);
  return objects.size > 0 && [...objectsIn(other)].some((item) => objects.has(item));
}

/** A value with more objects is not written out: a client or a page of a browser leads to all of a program. */
const MOST_OBJECTS = 200_000;
class Inside extends Set<unknown> {
  seen = 0;
}

/**
 * `value` as a text that is the same in every process, and another one for another value
 * or type. JSON does neither: it keeps the order of keys, and writes a `Map` as `{}`.
 */
export function stable(value: unknown, inside = new Inside()): string {
  if (typeof value === 'string') return JSON.stringify(value);
  if (typeof value === 'bigint') return `${value}n`;
  if (typeof value === 'function') return isSchemaObject(value) ? schemaText(value, inside) : `function ${JSON.stringify([value.name, sourceOf(value)])}`;
  if (typeof value !== 'object' || value === null) return String(value);
  if (inside.has(value)) return 'circular';
  if (++inside.seen > MOST_OBJECTS) throw new Error(`it holds more than ${MOST_OBJECTS} objects`);
  inside.add(value);
  try {
    return objectText(value, inside);
  } finally {
    inside.delete(value);
  }
}

function objectText(value: any, inside: Inside): string {
  const text = (item: unknown) => stable(item, inside);
  const list = (items: unknown[]) => `[${Array.from(items, text).join()}]`;
  if (Array.isArray(value)) return list(value);
  if (supportsRunScope(value)) return `agent ${text(agentParts(value))}`;
  if (isSchemaObject(value)) return schemaText(value, inside);
  // Not `instanceof`: a value may come from another window or context.
  const kind = Object.prototype.toString.call(value).slice(8, -1);
  if (kind === 'Date') return `Date ${+value}`;
  if (kind === 'RegExp') return `RegExp ${value}`;
  if (kind === 'Set') return `Set ${[...value].map(text).sort()}`;
  if (kind === 'Map') return `Map ${[...value].map((entry) => text(entry)).sort()}`;
  if (ArrayBuffer.isView(value)) return `${kind} ${new Uint8Array(value.buffer, value.byteOffset, value.byteLength)}`;
  if (kind === 'ArrayBuffer') return `${kind} ${new Uint8Array(value)}`;
  const prefix = isPlainObject(value) ? '' : `${value.constructor?.name} `;
  if (kind === 'Error') return `${prefix}${list([value.name, value.message])}`;
  // A URL and the like show what they hold only there.
  if (typeof value.toJSON === 'function') return `${prefix}${text(value.toJSON())}`;
  const parts = Object.keys(value).sort().filter((key) => value[key] !== undefined).map((key) => `${JSON.stringify(key)}:${text(value[key])}`);
  return `${prefix}{${parts}}`;
}

function schemaText(schema: any, inside: Inside): string {
  const json = attemptTo(() => jsonSchemaOf(schema));
  return `schema ${'value' in json ? stable(json.value, inside) : ''}`;
}

function isPlainObject(value: object): boolean {
  const prototype = Object.getPrototypeOf(value);
  return prototype === null || Object.getPrototypeOf(prototype) === null;
}

/**
 * A copy of `value`. Throws where JSON would change it, and says where: a `Date` would
 * come back as a text. A field that is `undefined` is left out.
 */
export function plain(value: unknown, at: string, inside: Set<unknown> = new Set()): unknown {
  const refuse = (what: string): never => { throw new TypeError(`${at || 'it'} ${what}`); };
  if (value === null || typeof value === 'string' || typeof value === 'boolean') return value;
  if (typeof value === 'number') return Number.isFinite(value) ? value : refuse(`is ${value}`);
  if (typeof value !== 'object') return refuse(value === undefined ? 'is undefined' : `is a ${typeof value}`);
  if (inside.has(value)) refuse('refers to itself');
  const within = (key: string | number) => (at ? `${at}.${key}` : `${key}`);
  inside.add(value);
  try {
    if (Array.isArray(value)) return Array.from(value, (item, i) => plain(item, within(i), inside));
    if (!isPlainObject(value)) refuse(`is a ${value.constructor?.name ?? 'special object'}`);
    return Object.fromEntries(Object.entries(value).filter(([, item]) => item !== undefined).map(([key, item]) => [key, plain(item, within(key), inside)]));
  } finally {
    inside.delete(value);
  }
}
