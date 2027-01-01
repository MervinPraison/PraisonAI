/**
 * Copies of an `Agent` that each hold their own conversation, for servers where
 * one agent object answers many callers (AgentOS sessions, route handlers).
 *
 * Tools, hooks, knowledge, learnings, budget, approval, the model client and a
 * memory file, database or custom memory store stay shared with the original.
 */
import { Memory } from '../memory/memory';
import type { Agent } from './simple';
import { randomUUID } from '../utils/uuid';
import { registerScopedAgent, shareTurnSeed } from './run-scope';

/** Agent set-up that runs once on the template, so copies start ready. */
export const PREPARE_STEPS = [
    'ensureAuthCredentials',
    'ensureProjectInstructions',
    'ensureSkills',
    'loadConfiguredTools',
    'ensureKnowledgeLoaded',
    'ensureLearnManager',
] as const;

/** Helpers that record the conversation and so need a copy per session. */
const PER_SESSION_HELPERS = ['contextManager', '_doomLoop'] as const;

/** Results of the last turn, meaningless on a new copy. */
const LAST_TURN_FIELDS = '_lastResult lastPlan lastAutonomyResult lastStopReason _taskContext _goalStore'.split(' ');

const proto = Object.getPrototypeOf;
const isFn = (v: unknown): v is (...a: any[]) => any => typeof v === 'function';

export function isSdkAgent(agent: any): agent is Agent {
    return isFn(agent?.getHistory) && isFn(agent?.setHistory);
}

/** An `AgentTeam`, whose `chat()` takes options as that of an Agent does. */
export function isSdkTeam(agent: any): agent is { chat(prompt: string, options?: { signal?: AbortSignal }): Promise<unknown> } {
    return Array.isArray(agent?.agents) && isFn(agent.streamEvents);
}

/** Same class and field values, with its own arrays, maps, sets and plain records. */
function copyInstance<T extends object>(source: T): T {
    const copy = Object.create(proto(source), Object.getOwnPropertyDescriptors(source));
    for (const k of Object.keys(copy)) {
        const v = copy[k];
        if (Array.isArray(v)) copy[k] = [...v];
        else if (v instanceof Map) copy[k] = new Map(v);
        else if (v instanceof Set) copy[k] = new Set(v);
        else if (v && proto(v) === Object.prototype) copy[k] = { ...v };
    }
    return copy;
}

/** The same memory settings and hand-made entries, without what conversations recorded. */
function forkMemory(source: Memory): Memory {
    const copy = copyInstance(source);
    for (const { id, metadata } of copy.getAll()) if (metadata?.sessionId !== undefined) copy['entries'].delete(id);
    return copy;
}

/** Whether every copy reads and writes the same memory: a file, a database or a custom store. */
export function sharesMemory(agent: Agent): boolean {
    const memory = agent['_memorySource'];
    return Boolean(memory?.source || (memory?.store && !(memory.store instanceof Memory)));
}

/** Whether `template` is a direct `Agent` instance safe to copy with `Object.create()`. */
function canShallowFork(t: any): boolean {
    const p = t && typeof t === 'object' && isFn(t.attributeOwnRequests) ? proto(t) : null;
    return Boolean(p && proto(p) === Object.prototype);
}

const SWAP_FIELDS = [...'sessionId runId _ownRunId dbAdapter _sessionFiles dbInitialized _dbRestore _savedUnrestored responseCache'.split(' '), ...LAST_TURN_FIELDS, ...PER_SESSION_HELPERS];
const LOCKED = new Set('chat start run ask ragQuery initDbSession'.split(' '));
const locks = new WeakMap<object, Promise<unknown>>();

function lockOf(t: object): Promise<() => void> {
    const prev = locks.get(t) ?? Promise.resolve();
    let release!: () => void;
    const next = new Promise<void>((r) => { release = r; });
    locks.set(t, prev.then(() => next));
    return prev.then(() => release);
}

function baseProto(t: any): any {
    let p = proto(t), q: any;
    while (p && (q = proto(p)) && q !== Object.prototype) p = q;
    return isFn(p?.copyMessage) ? p : null;
}

function clearDbFlags(t: any): void {
    if ('_ownRunId' in t) t._ownRunId = true;
    if ('_dbRestore' in t) t._dbRestore = undefined;
    if (t._sessionFiles) { t.dbAdapter = undefined; t._sessionFiles = false; }
}

function applySession(t: any, sessionId?: string): void {
    t.sessionId = sessionId ?? randomUUID();
    t.runId = randomUUID();
    if ('dbInitialized' in t) t.dbInitialized = sessionId === undefined;
    if ('_savedUnrestored' in t) t._savedUnrestored = undefined;
    clearDbFlags(t);
    for (const k of LAST_TURN_FIELDS) if (k in t) t[k] = null;
}

function finishFork(fork: any, template: any): any {
    registerScopedAgent(fork);
    shareTurnSeed(fork, template);
    return fork;
}

/**
 * Session-isolated handle for an `Agent` subclass: invokes an opt-in `clone(sessionId?)`
 * hook when it returns a distinct instance, or serializes turns on the real subclass
 * instance while swapping per-session state so `#private` slots always keep their receiver.
 */
function forkSubclass(t: any, sessionId?: string): any {
    if (isFn(t.clone)) {
        const c = t.clone(sessionId);
        if (c && typeof c === 'object' && c !== t) {
            c.setHistory?.([]);
            applySession(c, sessionId);
            c.attributeOwnRequests?.();
            return finishFork(c, t);
        }
    }

    const base = baseProto(t), ms = t._memorySource;
    let history: any[] = [];
    const own: Record<string, any> = { sessionId: sessionId ?? randomUUID(), runId: randomUUID(), dbInitialized: sessionId === undefined, _savedUnrestored: undefined };
    for (const k of LAST_TURN_FIELDS) if (k in t) own[k] = null;
    for (const k of PER_SESSION_HELPERS) if (t[k]) own[k] = copyInstance(t[k]);
    if (t.responseCache instanceof Map) own.responseCache = new Map();
    const ownMem = ms?.store instanceof Memory ? forkMemory(ms.store) : undefined;
    const setOwn = (k: string, v: any) => (own[k] = k === 'dbInitialized' ? Boolean(v) : v);

    const enter = async (): Promise<() => void> => {
        const release = await lockOf(t);
        let savedH: any[] | undefined, savedS: any;
        const saved: Array<[string, any]> = [];
        const restore = () => {
            if (savedH !== undefined) t.setHistory(savedH);
            for (const [k, v] of saved) t[k] = v;
            if (ownMem && ms) ms.store = savedS;
        };
        try {
            savedH = t.getHistory();
            for (const k of SWAP_FIELDS) if (k in t) saved.push([k, t[k]]);
            savedS = ms?.store;
            t.setHistory(history);
            for (const k in own) if (k in t || k === 'sessionId' || k === 'runId') t[k] = own[k];
            clearDbFlags(t);
            if (ownMem && ms) ms.store = ownMem;
        } catch (err) { try { restore(); } finally { release(); } throw err; }
        return () => {
            try {
                history = t.getHistory();
                for (const k in own) if (k in t && k !== 'runId') setOwn(k, t[k]);
                restore();
            } finally { release(); }
        };
    };

    const withLock = async (fn: () => unknown): Promise<any> => { const leave = await enter(); try { return await fn(); } finally { leave(); } };
    const withStream = (fn: (...a: any[]) => AsyncIterable<any>) => async function* (...a: any[]) { const leave = await enter(); try { yield* fn.apply(t, a); } finally { leave(); } };
    const reset = (msgs: any[]) => { history = msgs; own.dbInitialized = true; own._savedUnrestored = undefined; own.responseCache?.clear(); };

    const fixed: Record<string, any> = {
        getHistory: () => (base ? base.getHistory.call({ messages: history, copyMessage: base.copyMessage }) : [...history]),
        setHistory: (m: readonly any[]) => {
            if (base) { const s = { messages: history, responseCache: new Map(), copyMessage: base.copyMessage }; base.setHistory.call(s, m); reset(s.messages); }
            else if (Array.isArray(m)) reset([...m]);
            else throw new Error('setHistory: expected an array of messages');
        },
        clearHistory: async (clearDb = true) => { reset([]); if (clearDb && isFn(t.clearHistory)) await withLock(() => t.clearHistory(true)); },
        clearCache: () => { own.responseCache?.clear(); },
        getSessionId: () => own.sessionId,
        getRunId: () => own.runId,
        getMemory: () => ownMem ?? t.getMemory?.(),
        getResult: () => own._lastResult ?? null,
    };

    return finishFork(new Proxy(t, {
        get(target, p) {
            const str = typeof p === 'string';
            if (str) { if (p in fixed) return fixed[p]; if (p in own) return own[p]; }
            const v = Reflect.get(target, p, target);
            if (!isFn(v)) return v;
            const n = v.constructor?.name;
            if (p === 'stream' || p === 'streamEvents' || n === 'AsyncGeneratorFunction') return withStream(v);
            if ((str && LOCKED.has(p)) || n === 'AsyncFunction') return (...a: any[]) => withLock(() => v.apply(target, a));
            return v.bind(target);
        },
        set(target, p, v) {
            return typeof p === 'string' && p in own && p !== 'runId' ? (setOwn(p, v), true) : Reflect.set(target, p, v, target);
        },
    }), t);
}

/** A copy of an SDK Agent with an empty conversation, bound to `sessionId` when given. */
export function forkAgent(template: any, sessionId?: string): any {
    if (!canShallowFork(template)) return forkSubclass(template, sessionId);
    const f: any = copyInstance(template);
    for (const k of PER_SESSION_HELPERS) if (f[k]) f[k] = copyInstance(f[k]);
    if (f._memorySource?.store instanceof Memory) f._memorySource.store = forkMemory(f._memorySource.store);
    // A managed backend holds the conversation itself.
    if (isFn(f._managedBackend?.fork)) f._managedBackend = f._managedBackend.fork();
    f.setHistory([]);
    applySession(f, sessionId);
    f.attributeOwnRequests();
    return finishFork(f, template);
}

/** Load credentials, skills, tools and knowledge, so that copies start ready. */
export async function prepareAgent(agent: Agent): Promise<void> {
    for (const step of PREPARE_STEPS) await agent[step]?.();
}
