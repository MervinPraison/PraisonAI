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
import { makerOf } from './agent-source';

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
const LAST_TURN_FIELDS = ['_lastResult', 'lastPlan', 'lastAutonomyResult', 'lastStopReason', '_taskContext', '_goalStore'];

export function isSdkAgent(agent: any): agent is Agent {
    return typeof agent?.getHistory === 'function' && typeof agent?.setHistory === 'function';
}

/** An `AgentTeam`, whose `chat()` takes options as that of an Agent does. */
export function isSdkTeam(agent: any): agent is { chat(prompt: string, options?: { signal?: AbortSignal }): Promise<unknown> } {
    return Array.isArray(agent?.agents) && typeof agent.streamEvents === 'function';
}

/** Same class and field values, with its own arrays, maps, sets and plain records. */
function copyInstance<T extends object>(source: T): T {
    const copy = Object.create(Object.getPrototypeOf(source), Object.getOwnPropertyDescriptors(source));
    for (const key of Object.keys(copy)) {
        const value = copy[key];
        if (Array.isArray(value)) copy[key] = [...value];
        else if (value instanceof Map) copy[key] = new Map(value);
        else if (value instanceof Set) copy[key] = new Set(value);
        else if (value && Object.getPrototypeOf(value) === Object.prototype) copy[key] = { ...value };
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

/**
 * A copy of an SDK Agent with an empty conversation, bound to `sessionId` when given.
 * When a function made `template`, the function makes this one as well.
 */
export function forkAgent(template: any, sessionId?: string): any {
    const maker = makerOf(template);
    if (!maker && isSdkAgent(template)) {
        for (const k of ['chat', 'stream', 'streamEvents', 'start']) {
            const desc = Object.getOwnPropertyDescriptor(template, k);
            if (desc && (typeof desc.value === 'function' || typeof desc.get === 'function')) {
                throw new Error(`Agent has own '${k}'; pass a factory function (() => new ...) instead.`);
            }
        }
    }
    const fork: Agent = maker?.() ?? copyInstance(template);
    if (!isSdkAgent(fork)) return fork;
    const fields = fork as unknown as Record<string, any>;
    for (const key of PER_SESSION_HELPERS) {
        if (fork[key]) fields[key] = copyInstance(fields[key]);
    }
    const memory = fork['_memorySource'];
    if (memory?.store instanceof Memory) memory.store = forkMemory(memory.store);
    for (const key of LAST_TURN_FIELDS) if (key in fork) fields[key] = null;
    // A managed backend holds the conversation itself.
    if (typeof fork['_managedBackend']?.fork === 'function') fork['_managedBackend'] = fork['_managedBackend'].fork();
    fork.setHistory([]);
    fork['sessionId'] = sessionId ?? randomUUID();
    fork['runId'] = randomUUID();
    fork['_ownRunId'] = true;
    if (fork['_sessionFiles']) {
        // The files are for the `sessionId` in the app's own code. A copy may be
        // bound to an id that a caller chose, which must not open them.
        fork['dbAdapter'] = undefined;
        fork['_sessionFiles'] = false;
    }
    // A bound session loads its saved messages on the first turn; a one-off has none.
    fork['dbInitialized'] = sessionId === undefined;
    fork['_dbRestore'] = undefined;
    fork['_savedUnrestored'] = undefined;

    fork.attributeOwnRequests();
    registerScopedAgent(fork);
    shareTurnSeed(fork, template);
    return fork;
}

/** Load credentials, skills, tools and knowledge, so that copies start ready. */
export async function prepareAgent(agent: Agent): Promise<void> {
    for (const step of PREPARE_STEPS) await agent[step]?.();
}
