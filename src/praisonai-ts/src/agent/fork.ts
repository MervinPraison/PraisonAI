/**
 * Copies of an `Agent` that each hold their own conversation, for servers where
 * one agent object answers many callers (AgentOS sessions, route handlers).
 *
 * Tools, hooks, knowledge, learnings, budget, approval, the model client and a
 * memory file or custom memory store stay shared with the original.
 */
import { Memory } from '../memory/memory';
import { randomUUID } from '../utils/uuid';
import { registerScopedAgent, shareTurnSeed } from './run-scope';

/** Agent set-up that runs once on the template, so copies start ready. */
const PREPARE_STEPS = [
    'ensureAuthCredentials',
    'ensureSkillsPrompt',
    'loadConfiguredTools',
    'ensureKnowledgeLoaded',
    'ensureLearnManager',
];

/** Helpers that record the conversation and so need a copy per session. */
const PER_SESSION_HELPERS = ['contextManager', '_doomLoop'];

/** Results of the last turn, meaningless on a new copy. */
const LAST_TURN_FIELDS = ['_lastResult', 'lastPlan', 'lastStopReason', '_taskContext'];

export function isSdkAgent(agent: any): boolean {
    return typeof agent?.getHistory === 'function' && typeof agent?.setHistory === 'function';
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
    for (const { id, metadata } of copy.getAll()) if (metadata?.sessionId !== undefined) copy.delete(id);
    return copy;
}

/** Whether every copy reads and writes the same memory: a memory file or a custom store. */
export function sharesMemory(agent: any): boolean {
    return Boolean(agent._memoryFile || (agent.memory && !(agent.memory instanceof Memory)));
}

/** A copy of an SDK Agent with an empty conversation, bound to `sessionId` when given. */
export function forkAgent(template: any, sessionId?: string): any {
    const fork = copyInstance(template) as any;
    for (const key of PER_SESSION_HELPERS) {
        if (fork[key]) fork[key] = copyInstance(fork[key]);
    }
    if (fork.memory instanceof Memory) fork.memory = forkMemory(fork.memory);
    for (const key of LAST_TURN_FIELDS) if (key in fork) fork[key] = null;
    fork.setHistory([]);
    fork.sessionId = sessionId ?? randomUUID();
    // A bound session loads its saved messages on the first turn; a one-off has none.
    fork.dbInitialized = sessionId === undefined;
    fork._dbRestore = undefined;
    fork._savedUnrestored = undefined;

    registerScopedAgent(fork);
    shareTurnSeed(fork, template);
    return fork;
}

/** Load credentials, skills, tools and knowledge, so that copies start ready. */
export async function prepareAgent(agent: any): Promise<void> {
    for (const step of PREPARE_STEPS) {
        if (typeof agent[step] === 'function') await agent[step]();
    }
}
