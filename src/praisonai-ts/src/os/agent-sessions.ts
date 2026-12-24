/**
 * One conversation per `session_id` for the agents AgentOS serves.
 *
 * The Agent instances given to AgentOS are templates: they are never chatted
 * with directly. Mirrors Python's AgentOS (`_isolate_agent` and
 * `api/agent_invoke.py`):
 *
 * - with a `session_id`, the caller talks to a copy of the agent that belongs
 *   to that session, so follow-up requests continue the same conversation;
 * - without one, every request gets a fresh copy and nothing is remembered.
 *
 * Tools, hooks, knowledge, learnings, budget, approval and the model client
 * stay shared with the template. So does a memory file or a custom memory
 * store, because sharing it between conversations is what it is for.
 * An object that is not an SDK Agent (a test double, a custom `chat()` object)
 * cannot be copied safely and is used as it is, as in Python.
 */
import { Memory } from '../memory/memory';
import { Logger } from '../utils/logger';
import { randomUUID } from '../utils/uuid';

export interface ChatAgent {
    name?: string;
    chat: (message: string) => Promise<string>;
}

/** Agent set-up that runs once on the template, so copies start ready. */
const PREPARE_STEPS = [
    'ensureAuthCredentials',
    'ensureSkillsPrompt',
    'ensureWebTool',
    'ensureToolsetTools',
    'ensureKnowledgeLoaded',
    'ensureLearnManager',
];

/** Helpers that record the conversation and so need a copy per session. */
const PER_SESSION_HELPERS = ['memory', 'contextManager', '_doomLoop'];

/** Results of the last turn, meaningless on a new copy. */
const LAST_TURN_FIELDS = ['_lastResult', 'lastPlan', 'lastStopReason', '_taskContext'];

function isSdkAgent(agent: any): boolean {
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

/** A copy of an SDK Agent with an empty conversation, bound to `sessionId` when given. */
function forkAgent(template: any, sessionId?: string): any {
    const fork = copyInstance(template) as any;
    for (const key of PER_SESSION_HELPERS) {
        const helper = fork[key];
        if (helper && (key !== 'memory' || helper instanceof Memory)) fork[key] = copyInstance(helper);
    }
    for (const key of LAST_TURN_FIELDS) if (key in fork) fork[key] = null;
    fork.setHistory([]);
    fork.sessionId = sessionId ?? randomUUID();
    // A bound session loads its saved messages on the first turn; a one-off has none.
    fork.dbInitialized = sessionId === undefined;

    // Handoff tools are bound to the agent that registered them.
    if (typeof fork.executeHandoff === 'function') {
        for (const handoff of fork.handoffs ?? []) {
            fork.registerToolFunction(
                handoff.getToolDefinition().name,
                (...args: unknown[]) => fork.executeHandoff(handoff, ...args),
            );
        }
    }
    return fork;
}

interface SessionEntry {
    agent: ChatAgent;
    /** Settles when the last queued turn of this session is over. */
    tail: Promise<unknown>;
    pending: number;
}

export class AgentSessions {
    /** Least recently used first. */
    private readonly sessions = new Map<string, SessionEntry>();
    private readonly agentIds = new WeakMap<object, number>();
    private readonly prepared = new WeakMap<object, Promise<void>>();
    private nextAgentId = 0;

    /** @param maxSessions Conversations kept in memory; the least recently used idle one goes first. */
    constructor(private readonly maxSessions: number) {}

    /** Conversations currently kept in memory. */
    get size(): number {
        return this.sessions.size;
    }

    /** Send one message to `template`'s conversation `sessionId`, or to a one-off copy. */
    async chat(template: ChatAgent, message: string, sessionId?: string): Promise<string> {
        if (!isSdkAgent(template)) return template.chat(message);
        await this.prepare(template);
        if (sessionId === undefined) return forkAgent(template).chat(message);

        const key = `${this.agentId(template)}:${sessionId}`;
        const entry = this.sessions.get(key)
            ?? { agent: forkAgent(template, sessionId), tail: Promise.resolve(), pending: 0 };
        this.sessions.delete(key);
        this.sessions.set(key, entry);
        entry.pending++;
        // Turns of one session run in order; other sessions are not held up.
        const turn = entry.tail.then(() => entry.agent.chat(message));
        entry.tail = turn.catch(() => undefined);
        this.evict();
        try {
            return await turn;
        } finally {
            entry.pending--;
            this.evict();
        }
    }

    private agentId(agent: object): number {
        let id = this.agentIds.get(agent);
        if (id === undefined) this.agentIds.set(agent, (id = this.nextAgentId++));
        return id;
    }

    private evict(): void {
        if (this.sessions.size <= this.maxSessions) return;
        for (const [key, entry] of this.sessions) {
            if (entry.pending > 0) continue;
            this.sessions.delete(key);
            if (this.sessions.size <= this.maxSessions) return;
        }
    }

    /** Load credentials, skills, tools and knowledge once instead of once per request. */
    private prepare(template: any): Promise<void> {
        let ready = this.prepared.get(template);
        if (!ready) {
            ready = this.runPrepareSteps(template);
            this.prepared.set(template, ready);
            ready.catch(() => this.prepared.delete(template));
        }
        return ready;
    }

    private async runPrepareSteps(template: any): Promise<void> {
        if (template._managedBackend) {
            await Logger.warn(
                `AgentOS: agent "${template.name}" runs on a managed backend, which keeps its own conversation; ` +
                'its sessions are only as separate as that backend makes them.',
            );
        }
        if (template._managedBackend || template._runtime) return;
        if (template._memoryFile || (template.memory && !(template.memory instanceof Memory))) {
            await Logger.warn(
                `AgentOS: agent "${template.name}" has a memory file or custom memory store, which all sessions share. ` +
                'Use `memory: true` for memory that stays within one session.',
            );
        }
        for (const step of PREPARE_STEPS) {
            if (typeof template[step] === 'function') await template[step]();
        }
    }
}
