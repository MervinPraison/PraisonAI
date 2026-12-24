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
 * With a `db`, a conversation is saved under `<agent name>:<session_id>`, so
 * agents that share a database do not load each other's messages when a client
 * sends them the same `session_id`. Python's MCP agent server does the same;
 * Python's AgentOS uses the `session_id` alone.
 *
 * Tools, hooks, knowledge, learnings, budget, approval and the model client
 * stay shared with the template. So does a memory file or a custom memory
 * store, because sharing it between conversations is what it is for.
 * An object that is not an SDK Agent (a test double, a custom `chat()` object)
 * cannot be copied safely and is used as it is, as in Python.
 */
import { Memory } from '../memory/memory';
import { Logger } from '../utils/logger';
import { forkAgent, isSdkAgent, prepareAgent } from '../agent/fork';

export interface ChatAgent {
    name?: string;
    chat: (message: string) => Promise<string>;
}

interface SessionEntry {
    agent: ChatAgent;
    /** Settles when the last queued turn of this session is over. */
    tail: Promise<unknown>;
    pending: number;
}

/**
 * The id a conversation is saved under. It is the same after a restart, so an
 * agent that was given no name counts as '' and not as its generated name.
 * `:` and `%` in a name are escaped, so two names never produce the same id.
 */
function savedSessionId(template: any, sessionId: string): string {
    const name = template.name === template._generatedName ? '' : String(template.name);
    return `${name.replace(/[%:]/g, encodeURIComponent)}:${sessionId}`;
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
            ?? { agent: forkAgent(template, savedSessionId(template, sessionId)), tail: Promise.resolve(), pending: 0 };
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
        await prepareAgent(template);
    }
}
