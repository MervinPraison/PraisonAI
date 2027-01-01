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
 *
 * An agent that came from a function (`agents: [() => new MyAgent()]`) is not
 * copied: the function makes one for each conversation.
 */
import { Logger } from '../utils/logger';
import { explainCopyError, makerOf } from '../agent/agent-source';
import { forkAgent, isSdkAgent, prepareAgent, sharesMemory } from '../agent/fork';
import { servedEvents, type Answerer, type ServedEvent } from '../agent/served-events';
import type { Agent, AgentStreamOptions } from '../agent/simple';
import { markServesOthers } from '../utils/serves-others';

export interface ChatAgent extends Answerer {
    chat: (message: string, ...rest: any[]) => Promise<string>;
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
function savedSessionId(template: Agent, sessionId: string): string {
    const name = template.name === template['_generatedName'] ? '' : String(template.name);
    return `${name.replace(/[%:]/g, encodeURIComponent)}:${sessionId}`;
}

export class AgentSessions {
    /** Least recently used first. */
    private readonly sessions = new Map<string, SessionEntry>();
    private readonly agentIds = new WeakMap<object, number>();
    private readonly prepared = new WeakMap<object, Promise<void>>();
    private nextAgentId = 0;

    /** @param maxSessions Conversations kept in memory; the least recently used idle one goes first. */
    constructor(private readonly maxSessions: number, private readonly server = 'AgentOS') {
        markServesOthers();
    }

    /** Conversations currently kept in memory. */
    get size(): number {
        return this.sessions.size;
    }

    /** Send one message to `template`'s conversation `sessionId`, or to a one-off copy. */
    async chat(template: ChatAgent, message: string, sessionId?: string, signal?: AbortSignal): Promise<string> {
        return this.run(template, sessionId, (agent) => (signal ? agent.chat(message, undefined, signal) : agent.chat(message)));
    }

    /** Use the copy of `template` that belongs to `sessionId` once its earlier turns are over. */
    async run<T>(template: ChatAgent, sessionId: string | undefined, use: (agent: ChatAgent) => Promise<T>): Promise<T> {
        const turn = await this.open(template, sessionId);
        try {
            return await use(turn.agent);
        } catch (error) {
            throw explainCopyError(error, template, this.server);
        } finally {
            turn.close();
        }
    }

    /** The same turn while it happens. `history` is what a one-off copy starts with. */
    async *stream(
        template: Answerer,
        message: string,
        options: AgentStreamOptions & { sessionId?: string; history?: readonly any[] } = {},
    ): AsyncGenerator<ServedEvent, void> {
        const { sessionId, history, ...turnOptions } = options;
        const turn = await this.open(template, sessionId);
        try {
            if (history && isSdkAgent(turn.agent)) (turn.agent as any).setHistory(history);
            yield* servedEvents(turn.agent, message, turnOptions);
        } catch (error) {
            throw explainCopyError(error, template, this.server);
        } finally {
            turn.close();
        }
    }

    /** What was said in a conversation, or `undefined` when there is none. */
    async history(template: ChatAgent, sessionId: string): Promise<any[] | undefined> {
        if (!isSdkAgent(template)) return undefined;
        const open = this.sessions.get(this.key(template, sessionId))?.agent as Agent | undefined;
        const agent: Agent = open ?? forkAgent(template, savedSessionId(template, sessionId));
        if (!open) await agent['initDbSession']?.();
        const messages = agent.getHistory();
        return messages.length > 0 ? messages : undefined;
    }

    /** The agent for one turn, once the earlier turns of its session are over. */
    private async open<T extends Answerer>(template: T, sessionId?: string): Promise<{ agent: T; close(): void }> {
        const agent = template as unknown as Agent;
        const made = makerOf(template) !== undefined;
        if (!isSdkAgent(template) && !made) return { agent: template, close: () => {} };
        // An agent of its own prepares itself on its first turn.
        if (!made) await this.prepare(agent);
        if (sessionId === undefined) return { agent: forkAgent(template), close: () => {} };

        const key = this.key(template, sessionId);
        const entry = this.sessions.get(key)
            ?? { agent: forkAgent(template, savedSessionId(agent, sessionId)), tail: Promise.resolve(), pending: 0 };
        this.sessions.delete(key);
        this.sessions.set(key, entry);
        entry.pending++;
        // Turns of one session run in order; other sessions are not held up.
        const before = entry.tail;
        let over!: () => void;
        entry.tail = new Promise<void>((resolve) => { over = resolve; });
        this.evict();
        await before;
        return {
            agent: entry.agent as unknown as T,
            close: () => {
                over();
                entry.pending--;
                this.evict();
            },
        };
    }

    private key(template: object, sessionId: string): string {
        return `${this.agentId(template)}:${sessionId}`;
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
    private prepare(template: Agent): Promise<void> {
        let ready = this.prepared.get(template);
        if (!ready) {
            ready = this.runPrepareSteps(template);
            this.prepared.set(template, ready);
            ready.catch(() => this.prepared.delete(template));
        }
        return ready;
    }

    private async runPrepareSteps(template: Agent): Promise<void> {
        if (template['_managedBackend'] && !template['_managedBackend'].fork) {
            await Logger.warn(
                `${this.server}: agent "${template.name}" runs on a managed backend, which keeps its own conversation; ` +
                'its sessions are only as separate as that backend makes them.',
            );
        }
        if (template['_managedBackend'] || template['_runtime']) return;
        if (sharesMemory(template)) {
            await Logger.warn(
                `${this.server}: agent "${template.name}" has a memory file or custom memory store, which all sessions share. ` +
                'Use `memory: true` for memory that stays within one session.',
            );
        }
        await prepareAgent(template);
    }
}
