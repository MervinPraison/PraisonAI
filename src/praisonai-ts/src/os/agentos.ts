/**
 * AgentOS Implementation
 * 
 * Production platform for deploying AI agents as web services.
 * Implements the AgentOSProtocol for serving agents via HTTP.
 * 
 * @example Basic Usage
 * ```typescript
 * import { AgentOS, Agent } from 'praisonai';
 * 
 * const assistant = new Agent({
 *   name: 'assistant',
 *   instructions: 'Be helpful'
 * });
 * 
 * const app = new AgentOS({
 *   name: 'My AI App',
 *   agents: [assistant]
 * });
 * 
 * await app.serve({ port: 8000 });
 * ```
 * 
 * Conversations: `POST /api/chat` takes an optional `session_id`. Requests with
 * the same `session_id` continue one conversation, and different sessions never
 * see each other's messages. A request without a `session_id` stands alone:
 * nothing is remembered for the next one. AgentOS has one API key, so every
 * client that holds it can continue any session it can name: use ids that
 * cannot be guessed, or set them in your own server. Each agent has its own
 * conversation for a `session_id`, also in a shared `db`, where it is saved
 * under `<agent name>:<session_id>` (`:` and `%` in the name are saved as `%3A`
 * and `%25`). Name your agents and keep the names: a
 * renamed agent starts afresh, and agents without a name share theirs.
 * An Agent of your own on that `db` joins the conversation when its `sessionId`
 * is that id. For a separate one, choose a `sessionId` that does not start with
 * the name of a served agent and a colon.
 * 
 * `POST /api/chat/stream` takes the same body and answers while the agent works,
 * as server-sent events: `{"delta": "..."}` for each piece of the answer, or one
 * `{"response": "..."}` for an answer that is only known at the end, then
 * `{"done": true}`. `{"error": "..."}` ends an answer that failed.
 * 
 * `POST /api/teams/<name>/run` and `POST /api/flows/<name>/run` take
 * `{"message": "..."}`. Every run stands alone.
 * 
 * @example With Teams and Flows
 * ```typescript
 * const app = new AgentOS({
 *   name: 'My AI App',
 *   agents: [assistant],
 *   teams: [myTeam],
 *   flows: [myFlow],
 *   config: { port: 9000, debug: true }
 * });
 * ```
 */

import type { AgentOSProtocol } from './protocols';
import type { AgentOSConfig } from './config';
import { AGENTOS_BIND, DEFAULT_AGENTOS_CONFIG, mergeConfig } from './config';
import { FOREIGN_PAGE, isFromForeignPage, requireBindToken, tokenMatches } from '../utils/bind-guard';
import { redactError } from '../observability/redact';
import { agentFrom } from '../agent/agent-source';
import type { AgentSessions } from './agent-sessions';
import { corsHeaders, errorText, HttpError, MAX_BODY_BYTES, sseEvent, streamResponse, toNodeHandler } from '../utils/web-server';
import { separateRun } from '../workflows/loop-scope';
import { linkAbortSignal } from '../utils/abort-link';
import { Logger } from '../utils/logger';
import { nodeRequire } from '../utils/node-require';
import { isMissingPackage, MissingPackageError, optionalImport } from '../utils/optional-import';
import { markServesOthers } from '../utils/serves-others';

/** For serve(): a bundler can include it. */
async function importExpress(): Promise<any> {
    // @ts-ignore - optional dependency
    const express = await optionalImport('express', () => import('express'), { neededBy: 'AgentOS' });
    return (express as any).default ?? express;
}

/** For getApp(), which is not async. */
function loadExpress(): any {
    try {
        return nodeRequire()('express');
    } catch (error) {
        throw isMissingPackage(error, 'express') ? new MissingPackageError('express', { neededBy: 'AgentOS' }, error) : error;
    }
}

/** The origin of a page served on this machine. */
const LOCAL_PAGE = /^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/;

/** Longest accepted `session_id`. */
const MAX_SESSION_ID_LENGTH = 512;

// Type imports for Agent, AgentTeam, AgentFlow (avoid circular deps)
type Agent = {
    name?: string;
    role?: string;
    instructions?: string;
    chat: (message: string) => Promise<string>;
};

type AgentTeam = {
    name?: string;
    agents?: Agent[];
    start: (...args: any[]) => Promise<any>;
};

type AgentFlow = {
    name?: string;
    run: (input: any, options?: any) => Promise<any>;
};

/**
 * Chat request body
 */
interface ChatRequest {
    message: string;
    agent_name?: string;
    /** Continues that conversation; without it the request stands alone. */
    session_id?: string | number | null;
}

/**
 * Chat response body
 */
interface ChatResponse {
    response: string;
    agent_name: string;
    session_id?: string | number | null;
}

/**
 * AgentOS constructor options
 */
export interface AgentOSOptions {
    /** Name of the application */
    name?: string;

    /**
     * The agents to serve. A class with `#private` fields cannot be copied for each
     * conversation: give a function instead, `() => new MyAgent()`. It is called once
     * at the start, for the name, and once for each conversation.
     */
    agents?: any[];

    /** List of AgentTeam instances to serve */
    teams?: any[];

    /** List of AgentFlow instances to serve */
    flows?: any[];

    /** Server configuration */
    config?: AgentOSConfig;

    // Backward compatibility aliases
    /** @deprecated Use `teams` instead */
    managers?: any[];

    /** @deprecated Use `flows` instead */
    workflows?: any[];
}

/** Aborts when the connection closes before `res` has been sent. */
function leftBefore(res: any): AbortSignal {
    const gone = new AbortController();
    const leave = () => { if (!res.writableEnded) gone.abort(); };
    if (res.destroyed) leave();
    else res.on('close', leave);
    return gone.signal;
}

/**
 * Production platform for deploying AI agents as web services.
 * 
 * AgentOS wraps agents, teams, and flows into a unified HTTP
 * application with REST endpoints.
 */
export class AgentOS implements AgentOSProtocol {
    /** Application name */
    readonly name: string;

    /** List of Agent instances */
    readonly agents: Agent[];

    /** List of AgentTeam instances */
    readonly teams: AgentTeam[];

    /** List of AgentFlow instances */
    readonly flows: AgentFlow[];

    /** Merged configuration */
    readonly config: Required<Omit<AgentOSConfig, 'metadata'>> & { metadata: Record<string, any> };

    /** HTTP server instance (lazy initialized) */
    private _server: any = null;

    /** Express app instance (lazy initialized) */
    private _app: any = null;
    private _express?: any;
    /** Set only when the caller chose one. */
    private readonly _timeoutSeconds?: number;
    private readonly _corsChosen: boolean;

    /** One conversation per agent and session_id. */
    private _sessions?: Promise<AgentSessions>;

    /**
     * Create a new AgentOS instance.
     * 
     * @param options - AgentOS options
     */
    constructor(options: AgentOSOptions = {}) {
        this.name = options.name || DEFAULT_AGENTOS_CONFIG.name;
        const agents = options.agents || [];
        this.agents = agents.some((agent) => typeof agent === 'function') ? agents.map(agentFrom) : agents;

        // Support both new names and legacy aliases
        this.teams = options.teams || options.managers || [];
        this.flows = options.flows || options.workflows || [];

        // Merge config with defaults
        this.config = mergeConfig({
            name: this.name,
            ...options.config,
        });
        this._timeoutSeconds = options.config?.timeout;
        this._corsChosen = options.config?.corsOrigins !== undefined;
        if (options.config?.logLevel || options.config?.debug) Logger.setLevel(this.config.logLevel);
        if (this.config.workers > 1) {
            this._warn('AgentOS: `workers` is not supported. Run several processes behind a load balancer instead.');
        }
    }

    private _warn(message: string): void {
        if (this.config.logLevel !== 'error') console.warn(message);
    }

    /**
     * Create the Express application.
     * 
     * @returns Express app instance
     */
    private _createApp(): any {
        markServesOthers(); // tasks made through any route are made for others
        const express = this._express ??= loadExpress();
        const app = express();

        app.use((req: any, res: any, next: any) => {
            const { origin } = req.headers;
            // Without a key, `*` would let every website its owner visits use the agents. That has to be asked for.
            const closed = !this.config.apiKey && !this._corsChosen;
            // Only for the server of serve(): in an app of your own, who may call is up to you.
            if (closed && this._server && isFromForeignPage(req)) return res.status(403).json({ error: FOREIGN_PAGE });
            if (closed && !LOCAL_PAGE.test(origin ?? '')) return next();
            const headers = corsHeaders({
                origin: closed ? origin : this.config.corsOrigins,
                credentials: true,
                methods: ['GET', 'POST', 'PUT', 'DELETE', 'OPTIONS'],
                headers: ['Content-Type', 'Authorization', 'X-Auth-Token'],
            }, origin);
            if (closed) headers.Vary = 'Origin';
            for (const [name, value] of Object.entries(headers)) res.setHeader(name, value);
            if (req.method === 'OPTIONS') return res.sendStatus(204);
            next();
        });

        // Optional API key middleware (except /health)
        if (this.config.apiKey) {
            app.use((req: any, res: any, next: any) => {
                if (req.path === '/health') {
                    return next();
                }

                const authHeader = req.headers.authorization;
                if (typeof authHeader === 'string' && authHeader.startsWith('Bearer ')) {
                    if (tokenMatches(authHeader.slice(7), this.config.apiKey)) {
                        return next();
                    }
                }

                const xAuth = req.headers['x-auth-token'] ?? req.headers['X-Auth-Token'];
                if (tokenMatches(xAuth, this.config.apiKey)) {
                    return next();
                }

                return res.status(401).json({ error: 'Unauthorized' });
            });
        }

        app.use(express.json({ limit: MAX_BODY_BYTES }));

        // Register routes
        this._registerRoutes(app);

        // What a route throws, and a body that is not JSON or too long.
        app.use((error: any, _req: any, res: any, next: any) => {
            if (res.headersSent) return next(error);
            // A model provider's error has a status too, which is not about this request.
            const own = error instanceof HttpError || error instanceof URIError || error?.expose;
            const status = own ? Number(error.status) || 400 : 500;
            if (status >= 500) console.error('AgentOS error:', redactError(error));
            res.status(status).json({ error: errorText(error) });
        });

        return app;
    }

    /**
     * Register API routes.
     * 
     * @param app - Express app instance
     */
    private _registerRoutes(app: any): void {
        const { apiPrefix } = this.config;

        // GET / - Root info
        app.get('/', (req: any, res: any) => {
            res.json({
                name: this.name,
                status: 'running',
                agents: this.agents.map(a => a.name || 'unnamed'),
                teams: this.teams.length,
                flows: this.flows.length,
            });
        });

        // GET /health - Health check
        app.get('/health', (req: any, res: any) => {
            res.json({ status: 'healthy' });
        });

        // GET /api/agents - List agents
        app.get(`${apiPrefix}/agents`, (req: any, res: any) => {
            res.json({
                agents: this.agents.map((agent, i) => ({
                    name: agent.name || `agent_${i}`,
                    role: agent.role || null,
                    instructions: agent.instructions
                        ? (agent.instructions.length > 100
                            ? agent.instructions.substring(0, 100) + '...'
                            : agent.instructions)
                        : null,
                })),
            });
        });

        // Express 4 does not catch what an async route throws. `gone` aborts when the caller leaves without
        // the answer: the agent stops then, and there is nobody to tell.
        const route = (run: (req: any, res: any, gone: AbortSignal) => Promise<unknown>) =>
            (req: any, res: any, next: any) => {
                const gone = leftBefore(res);
                run(req, res, gone).catch((error) => (gone.aborted ? undefined : next(error)));
            };

        // POST /api/chat - Chat with an agent
        app.post(`${apiPrefix}/chat`, route(async (req, res, gone) => {
            const { agent, message, sessionId } = this._readChat(req.body);
            const deadline = this._deadline();
            const link = linkAbortSignal(gone, deadline);
            const response = await (await this._openSessions()).chat(agent, message, sessionId, link.signal).catch((error) => {
                throw this._timedOut(deadline) ?? error;
            }).finally(link.unlink);
            const result: ChatResponse = {
                response: String(response),
                agent_name: agent.name || 'unknown',
                session_id: req.body.session_id,
            };
            res.json(result);
        }));

        // POST /api/chat/stream - The same, as server-sent events
        app.post(`${apiPrefix}/chat/stream`, route(async (req, res) => {
            const chat = this._readChat(req.body);
            await toNodeHandler(async () => streamResponse((gone) => this._chatFrames(chat, gone)))(req, res);
        }));

        // GET /api/sessions/:id - What was said in a conversation
        app.get(`${apiPrefix}/sessions/:sessionId`, route(async (req, res) => {
            const agent = this._findAgent(req.query.agent_name);
            const messages = await (await this._openSessions()).history(agent, String(req.params.sessionId));
            if (!messages) throw new HttpError(404, `No session '${req.params.sessionId}'`);
            const limit = Math.min(Math.max(Number(req.query.limit) || 100, 1), 500);
            res.json({ session_id: req.params.sessionId, messages: messages.slice(-limit) });
        }));

        // GET /api/teams - List teams
        app.get(`${apiPrefix}/teams`, (req: any, res: any) => {
            res.json({
                teams: this.teams.map((team, i) => ({
                    name: team.name || `team_${i}`,
                    agents: team.agents?.length || 0,
                })),
            });
        });

        // GET /api/flows - List flows
        app.get(`${apiPrefix}/flows`, (req: any, res: any) => {
            res.json({
                flows: this.flows.map((flow, i) => ({
                    name: flow.name || `flow_${i}`,
                })),
            });
        });

        // POST /api/teams/:name/run and /api/flows/:name/run
        const find = <T extends { name?: string }>(kind: string, list: T[], name: string): T => {
            const found = list.find((item, i) => (item.name || `${kind.toLowerCase()}_${i}`) === name);
            if (!found) throw new HttpError(404, `${kind} '${name}' not found`);
            return found;
        };
        app.post(`${apiPrefix}/teams/:name/run`, route(async (req, res, gone) => {
            const team = find('Team', this.teams, req.params.name);
            const message = this._readMessage(req.body);
            let result = '';
            const { servedEvents } = await import('../agent/served-events');
            for await (const event of servedEvents(team as any, message, { signal: gone })) if (event.type === 'finish') result = event.text;
            res.json({ team: req.params.name, result, session_id: req.body.session_id });
        }));
        app.post(`${apiPrefix}/flows/:name/run`, route(async (req, res, gone) => {
            const flow = find('Flow', this.flows, req.params.name);
            // One caller's answer to a pause must not count for another one, who asks the same.
            const { session_id } = req.body ?? {};
            const own = { signal: gone, ...(session_id != null && (flow as { mayPause?: boolean }).mayPause && { variables: { session_id } }) };
            const run = await flow.run(this._readMessage(req.body), separateRun(own));
            const failed = !run?.paused && run?.output === undefined && run?.results?.find((step: any) => step.status === 'failed');
            if (failed) throw failed.error ?? new Error(`Step ${failed.stepName} failed`);
            const output = run && typeof run === 'object' && 'output' in run ? run.output : run;
            const result = typeof output === 'string' ? output : JSON.stringify(output) ?? '';
            res.json({ flow: req.params.name, result, ...(run?.paused && { paused: run.paused }), session_id: req.body.session_id });
        }));

        // The description of all of this, and a page that shows it.
        app.get(this.config.openapiUrl, route(async (req, res) => {
            const { describeApi, linkFrom } = await import('./openapi');
            res.json(describeApi(this.name, apiPrefix, Boolean(this.config.apiKey), linkFrom(req.path, '/')));
        }));
        app.get(this.config.docsUrl, route(async (req, res) => {
            const { docsPage, linkFrom } = await import('./openapi');
            res.type('html').send(docsPage(this.name, linkFrom(req.path, this.config.openapiUrl)));
        }));
    }

    private _readMessage(body: any): string {
        const message = body?.message;
        if (!message) throw new HttpError(400, 'Message is required');
        if (typeof message !== 'string') throw new HttpError(400, 'message must be a string');
        return message;
    }

    private _findAgent(name: unknown): Agent {
        if (!name) {
            if (this.agents.length === 0) throw new HttpError(400, 'No agents available');
            return this.agents[0];
        }
        const agent = this.agents.find(a => a.name === name);
        if (!agent) throw new HttpError(404, `Agent '${name}' not found`);
        return agent;
    }

    private _readChat(body: ChatRequest): { agent: Agent; message: string; sessionId?: string } {
        const message = this._readMessage(body);
        const { session_id } = body;
        const valid = session_id === undefined || session_id === null
            || typeof session_id === 'string' || typeof session_id === 'number';
        const sessionId = valid ? String(session_id ?? '') : '';
        if (!valid || sessionId.length > MAX_SESSION_ID_LENGTH) {
            throw new HttpError(400, `session_id must be a string of at most ${MAX_SESSION_ID_LENGTH} characters`);
        }
        return { agent: this._findAgent(body.agent_name), message, sessionId: sessionId || undefined };
    }

    /** A signal for the end of `config.timeout`. */
    private _deadline(): AbortSignal | undefined {
        return this._timeoutSeconds ? AbortSignal.timeout(this._timeoutSeconds * 1000) : undefined;
    }

    private _openSessions(): Promise<AgentSessions> {
        return (this._sessions ??= import('./agent-sessions').then((m) => new m.AgentSessions(this.config.maxSessions)));
    }

    private _timedOut(deadline: AbortSignal | undefined): HttpError | undefined {
        return deadline?.aborted ? new HttpError(504, `No answer within ${this._timeoutSeconds} seconds`) : undefined;
    }

    /** The events of one answer. A client that leaves, or the deadline, stops the agent. */
    private async *_chatFrames(
        { agent, message, sessionId }: { agent: Agent; message: string; sessionId?: string },
        gone: AbortSignal,
    ): AsyncGenerator<string, void> {
        const deadline = this._deadline();
        const link = linkAbortSignal(gone, deadline);
        try {
            let streamed = false;
            for await (const event of (await this._openSessions()).stream(agent, message, { sessionId, signal: link.signal })) {
                if (event.type === 'text') {
                    streamed = true;
                    yield sseEvent({ delta: event.delta });
                } else if (event.type === 'finish' && event.rest) {
                    yield sseEvent(streamed ? { delta: event.rest } : { response: event.rest });
                }
            }
            yield sseEvent({ done: true });
        } catch (error: any) {
            if (gone.aborted) return;
            const problem = this._timedOut(deadline) ?? error;
            console.error('Chat error:', redactError(problem));
            yield sseEvent({ error: errorText(problem) });
        } finally {
            link.unlink();
        }
    }

    /**
     * Get the Express application instance.
     * 
     * @returns The Express application instance for custom mounting or configuration
     */
    getApp(): any {
        if (!this._app) {
            this._app = this._createApp();
        }
        return this._app;
    }

    /**
     * Start the AgentOS server.
     * 
     * @param options - Server options
     * @returns Promise that resolves when server is listening
     */
    async serve(options: {
        host?: string;
        port?: number;
        reload?: boolean;
    } = {}): Promise<void> {
        const host = options.host || this.config.host;
        const port = options.port ?? this.config.port;
        // Re-check here: serve({ host }) can differ from the constructor's host.
        requireBindToken(host, this.config.apiKey, AGENTOS_BIND);

        if (options.reload ?? this.config.reload) {
            this._warn('AgentOS: `reload` is not supported. Run your script with `node --watch` instead.');
        }
        if (!this._app) this._express ??= await importExpress();
        const app = this.getApp();

        return new Promise((resolve, reject) => {
            try {
                this._server = app.listen(port, host, (error?: Error) => {
                    // Express 5 reports a port in use here, and not as an event.
                    if (error) return reject(error);
                    resolve();
                    if (['warn', 'error'].includes(this.config.logLevel)) return;
                    const port = this._server.address()?.port;
                    console.log(`🚀 AgentOS "${this.name}" running at http://${host}:${port}`);
                    console.log(`   Agents: ${this.agents.length}`);
                    console.log(`   Teams: ${this.teams.length}`);
                    console.log(`   Flows: ${this.flows.length}`);
                    console.log(`   API: http://${host}:${port}${this.config.apiPrefix}`);
                });

                this._server.on('error', (error: any) => {
                    reject(error);
                });
            } catch (error) {
                reject(error);
            }
        });
    }

    /**
     * Stop the AgentOS server.
     * 
     * @returns Promise that resolves when server is stopped
     */
    async stop(): Promise<void> {
        if (this._server) {
            return new Promise((resolve) => {
                this._server.close(() => {
                    this._server = null;
                    resolve();
                });
                // Answers under way may finish; connections that only wait must not hold up the stop.
                this._server.closeIdleConnections?.();
                // Nor may the others wait for a next request after their answer.
                this._server.keepAliveTimeout = 1;
            });
        }
    }
}

/**
 * AgentApp - Silent alias for AgentOS (backward compatibility)
 * @deprecated Use AgentOS instead
 */
export const AgentApp = AgentOS;

/**
 * AgentAppOptions - Silent alias for AgentOSOptions (backward compatibility)
 * @deprecated Use AgentOSOptions instead
 */
export type AgentAppOptions = AgentOSOptions;
