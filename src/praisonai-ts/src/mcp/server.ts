/**
 * MCP Server - Model Context Protocol Server Implementation
 * 
 * Offers tools, resources, prompts and agents to any MCP client, over HTTP or
 * as a local program (stdio).
 * 
 * @example The tools of an agent
 * ```typescript
 * import { MCPServer, Agent } from 'praisonai';
 * 
 * const agent = new Agent({ name: 'Helper', tools: [...] });
 * const server = new MCPServer({ agent });
 * 
 * await server.start({ port: 3000 }); // http://127.0.0.1:3000/mcp
 * ```
 *
 * @example Whole agents
 * ```typescript
 * import { serveAgents } from 'praisonai';
 *
 * await serveAgents([support, billing], { port: 7777 }); // ask_support, ask_billing, list_agents
 * ```
 */

import type { Server } from '@modelcontextprotocol/sdk/server/index.js';
import type { AddressInfo } from 'net';
import type { Agent } from '../agent/simple';
import type { ChatAgent } from '../os/agent-sessions';
import type { AgentTool, AgentTools } from '../tools/agent-tools';
import { randomUUID } from '../utils/uuid';
import { setHidden } from '../utils/hidden';
import { askTools, callTool, describeTool, publishedAgentTools, publishedTools } from './published-tools';
import type { MCPSecurity } from './security';
import type { HttpHost } from './server-http';

/** Default limit for one HTTP request body, the same 10 MB as Python's recipe server. */
const DEFAULT_MAX_BODY_BYTES = 10 * 1024 * 1024;

/** Newest first. The same list as in the official SDK. */
const PROTOCOL_VERSIONS = ['2025-11-25', '2025-06-18', '2025-03-26', '2024-11-05', '2024-10-07'];

/** What the function behind a tool gets besides the arguments. */
export interface MCPToolContext {
    /** Aborted when the client cancels the call or goes away */
    signal?: AbortSignal;
    /** The client's MCP session, if it has one */
    sessionId?: string;
    /** Tell the client how far the call is. Does nothing when the client did not ask for it. */
    reportProgress(progress: number, total?: number, message?: string): Promise<void>;
}

/**
 * MCP Tool definition
 */
export interface MCPServerTool {
    name: string;
    title?: string;
    description: string;
    inputSchema: {
        type: 'object';
        properties: Record<string, any>;
        required?: string[];
        [keyword: string]: unknown;
    };
    /** With this, an object that the handler returns is also sent as structured content */
    outputSchema?: Record<string, unknown>;
    /** Hints for the client, such as `{ readOnlyHint: true }` */
    annotations?: Record<string, unknown>;
    /** @internal The handler checks its own arguments. */
    checksArguments?: boolean;
    /** Returns text, any JSON value, or a complete MCP result (`{ content: [...] }`). An error becomes a result with `isError`. */
    handler: (params: Record<string, any>, context?: MCPToolContext) => Promise<any>;
}

/**
 * MCP Resource definition
 */
export interface MCPResource {
    uri: string;
    name: string;
    description?: string;
    mimeType?: string;
    handler: () => Promise<{ contents: Array<{ uri: string; text?: string; blob?: string }> }>;
}

/**
 * MCP Prompt definition
 */
export interface MCPPrompt {
    name: string;
    description?: string;
    arguments?: Array<{ name: string; description?: string; required?: boolean }>;
    handler: (args: Record<string, string>) => Promise<{ messages: Array<{ role: string; content: any }> }>;
}

/**
 * MCP Server configuration
 */
export interface MCPServerConfig {
    /** Server name */
    name?: string;
    /** Server version */
    version?: string;
    /** Agent whose tools are offered. To offer the agent itself, use `agents`. */
    agent?: any;
    /** Agents to talk to: one `ask_<name>` tool for each, and `list_agents` */
    agents?: ChatAgent | ChatAgent[];
    /** Tools to offer: `{ name, description, inputSchema, handler }`, or anything that an Agent takes in `tools` */
    tools?: Array<MCPServerTool | AgentTool> | AgentTools;
    /** Resources to expose */
    resources?: MCPResource[];
    /** Prompts to expose */
    prompts?: MCPPrompt[];
    /** Enable stdio transport. `start()` uses it when there is no port. */
    stdio?: boolean;
    /** HTTP port that `start()` uses (null = disabled, 0 = any free port) */
    port?: number | null;
    /** Enable logging (to stderr) */
    logging?: boolean;
    /** Optional bearer token for HTTP transport (or set PRAISONAI_MCP_AUTH_TOKEN) */
    authToken?: string;
    /** Policies that every HTTP request must pass, such as API keys and rate limits. They do not apply to stdio. */
    security?: MCPSecurity;
    /** Web origins that may call the HTTP server from a browser, such as `https://app.example.com`. Default: this computer only. */
    allowedOrigins?: string[];
    /** Largest accepted HTTP request body in bytes (default: 10 MB); larger ones get a 413 */
    maxBodyBytes?: number;
    /** Seconds after which an HTTP session without open requests ends (default: 3600) */
    sessionTtl?: number;
    /** Most HTTP sessions at one time (default: 1000); further clients get a 503 */
    maxSessions?: number;
}

/**
 * MCP Request
 */
interface MCPRequest {
    jsonrpc: '2.0';
    id?: string | number;
    method: string;
    params?: Record<string, any>;
}

/**
 * MCP Response
 */
interface MCPResponse {
    jsonrpc: '2.0';
    id?: string | number;
    result?: any;
    error?: { code: number; message: string; data?: any };
}

/**
 * MCP Server - Expose tools via Model Context Protocol
 */
export class MCPServer {
    readonly id: string;
    private name: string;
    private version: string;
    private tools: Map<string, MCPServerTool>;
    private resources: Map<string, MCPResource>;
    private prompts: Map<string, MCPPrompt>;
    private logging: boolean;
    private authToken!: string | undefined;
    private maxBodyBytes: number;
    private httpServer: import('http').Server | null = null;
    // Not enumerable: the options, the agent and everything that is connected.
    private config!: MCPServerConfig;
    private agentTools!: Promise<void> | undefined;
    private http!: HttpHost | undefined;
    private stdio!: { close(): Promise<void> } | undefined;
    private starting!: Map<string, Promise<void>>;
    private protocols!: Set<Server>;

    constructor(config: MCPServerConfig = {}) {
        this.id = randomUUID();
        this.name = config.name ?? 'praisonai-mcp-server';
        this.version = config.version ?? '1.0.0';
        this.tools = new Map();
        this.resources = new Map();
        this.prompts = new Map();
        this.logging = config.logging ?? false;
        setHidden(this, {
            authToken: config.authToken ?? process.env.PRAISONAI_MCP_AUTH_TOKEN ?? undefined,
            config, agentTools: undefined, http: undefined, stdio: undefined, starting: new Map(), protocols: new Set(),
        });
        this.maxBodyBytes = config.maxBodyBytes ?? DEFAULT_MAX_BODY_BYTES;

        for (const tool of publishedTools(config.tools ?? [])) this.registerTool(tool);
        for (const resource of config.resources ?? []) this.registerResource(resource);
        for (const prompt of config.prompts ?? []) this.registerPrompt(prompt);
        if (config.agents) this.registerAgents(config.agents);
        if (config.agent) this.registerAgentTools(config.agent);
    }

    /**
     * Register a tool: `{ name, description, inputSchema, handler }`, or anything that an
     * Agent takes in `tools`. Connected clients are told.
     */
    registerTool(tool: MCPServerTool | AgentTool): void {
        for (const published of publishedTools([tool])) {
            this.tools.set(published.name, published);
            this.log(`Registered tool: ${published.name}`);
        }
        this.announce(protocol => protocol.sendToolListChanged());
    }

    /** The same as `registerTool()`. */
    addTool(tool: MCPServerTool | AgentTool): void {
        this.registerTool(tool);
    }

    /** Offer agents to talk to: one `ask_<name>` tool for each, and `list_agents`. */
    registerAgents(agents: ChatAgent | ChatAgent[]): void {
        for (const tool of askTools(Array.isArray(agents) ? agents : [agents])) this.registerTool(tool);
    }

    /**
     * Register a resource
     */
    registerResource(resource: MCPResource): void {
        this.resources.set(resource.uri, resource);
        this.announce(protocol => protocol.sendResourceListChanged());
    }

    /**
     * Register a prompt
     */
    registerPrompt(prompt: MCPPrompt): void {
        this.prompts.set(prompt.name, prompt);
        this.announce(protocol => protocol.sendPromptListChanged());
    }

    /** Offer the tools that the agent has now; `loadAgentTools()` adds those it loads later. */
    private registerAgentTools(agent: any): void {
        for (const tool of publishedAgentTools(agent)) {
            if (!this.tools.has(tool.name)) this.registerTool(tool);
        }
    }

    /** An agent loads its `toolsets` and web tools when they are first needed. */
    private loadAgentTools(): Promise<void> {
        const agent = this.config.agent as Agent | undefined;
        if (typeof agent?.['loadConfiguredTools'] !== 'function') return Promise.resolve();
        return (this.agentTools ??= (async () => {
            try {
                await agent['loadConfiguredTools']();
                this.registerAgentTools(agent);
            } catch (error) {
                this.agentTools = undefined;
                throw error;
            }
        })());
    }

    private announce(send: (protocol: Server) => Promise<void>): void {
        for (const protocol of this.protocols) {
            // A client that has just gone, or that was told of no such list, needs no news.
            void (async () => send(protocol))().catch(() => undefined);
        }
    }

    private log(message: string): void {
        // stdout belongs to the protocol when the server runs over stdio.
        if (this.logging) console.error(`[MCPServer] ${message}`);
    }

    /**
     * Handle one MCP request
     */
    async handleRequest(request: MCPRequest, context: Partial<MCPToolContext> = {}): Promise<MCPResponse> {
        const { method, params, id } = request;
        try {
            const result = method === 'initialize' ? await this.handleInitialize(params) : await this.dispatch(method, params, context);
            return { jsonrpc: '2.0', id, result };
        } catch (error: any) {
            return {
                jsonrpc: '2.0',
                id,
                error: {
                    code: Number.isSafeInteger(error?.code) ? error.code : -32000,
                    message: error?.message ?? 'Unknown error',
                    ...(error?.data === undefined ? {} : { data: error.data }),
                },
            };
        }
    }

    /** Every request but `initialize`, for all transports. */
    private async dispatch(method: string, params: any, context: Partial<MCPToolContext>): Promise<any> {
        switch (method) {
            case 'initialized':
            case 'ping':
                return {};
            case 'tools/list':
                await this.loadAgentTools();
                return { tools: [...this.tools.values()].map(describeTool) };
            case 'tools/call':
                return this.handleToolCall(params, context);
            case 'resources/list':
                return {
                    resources: [...this.resources.values()]
                        .map(({ uri, name, description, mimeType }) => ({ uri, name, description, mimeType })),
                };
            case 'resources/templates/list':
                return { resourceTemplates: [] };
            case 'resources/read':
                return find(this.resources, params?.uri, 'Resource').handler();
            case 'prompts/list':
                return {
                    prompts: [...this.prompts.values()]
                        .map(({ name, description, arguments: args }) => ({ name, description, arguments: args })),
                };
            case 'prompts/get':
                return find(this.prompts, params?.name, 'Prompt').handler(params?.arguments ?? {});
            default:
                if (method?.startsWith?.('notifications/')) return {};
                throw { code: -32601, message: `Method not found: ${method}` };
        }
    }

    private capabilities(listChanged: boolean): Record<string, object | undefined> {
        return {
            tools: { listChanged },
            resources: this.resources.size > 0 ? { subscribe: false, listChanged } : undefined,
            prompts: this.prompts.size > 0 ? { listChanged } : undefined,
        };
    }

    /** For a client without a session; the official SDK answers the others. */
    private async handleInitialize(params?: any): Promise<any> {
        const asked = params?.protocolVersion;
        return {
            protocolVersion: PROTOCOL_VERSIONS.includes(asked) ? asked : PROTOCOL_VERSIONS[0],
            capabilities: this.capabilities(false),
            serverInfo: { name: this.name, version: this.version },
        };
    }

    private async handleToolCall(params: any, context: Partial<MCPToolContext>): Promise<any> {
        const { name, arguments: args } = params ?? {};
        if (!this.tools.has(name)) await this.loadAgentTools();
        const tool = find(this.tools, name, 'Tool');
        this.log(`Calling tool: ${name}`);
        return callTool(tool, args ?? {}, { reportProgress: async () => undefined, ...context });
    }

    /** The official SDK's side of one client's session, answered by this server. Not connected yet. */
    private async createSession(onClose: () => void): Promise<Server> {
        const { Server: Protocol } = await import('@modelcontextprotocol/sdk/server/index.js');
        const protocol = new Protocol(
            { name: this.name, version: this.version },
            { capabilities: this.capabilities(true) as object },
        );
        protocol.fallbackRequestHandler = async ({ method, params }, extra) => {
            const progressToken = extra._meta?.progressToken;
            return this.dispatch(method, params, {
                signal: extra.signal,
                sessionId: extra.sessionId,
                reportProgress: async (progress, total, message) => {
                    if (progressToken === undefined) return;
                    await extra.sendNotification({
                        method: 'notifications/progress', params: { progressToken, progress, total, message },
                    });
                },
            });
        };
        this.protocols.add(protocol);
        protocol.onclose = () => {
            this.protocols.delete(protocol);
            onClose();
        };
        return protocol;
    }

    /**
     * Start stdio transport: the client starts this program and talks to it over
     * stdin and stdout. Until `stop()`, anything else that is printed goes to stderr.
     */
    async startStdio(): Promise<void> {
        if (this.stdio) return;
        return this.startOnce('stdio', async () => {
            if (this.config.security) console.error('[MCPServer] `security` applies to HTTP requests only, not to stdio.');
            const { startStdioHost } = await import('./server-stdio');
            this.stdio = await startStdioHost(async (onClose) => this.createSession(() => {
                this.stdio = undefined;
                onClose();
            }));
            this.log('Serving over stdio');
        });
    }

    /**
     * Start HTTP transport: streamable HTTP at `/mcp`, and the older SSE at `/sse`
     */
    async startHttp(port: number, host: string = '127.0.0.1'): Promise<void> {
        if (this.http) return;
        return this.startOnce('http', async () => {
            const { startHttpHost } = await import('./server-http');
            this.http = await startHttpHost({
                port,
                host,
                name: this.name,
                authToken: this.authToken,
                security: this.config.security,
                allowedOrigins: this.config.allowedOrigins,
                maxBodyBytes: this.maxBodyBytes,
                maxSessions: this.config.maxSessions ?? 1000,
                sessionTtl: this.config.sessionTtl ?? 3600,
                createSession: (onClose) => this.createSession(onClose),
                answer: (request, signal) => this.handleRequest(request, { signal }),
            });
            setHidden(this, { httpServer: this.http.server });
            this.log(`Serving at ${this.url}`);
        });
    }

    /** Callers that start the same transport at the same time wait for one start. */
    private startOnce(transport: string, start: () => Promise<void>): Promise<void> {
        let starting = this.starting.get(transport);
        if (!starting) {
            starting = start().finally(() => this.starting.delete(transport));
            this.starting.set(transport, starting);
        }
        return starting;
    }

    /** The address for MCP clients while the HTTP server runs, such as `http://127.0.0.1:3000/mcp`. */
    get url(): string | undefined {
        const address = this.httpServer?.address() as AddressInfo | null | undefined;
        if (!address) return undefined;
        const host = address.family === 'IPv6' ? `[${address.address}]` : address.address;
        return `http://${host}:${address.port}/mcp`;
    }

    /**
     * Start server, with the given transports or else those of the constructor.
     * Without a port in either place the server uses stdio, as in Python.
     */
    async start(options: { port?: number | null; host?: string; stdio?: boolean } = {}): Promise<void> {
        const asked = options.port != null || options.stdio ? options : this.config;
        const stdio = options.stdio ?? asked.stdio ?? asked.port == null;
        if (asked.port == null && !stdio) throw new Error('MCPServer.start() needs a `port`, or `stdio: true`.');
        if (asked.port != null) await this.startHttp(asked.port, options.host);
        if (stdio) await this.startStdio();
    }

    /**
     * Stop server and end all sessions
     */
    async stop(): Promise<void> {
        const { http, stdio } = this;
        this.http = undefined;
        this.stdio = undefined;
        await Promise.all([http?.close(), stdio?.close()]);
        this.httpServer = null;
    }

    /**
     * Check if running
     */
    isRunning(): boolean {
        return Boolean(this.http || this.stdio);
    }

    /**
     * Get server info
     */
    getInfo(): { name: string; version: string; tools: number; resources: number; prompts: number } {
        return {
            name: this.name,
            version: this.version,
            tools: this.tools.size,
            resources: this.resources.size,
            prompts: this.prompts.size,
        };
    }
}

function find<T>(items: Map<string, T>, key: string, kind: string): T {
    const item = items.get(key);
    if (!item) throw { code: -32602, message: `${kind} not found: ${key}` };
    return item;
}

/**
 * Create an MCP server
 */
export function createMCPServer(config?: MCPServerConfig): MCPServer {
    return new MCPServer(config);
}

export interface ServeAgentsOptions extends Omit<MCPServerConfig, 'agent' | 'agents' | 'port' | 'stdio'> {
    /** Address to listen on (default: 127.0.0.1). Any other needs `authToken`. */
    host?: string;
    /** Port (default: 7777) */
    port?: number;
    /** `'http-stream'` (default), or `'stdio'` for a program that the client starts */
    transport?: 'http-stream' | 'stdio';
}

/**
 * Offer agents to any MCP client (Python `serve_agents`): one `ask_<name>` tool
 * for each, which keeps a conversation per `session_id`, and `list_agents`.
 * Resolves once the server runs; `stop()` on the result ends it.
 */
export async function serveAgents(agents: ChatAgent | ChatAgent[], options: ServeAgentsOptions = {}): Promise<MCPServer> {
    const { host, port = 7777, transport = 'http-stream', name = 'praisonai-agents', ...config } = options;
    if (transport !== 'http-stream' && transport !== 'stdio') {
        throw new Error(`Unknown transport '${transport}'; expected 'http-stream' or 'stdio'.`);
    }
    const server = new MCPServer({ ...config, name, agents });
    await (transport === 'stdio' ? server.startStdio() : server.startHttp(port, host));
    return server;
}

// Default export
export default MCPServer;
