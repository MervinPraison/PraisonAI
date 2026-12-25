/**
 * MCP (Model Context Protocol) Integration
 * 
 * Provides client and server implementations for MCP,
 * enabling tool discovery and invocation across processes.
 * 
 * @example Using MCP Client
 * ```typescript
 * import { MCPClient } from 'praisonai';
 * 
 * const client = new MCPClient({ serverUrl: 'http://localhost:3000/mcp' });
 * await client.connect();
 * 
 * const tools = await client.listTools();
 * const result = await client.callTool('search', { query: 'AI' });
 * ```
 * 
 * @example Using MCP with Agent
 * ```typescript
 * import { Agent, MCPClient } from 'praisonai';
 * 
 * const mcp = new MCPClient({ serverUrl: 'http://localhost:3000/mcp' });
 * await mcp.connect();
 * 
 * const agent = new Agent({
 *   instructions: 'Use available tools',
 *   tools: await mcp.getToolsAsAISDK()
 * });
 * ```
 */

import { randomUUID } from '../utils/uuid';
import type { Client } from '@modelcontextprotocol/sdk/client/index.js';
import type { OAuthClientProvider as SDKOAuthClientProvider } from '@modelcontextprotocol/sdk/client/auth.js';
import type { Request } from '@modelcontextprotocol/sdk/types.js';
import { connectTimeout, createTransport, defaultConnectTimeout, isLostSession, type MCPTarget, type OAuthClientProvider } from './connect';
import type { MCPOAuthOptions } from './oauth';
import { toolCallOutput } from './result';
import { listAllTools, markMcpTool, moreTimeOnProgress } from '../utils/mcp-pagination';
import { timerDelay } from '../utils/timers';
import { optionalImport } from '../utils/optional-import';
import { setHidden } from '../utils/hidden';

/**
 * MCP Transport types
 */
export type MCPTransportType = 'stdio' | 'http' | 'websocket' | 'sse';

/**
 * MCP Tool definition
 */
export interface MCPTool {
    name: string;
    description?: string;
    inputSchema?: Record<string, any>;
    annotations?: Record<string, any>;
}

/**
 * MCP Resource definition
 */
export interface MCPResource {
    uri: string;
    name: string;
    description?: string;
    mimeType?: string;
}

/**
 * MCP Prompt definition
 */
export interface MCPPrompt {
    name: string;
    description?: string;
    arguments?: Array<{
        name: string;
        description?: string;
        required?: boolean;
    }>;
}

/**
 * MCP Client configuration
 */
export interface MCPClientConfig {
    /** Address of the server, such as `https://example.com/mcp`. Without a path, `/mcp` (or `/sse`) is tried first */
    serverUrl?: string;
    /** Transport type (default: 'stdio' for a command, 'sse' for an address that ends in `/sse`, otherwise 'http') */
    transport?: MCPTransportType;
    /** Command for stdio transport */
    command?: string;
    /** Arguments for stdio transport */
    args?: string[];
    /** Variables for a local server, besides basics such as PATH and HOME */
    env?: Record<string, string>;
    /** The folder a local server runs in */
    cwd?: string;
    /** Connection timeout in ms (default: 30000, or 180000 for npx and other programs that may download the server) */
    timeout?: number;
    /** Deadline for one request in ms (default: 60000, independently of connection timeout).
     * A server that reports progress gets more time. Increase this for long-running tools.
     */
    requestTimeout?: number;
    /** Enable verbose logging */
    verbose?: boolean;
    /** API key for authentication, sent as `Authorization: Bearer` */
    apiKey?: string;
    /** Extra headers for every request */
    headers?: Record<string, string>;
    /** Supplies the access token */
    authProvider?: OAuthClientProvider | SDKOAuthClientProvider;
    /** `true` signs in with the browser when the server asks for it, and keeps the login */
    oauth?: boolean | MCPOAuthOptions;
}

/**
 * MCP Tool call result
 */
export interface MCPToolResult {
    content: Array<{
        type: 'text' | 'image' | 'resource';
        text?: string;
        mimeType?: string;
        data?: string;
        uri?: string;
    }>;
    isError?: boolean;
}

/**
 * MCP Session state
 */
export interface MCPSession {
    id: string;
    connected: boolean;
    serverInfo?: {
        name: string;
        version: string;
        capabilities?: Record<string, any>;
    };
    tools: MCPTool[];
    resources: MCPResource[];
    prompts: MCPPrompt[];
}

/**
 * MCP Client - Connect to MCP servers
 */
export class MCPClient {
    readonly id: string;
    private config!: MCPClientConfig & Required<Pick<MCPClientConfig, 'transport' | 'timeout' | 'requestTimeout'>>;
    private session: MCPSession;
    private transport!: any;
    private connecting?: Promise<void>;
    private disconnectGeneration = 0;
    /** Requests for the list of tools, by number: the last one sent, and the one shown. */
    private toolLists = { asked: 0, shown: 0 };

    constructor(config: MCPClientConfig = {}) {
        this.id = randomUUID();
        const local = Boolean(config.command) && !config.serverUrl;
        const settings = {
            ...config,
            transport: config.transport ?? (local ? 'stdio' : /\/sse$/.test(config.serverUrl ?? '') ? 'sse' : 'http'),
            timeout: timerDelay(config.timeout ?? (defaultConnectTimeout(config.command) > 60000 ? 180000 : 30000)),
            requestTimeout: timerDelay(config.requestTimeout ?? 60000),
        };
        setHidden(this, { config: settings, transport: null });

        this.session = {
            id: this.id,
            connected: false,
            tools: [],
            resources: [],
            prompts: [],
        };
    }

    /**
     * Connect to the MCP server
     */
    async connect(): Promise<void> {
        if (this.session.connected) return;
        if (!this.connecting) {
            const attempt = this.openConnection().finally(() => {
                if (this.connecting === attempt) this.connecting = undefined;
            });
            this.connecting = attempt;
        }
        return this.connecting;
    }

    private async openConnection(): Promise<void> {
        const generation = this.disconnectGeneration;

        if (this.config.verbose) {
            console.log(`[MCP] Connecting via ${this.config.transport}...`);
        }

        try {
            switch (this.config.transport) {
                case 'stdio':
                case 'http':
                case 'sse':
                    await this.connectSdk(generation);
                    break;
                case 'websocket':
                    await this.connectWebSocket(generation);
                    break;
                default:
                    throw new Error(`Unsupported transport: ${this.config.transport}`);
            }

            const transport = this.transport;
            if (!transport || generation !== this.disconnectGeneration) {
                throw new Error('MCP connection disconnected during initialization');
            }

            // Its own client negotiates and sends notifications/initialized.
            const client: Client | undefined = transport.client;
            const [serverInfo, , resources, prompts] = [
                client ? serverInfoOf(client) : await this.initialize(transport),
                ...await Promise.all([
                    this.refreshTools(),
                    client?.getServerCapabilities()?.resources ? client.listResources().then(r => r.resources, () => []) : [],
                    client?.getServerCapabilities()?.prompts ? client.listPrompts().then(p => p.prompts, () => []) : [],
                ]),
            ] as const;
            if (generation !== this.disconnectGeneration || this.transport !== transport) {
                throw new Error('MCP connection disconnected during initialization');
            }
            if (client && !client.transport) {
                throw new Error(`MCP ${transport.type} connection closed during initialization`);
            }
            this.session.serverInfo = serverInfo;
            this.session.resources = resources as MCPResource[];
            this.session.prompts = prompts as MCPPrompt[];
            this.session.connected = true;

            if (this.config.verbose) {
                console.log(`[MCP] Connected to ${this.session.serverInfo?.name ?? 'server'}`);
            }
        } catch (error) {
            if (generation !== this.disconnectGeneration) {
                throw new Error('MCP connection disconnected during initialization');
            }
            if (this.transport) await this.disconnect();
            throw error;
        }
    }

    /**
     * Connect with the official SDK: a local process, streamable HTTP or SSE
     */
    private async connectSdk(generation: number): Promise<void> {
        const targets = this.targets();
        for (const [i, target] of targets.entries()) {
            try {
                return await this.connectTo(target, generation);
            } catch (error) {
                const missing = [404, 405].includes((error as { code?: number }).code ?? 0);
                if (!missing || i === targets.length - 1 || generation !== this.disconnectGeneration) throw error;
            }
        }
    }

    /** Where the server may be, most likely first. Earlier versions added `/mcp` to every address. */
    private targets(): MCPTarget[] {
        const { transport, serverUrl, command, args, env, cwd, apiKey, headers, authProvider, oauth } = this.config;
        if (transport === 'stdio') return [{ type: 'stdio', command, args, env, cwd }];
        if (!serverUrl) throw new Error(`Server URL is required for ${transport === 'sse' ? 'SSE' : 'HTTP'} transport`);
        const at = (type: 'http' | 'sse', path = ''): MCPTarget => {
            const url = new URL(serverUrl);
            if (path) url.pathname = url.pathname.replace(/\/$/, '') + path;
            return {
                type, url: path ? url.href : serverUrl, authProvider, oauth,
                headers: { ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}), ...headers },
            };
        };
        const { pathname } = new URL(serverUrl);
        const http = pathname === '/' ? [at('http', '/mcp'), at('http')]
            : pathname.endsWith('/mcp') ? [at('http')] : [at('http'), at('http', '/mcp')];
        return transport === 'sse' ? [at('sse', pathname === '/' ? '/sse' : ''), ...http] : http;
    }

    private async connectTo(target: MCPTarget, generation: number): Promise<void> {
        const [{ Client }, { ResultSchema, ToolListChangedNotificationSchema }, transport] = await Promise.all([
            import('@modelcontextprotocol/sdk/client/index.js'),
            import('@modelcontextprotocol/sdk/types.js'),
            createTransport(target),
        ]);
        if (generation !== this.disconnectGeneration) {
            throw new Error('MCP connection disconnected during initialization');
        }
        const client = new Client<Request>({ name: 'praisonai-ts', version: '1.0.0' });
        // Publish before awaiting the handshake so disconnect() can close the child.
        this.transport = {
            type: target.type,
            client,
            send: (method: string, params?: any, signal?: AbortSignal) => client.request(
                { method, params }, ResultSchema,
                { timeout: this.config.requestTimeout, signal, ...moreTimeOnProgress },
            ),
            close: () => client.close(),
        };
        client.onclose = () => {
            if (this.transport?.client === client) this.session.connected = false;
        };
        client.setNotificationHandler(ToolListChangedNotificationSchema, () => this.refreshTools());
        try {
            await client.connect(transport, { timeout: connectTimeout(transport, this.config.timeout) });
        } catch (error) {
            await transport.close();
            if (this.transport?.client === client) this.transport = null;
            if (generation !== this.disconnectGeneration) {
                throw new Error('MCP connection disconnected during initialization');
            }
            throw error;
        }
    }

    /**
     * Connect via WebSocket
     */
    private async connectWebSocket(generation: number): Promise<void> {
        if (!this.config.serverUrl) {
            throw new Error('Server URL is required for WebSocket transport');
        }

        // @ts-ignore - optional dependency
        const wsModule: any = await optionalImport('ws', () => import('ws'), { neededBy: 'The MCP WebSocket transport' });
        if (generation !== this.disconnectGeneration) {
            throw new Error('MCP connection disconnected during initialization');
        }
        const WebSocket = wsModule.default;

        const ws = new WebSocket(this.config.serverUrl);

        const pendingRequests = new Map<string, { resolve: Function; reject: Function }>();
        const rejectPending = () => {
            const error = new Error('WebSocket connection closed');
            for (const { reject } of pendingRequests.values()) reject(error);
            pendingRequests.clear();
        };

        ws.on('message', (data: Buffer | string) => {
            const message = JSON.parse(data.toString());
            const pending = pendingRequests.get(message.id);
            if (pending) {
                if (message.error) {
                    pending.reject(new Error(message.error.message));
                } else {
                    pending.resolve(message.result);
                }
                pendingRequests.delete(message.id);
            }
        });

        this.transport = {
            type: 'websocket',
            ws,
            close: () => {
                rejectPending();
                ws.close();
            },
            send: (method: string, params?: any) => new Promise((resolve, reject) => {
                const id = randomUUID();
                pendingRequests.set(id, { resolve, reject });
                ws.send(JSON.stringify({
                    jsonrpc: '2.0',
                    id,
                    method,
                    params: params ?? {},
                }));
            }),
        };
        await new Promise<void>((resolve, reject) => {
            ws.once('open', resolve);
            ws.on('error', reject);
            ws.on('close', () => {
                rejectPending();
                if (this.transport?.ws === ws) {
                    this.transport = null;
                    this.session.connected = false;
                }
                reject(new Error('WebSocket connection closed'));
            });
        });
    }

    /**
     * Initialize MCP session
     */
    private async initialize(transport: MCPClient['transport']): Promise<MCPSession['serverInfo']> {
        // Initialize protocol
        const initResult = await this.rpc('initialize', {
            protocolVersion: '2024-11-05',
            capabilities: {
                tools: {},
                resources: {},
                prompts: {},
            },
            clientInfo: {
                name: 'praisonai-ts',
                version: '1.0.0',
            },
        }, transport);

        // Notify initialized
        await this.rpc('notifications/initialized', {}, transport);
        return initResult.serverInfo;
    }

    /**
     * Send RPC request
     */
    private async rpc(method: string, params?: any, transport = this.transport, signal?: AbortSignal): Promise<any> {
        if (!transport) {
            throw new Error('Not connected');
        }

        return transport.send(method, params, signal);
    }

    /** Send a request on the open connection, or on a new one when the server has forgotten the session. */
    private async ask(method: string, params: any, signal?: AbortSignal): Promise<any> {
        if (!this.session.connected) await this.connect();
        const transport = this.transport;
        try {
            return await this.rpc(method, params, transport, signal);
        } catch (error) {
            if (!isLostSession(error)) throw error;
            if (this.transport === transport) await this.disconnect();
            await this.connect();
            return this.rpc(method, params, undefined, signal);
        }
    }

    private async discoverTools(transport: MCPClient['transport'], throwOnError = false): Promise<MCPTool[]> {
        const page = await this.rpc('tools/list', {}, transport).catch(async error => {
            if (throwOnError) {
                const { ErrorCode } = await import('@modelcontextprotocol/sdk/types.js');
                if (error?.code !== ErrorCode.MethodNotFound) throw error;
            }
            // A server without tools may still provide resources or prompts.
            return { tools: [] };
        });
        return listAllTools<MCPTool>(page, cursor => this.rpc('tools/list', { cursor }, transport));
    }

    /**
     * Load the list of tools again. Done by itself when the server says that it changed;
     * tools that an agent was given stay as they are.
     */
    async refreshTools(): Promise<void> {
        const transport = this.transport;
        const asked = ++this.toolLists.asked;
        const tools = await this.discoverTools(transport, Boolean(transport?.client));
        // The server may say that its tools changed while an earlier list is on its way.
        if (this.transport !== transport || asked < this.toolLists.shown) return;
        this.toolLists.shown = asked;
        this.session.tools = tools;
    }

    /**
     * List available tools
     */
    async listTools(): Promise<MCPTool[]> {
        if (!this.session.connected) {
            await this.connect();
        }
        return this.session.tools;
    }

    /**
     * Call a tool
     */
    async callTool(name: string, args?: Record<string, any>, options?: { signal?: AbortSignal }): Promise<MCPToolResult> {
        return this.ask('tools/call', {
            name,
            arguments: args ?? {},
        }, options?.signal);
    }

    /** Read a resource; `getSession().resources` lists what the server has */
    async readResource(uri: string): Promise<{ contents: Array<{ uri: string; mimeType?: string; text?: string; blob?: string }> }> {
        return this.ask('resources/read', { uri });
    }

    /** Get a prompt; `getSession().prompts` lists what the server has */
    async getPrompt(name: string, args?: Record<string, string>): Promise<{ description?: string; messages: any[] }> {
        return this.ask('prompts/get', { name, arguments: args ?? {} });
    }

    /**
     * Get tools formatted for AI SDK
     */
    async getToolsAsAISDK(): Promise<any[]> {
        const tools = await this.listTools();

        return tools.map(tool => markMcpTool({
            type: 'function',
            function: {
                name: tool.name,
                description: tool.description ?? `Call ${tool.name}`,
                parameters: tool.inputSchema ?? { type: 'object', properties: {} },
            },
            execute: async (args: any, context?: { signal?: AbortSignal }) => {
                const output = toolCallOutput(tool.name, await this.callTool(tool.name, args, { signal: context?.signal }));
                return typeof output === 'string' ? output : JSON.stringify(output);
            },
        }));
    }

    /**
     * Disconnect from server
     */
    async disconnect(): Promise<void> {
        this.disconnectGeneration++;
        this.connecting = undefined;
        const transport = this.transport;
        this.transport = null;
        this.session.connected = false;
        await transport?.close();
    }

    /**
     * Get session info
     */
    getSession(): MCPSession {
        return { ...this.session };
    }

    /**
     * Check if connected
     */
    isConnected(): boolean {
        return this.session.connected;
    }
}

function serverInfoOf(client: Client): MCPSession['serverInfo'] {
    const info = client.getServerVersion();
    return info && { ...info, capabilities: client.getServerCapabilities() };
}

/**
 * Factory function to create MCPClient
 */
export function createMCPClient(config?: MCPClientConfig): MCPClient {
    return new MCPClient(config);
}

/**
 * Connect to an MCP server and return tools
 */
export async function getMCPTools(config: MCPClientConfig): Promise<{ client: MCPClient; tools: any[] }> {
    const client = new MCPClient(config);
    await client.connect();
    const tools = await client.getToolsAsAISDK();
    return { client, tools };
}

// Default export
export default MCPClient;

// Browser sign-in, for servers that use OAuth. The rest of './oauth' is loaded when a server asks for it.
export { finishMCPAuth } from './connect';
export type { MCPOAuthOptions, InteractiveAuthRequired } from './oauth';

// Re-export MCP Server
export {
    MCPServer, createMCPServer, serveAgents,
    type ServeAgentsOptions, type MCPToolContext, type MCPServerTool, type MCPResource as MCPServerResource,
    type MCPPrompt as MCPServerPrompt, type MCPServerConfig
} from './server';

// Re-export MCP Session (aliased to avoid conflict with MCPSession interface)
export {
    MCPSession as MCPSessionManager,
    createMCPSession,
    SessionManager as MCPClientSessionManager,
    createSessionManager,
    type MCPSessionConfig,
    type SessionState,
    type SessionContext,
    type SessionEvent
} from './session';

// Re-export MCP Security
export {
    MCPSecurity, createMCPSecurity,
    createApiKeyPolicy, createRateLimitPolicy,
    type SecurityPolicy, type SecurityResult, type SecurityContext,
    type RateLimitConfig, type AuthMethod, type SecurityPolicyType,
    type SecurityRequest, type MCPSecurityConfig, type ApiKeyPolicyOptions, type RateLimitPolicyOptions
} from './security';
