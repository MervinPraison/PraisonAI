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
 * const client = new MCPClient({ serverUrl: 'http://localhost:3000' });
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
 * const mcp = new MCPClient({ serverUrl: 'http://localhost:3000' });
 * await mcp.connect();
 * 
 * const agent = new Agent({
 *   instructions: 'Use available tools',
 *   tools: await mcp.getToolsAsAISDK()
 * });
 * ```
 */

import { randomUUID } from '../utils/uuid';
import type { Request } from '@modelcontextprotocol/sdk/types.js';
import { listAllTools } from '../utils/mcp-pagination';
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
    /** Server URL or command for stdio */
    serverUrl?: string;
    /** Transport type (default: 'http') */
    transport?: MCPTransportType;
    /** Command for stdio transport */
    command?: string;
    /** Arguments for stdio transport */
    args?: string[];
    /** Environment variables */
    env?: Record<string, string>;
    /** Connection timeout in ms */
    timeout?: number;
    /** Stdio RPC deadline in ms (default: 60000, independently of connection timeout).
     * Increase this for long-running tools; the MCP SDK does not support an unbounded deadline.
     */
    requestTimeout?: number;
    /** Enable verbose logging */
    verbose?: boolean;
    /** API key for authentication */
    apiKey?: string;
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
    private config: Required<MCPClientConfig>;
    private session: MCPSession;
    private transport: any = null;
    private connecting?: Promise<void>;
    private disconnectGeneration = 0;

    constructor(config: MCPClientConfig = {}) {
        this.id = randomUUID();
        this.config = {
            serverUrl: config.serverUrl ?? '',
            transport: config.transport ?? 'http',
            command: config.command ?? '',
            args: config.args ?? [],
            env: config.env ?? {},
            timeout: timerDelay(config.timeout ?? 30000),
            requestTimeout: timerDelay(config.requestTimeout ?? 60000),
            verbose: config.verbose ?? false,
            apiKey: config.apiKey ?? '',
        };
        setHidden(this, { config: this.config });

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
                    await this.connectStdio(generation);
                    break;
                case 'http':
                case 'sse':
                    await this.connectHttp();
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

            const stdio = transport.type === 'stdio';
            // The SDK negotiates and sends notifications/initialized itself for stdio.
            const serverInfo = stdio ? transport.client.getServerVersion() : await this.initialize(transport);
            const tools = await this.discoverTools(transport, stdio);
            if (generation !== this.disconnectGeneration || this.transport !== transport) {
                throw new Error('MCP connection disconnected during initialization');
            }
            if (stdio && !transport.client.transport) {
                throw new Error('MCP stdio connection closed during initialization');
            }
            this.session.serverInfo = serverInfo;
            this.session.tools = tools;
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
     * Connect via stdio (spawn process)
     */
    private async connectStdio(generation: number): Promise<void> {
        if (!this.config.command) {
            throw new Error('Command is required for stdio transport');
        }

        const [{ Client }, { StdioClientTransport }, { ResultSchema }] = await Promise.all([
            import('@modelcontextprotocol/sdk/client/index.js'),
            import('@modelcontextprotocol/sdk/client/stdio.js'),
            import('@modelcontextprotocol/sdk/types.js'),
        ]);
        if (generation !== this.disconnectGeneration) {
            throw new Error('MCP connection disconnected during initialization');
        }
        const client = new Client<Request>({ name: 'praisonai-ts', version: '1.0.0' });
        const env: Record<string, string> = {};
        for (const [key, value] of Object.entries(process.env)) {
            if (value !== undefined) env[key] = value;
        }
        Object.assign(env, this.config.env);
        const stdio = new StdioClientTransport({
            command: this.config.command,
            args: this.config.args,
            env,
            stderr: 'inherit',
        });
        // Publish before awaiting the handshake so disconnect() can close the child.
        this.transport = {
            type: 'stdio',
            client,
            send: (method: string, params?: any) => client.request(
                { method, params }, ResultSchema, { timeout: this.config.requestTimeout }
            ),
            close: () => client.close(),
        };
        client.onclose = () => {
            if (this.transport?.client === client) this.session.connected = false;
        };
        try {
            await client.connect(stdio, { timeout: this.config.timeout });
        } catch (error) {
            await stdio.close();
            if (this.transport?.client === client) this.transport = null;
            if (generation !== this.disconnectGeneration) {
                throw new Error('MCP connection disconnected during initialization');
            }
            throw error;
        }
    }

    /**
     * Connect via HTTP
     */
    private async connectHttp(): Promise<void> {
        if (!this.config.serverUrl) {
            throw new Error('Server URL is required for HTTP transport');
        }

        const controller = new AbortController();
        this.transport = {
            type: 'http',
            baseUrl: this.config.serverUrl,
            close: () => controller.abort(),
            send: async (method: string, params?: any) => {
                const response = await fetch(`${this.config.serverUrl}/mcp`, {
                    method: 'POST',
                    signal: controller.signal,
                    headers: {
                        'Content-Type': 'application/json',
                        ...(this.config.apiKey ? { 'Authorization': `Bearer ${this.config.apiKey}` } : {}),
                    },
                    body: JSON.stringify({
                        jsonrpc: '2.0',
                        id: randomUUID(),
                        method,
                        params: params ?? {},
                    }),
                });

                const result = await response.json();
                if (result.error) {
                    throw new Error(result.error.message);
                }
                return result.result;
            },
        };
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
    private async rpc(method: string, params?: any, transport = this.transport): Promise<any> {
        if (!transport) {
            throw new Error('Not connected');
        }

        return transport.send(method, params);
    }

    private async discoverTools(transport: MCPClient['transport'], throwOnInitialTimeout = false): Promise<MCPTool[]> {
        const page = await this.rpc('tools/list', {}, transport).catch(async error => {
            if (throwOnInitialTimeout) {
                const { ErrorCode } = await import('@modelcontextprotocol/sdk/types.js');
                if (error?.code === ErrorCode.RequestTimeout) throw error;
            }
            // A server without tools may still provide resources or prompts.
            return { tools: [] };
        });
        return listAllTools<MCPTool>(page, cursor => this.rpc('tools/list', { cursor }, transport));
    }

    /**
     * Refresh tools list from server
     */
    async refreshTools(): Promise<void> {
        const transport = this.transport;
        const tools = await this.discoverTools(transport);
        if (this.transport === transport) this.session.tools = tools;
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
    async callTool(name: string, args?: Record<string, any>): Promise<MCPToolResult> {
        if (!this.session.connected) {
            await this.connect();
        }

        return this.rpc('tools/call', {
            name,
            arguments: args ?? {},
        });
    }

    /**
     * Get tools formatted for AI SDK
     */
    async getToolsAsAISDK(): Promise<any[]> {
        const tools = await this.listTools();

        return tools.map(tool => ({
            type: 'function',
            function: {
                name: tool.name,
                description: tool.description ?? `Call ${tool.name}`,
                parameters: tool.inputSchema ?? { type: 'object', properties: {} },
            },
            execute: async (args: any) => {
                const result = await this.callTool(tool.name, args);
                const textContent = result.content.find(c => c.type === 'text');
                return textContent?.text ?? JSON.stringify(result);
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

// Re-export MCP Server
export {
    MCPServer, createMCPServer,
    type MCPServerTool, type MCPResource as MCPServerResource,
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
    type RateLimitConfig, type AuthMethod, type SecurityPolicyType
} from './security';
