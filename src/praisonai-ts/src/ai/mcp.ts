/**
 * MCP (Model Context Protocol) - AI SDK Wrapper
 * 
 * Provides MCP client utilities for connecting to MCP servers and using their tools.
 */

import type { OAuthClientProvider as SDKOAuthClientProvider } from '@modelcontextprotocol/sdk/client/auth.js';
import { connectTimeout, createTransport, defaultConnectTimeout, type OAuthClientProvider } from '../mcp/connect';
import type { MCPOAuthOptions } from '../mcp/oauth';
import { connectWithin, createToolDiscoveryClient, markMcpTool, moreTimeOnProgress } from '../utils/mcp-pagination';

export interface MCPConfig {
  /** Transport configuration */
  transport: MCPTransportConfig;
  /** Client name */
  name?: string;
  /** Client version */
  version?: string;
  /** Called with errors that belong to no call, such as a stream that broke off */
  onUncaughtError?: (error: unknown) => void;
}

export type MCPTransportConfig =
  | { type: 'stdio'; command: string; args?: string[]; env?: Record<string, string>; cwd?: string }
  | ({ type: 'sse' } & RemoteServer)
  | ({ type: 'http' } & RemoteServer)
  | { type: 'websocket'; url: string; headers?: Record<string, string> };

interface RemoteServer {
  url: string;
  headers?: Record<string, string>;
  authProvider?: OAuthClientProvider | SDKOAuthClientProvider;
  /** `true` signs in with the browser when the server asks for it, and keeps the login. */
  oauth?: boolean | MCPOAuthOptions;
}

export type { OAuthClientProvider } from '../mcp/connect';

export interface MCPClient {
  /** Get tools from the MCP server */
  tools(): Promise<Record<string, MCPTool>>;
  /** List available resources */
  listResources(): Promise<MCPResource[]>;
  /** Read a resource */
  readResource(uri: string): Promise<MCPResourceContent>;
  /** List available prompts */
  listPrompts(): Promise<MCPPrompt[]>;
  /** Get a prompt */
  getPrompt(name: string, args?: Record<string, string>): Promise<MCPPromptResult>;
  /** Close the connection */
  close(): Promise<void>;
}

export interface MCPTool {
  /** Tool name */
  name: string;
  /** Tool description */
  description?: string;
  /** Input schema */
  inputSchema: any;
  /** Execute the tool */
  execute: (args: any, options?: { abortSignal?: AbortSignal }) => Promise<any>;
}

export interface MCPResource {
  /** Resource URI */
  uri: string;
  /** Resource name */
  name: string;
  /** Resource description */
  description?: string;
  /** MIME type */
  mimeType?: string;
}

export interface MCPResourceContent {
  /** Content URI */
  uri: string;
  /** Content MIME type */
  mimeType?: string;
  /** Text content */
  text?: string;
  /** Binary content (base64) */
  blob?: string;
}

export interface MCPPrompt {
  /** Prompt name */
  name: string;
  /** Prompt description */
  description?: string;
  /** Arguments */
  arguments?: Array<{
    name: string;
    description?: string;
    required?: boolean;
  }>;
}

export interface MCPPromptResult {
  /** Prompt description */
  description?: string;
  /** Messages */
  messages: Array<{
    role: 'user' | 'assistant';
    content: { type: 'text'; text: string } | { type: 'image'; data: string; mimeType: string };
  }>;
}

// Connection pool for MCP clients
const clientPool = new Map<string, Promise<MCPClient>>();

/**
 * Create an MCP client.
 * 
 * @example Stdio transport (local server)
 * ```typescript
 * const client = await createMCP({
 *   transport: {
 *     type: 'stdio',
 *     command: 'npx',
 *     args: ['-y', '@modelcontextprotocol/server-filesystem', '/path/to/dir']
 *   }
 * });
 * 
 * const tools = await client.tools();
 * ```
 * 
 * @example SSE transport (remote server)
 * ```typescript
 * const client = await createMCP({
 *   transport: {
 *     type: 'sse',
 *     url: 'https://mcp-server.example.com/sse'
 *   }
 * });
 * ```
 */
export async function createMCP(config: MCPConfig): Promise<MCPClient> {
  // Previously this awaited `import('@ai-sdk/mcp')` -- a package that is not a
  // dependency, is not installed, and does not exist on npm (the `ai` package
  // exports no MCP symbol either). Every call therefore threw ERR_MODULE_NOT_FOUND
  // and landed in a `catch` that returned an empty client, so a caller pointed at
  // a broken server got `tools: {}` and no error, indistinguishable from a server
  // that genuinely offers nothing.
  //
  // `@modelcontextprotocol/sdk` is already a hard dependency of this package, so
  // the connection is made with that directly and connection failures propagate.
  return createNativeMCPClient(config);
}

/**
 * Native MCP client implementation, backed by `@modelcontextprotocol/sdk`.
 *
 * Connects for real. If the server cannot be reached -- a missing stdio binary,
 * an unreachable URL, a protocol handshake failure -- the underlying error is
 * thrown rather than being turned into an empty tool set.
 */
async function createNativeMCPClient(config: MCPConfig): Promise<MCPClient> {
  const { Client } = await import('@modelcontextprotocol/sdk/client/index.js');
  const transport = await createTransport(config.transport);

  const client = createToolDiscoveryClient(Client, {
    name: config.name ?? 'praisonai-ts-mcp',
    version: config.version ?? '1.0.0',
  });

  if (config.onUncaughtError) client.onerror = config.onUncaughtError;

  // No try/catch: a failure to connect is a real failure and must surface.
  const command = config.transport.type === 'stdio' ? config.transport.command : undefined;
  await connectWithin(client, transport, connectTimeout(transport, defaultConnectTimeout(command)));

  const wrapTool = (tool: any): MCPTool => markMcpTool({
    name: tool.name,
    description: tool.description,
    inputSchema: tool.inputSchema,
    execute: async (args: any, options) => client.callTool(
      { name: tool.name, arguments: args }, undefined, { signal: options?.abortSignal, ...moreTimeOnProgress },
    ),
  });

  return {
    tools: async () => {
      const { tools: list } = await client.listTools();
      const out: Record<string, MCPTool> = {};
      for (const tool of list ?? []) {
        out[tool.name] = wrapTool(tool);
      }
      return out;
    },
    listResources: async () => {
      const result = await client.listResources();
      return (result.resources ?? []) as MCPResource[];
    },
    readResource: async (uri: string) => {
      const result = await client.readResource({ uri });
      return (result.contents?.[0] ?? { uri }) as MCPResourceContent;
    },
    listPrompts: async () => {
      const result = await client.listPrompts();
      return (result.prompts ?? []) as MCPPrompt[];
    },
    getPrompt: async (name: string, args?: Record<string, string>) => {
      const result = await client.getPrompt({ name, arguments: args ?? {} });
      return result as unknown as MCPPromptResult;
    },
    close: async () => {
      await client.close();
    },
  };
}

/**
 * Get or create a pooled MCP client.
 * 
 * @example
 * ```typescript
 * const client = await getMCPClient('filesystem', {
 *   transport: { type: 'stdio', command: 'npx', args: ['-y', '@mcp/server-fs'] }
 * });
 * ```
 */
export async function getMCPClient(key: string, config: MCPConfig): Promise<MCPClient> {
  let client = clientPool.get(key);
  if (!client) {
    const opening = client = createMCP(config);
    clientPool.set(key, opening);
    // A connection that failed can be tried again.
    opening.catch(() => { if (clientPool.get(key) === opening) clientPool.delete(key); });
  }
  return client;
}

/**
 * Close and remove a pooled MCP client.
 */
export async function closeMCPClient(key: string): Promise<void> {
  const client = clientPool.get(key);
  clientPool.delete(key);
  await (await client?.catch(() => undefined))?.close();
}

/**
 * Close all pooled MCP clients.
 */
export async function closeAllMCPClients(): Promise<void> {
  await Promise.all([...clientPool.keys()].map(closeMCPClient));
}

/**
 * Convert MCP tools to AI SDK tool format.
 * 
 * @example
 * ```typescript
 * const client = await createMCP({ ... });
 * const mcpTools = await client.tools();
 * const aiTools = mcpToolsToAITools(mcpTools);
 * 
 * const result = await generateText({
 *   model: 'gpt-6-luna',
 *   prompt: 'List files in the current directory',
 *   tools: aiTools
 * });
 * ```
 */
export function mcpToolsToAITools(mcpTools: Record<string, MCPTool>): Record<string, any> {
  const aiTools: Record<string, any> = {};
  
  for (const [name, tool] of Object.entries(mcpTools)) {
    aiTools[name] = markMcpTool({
      description: tool.description || `MCP tool: ${name}`,
      parameters: tool.inputSchema,
      execute: tool.execute,
    });
  }
  
  return aiTools;
}
