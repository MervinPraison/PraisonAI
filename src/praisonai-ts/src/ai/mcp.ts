/**
 * MCP (Model Context Protocol) - AI SDK Wrapper
 * 
 * Provides MCP client utilities for connecting to MCP servers and using their tools.
 */

import type { OAuthClientProvider as SDKOAuthClientProvider } from '@modelcontextprotocol/sdk/client/auth.js';
import { createToolDiscoveryClient } from '../utils/mcp-pagination';

export interface MCPConfig {
  /** Transport configuration */
  transport: MCPTransportConfig;
  /** Client name */
  name?: string;
  /** Client version */
  version?: string;
  /** Callback for uncaught errors */
  onUncaughtError?: (error: unknown) => void;
}

export type MCPTransportConfig =
  | { type: 'stdio'; command: string; args?: string[]; env?: Record<string, string> }
  | { type: 'sse'; url: string; headers?: Record<string, string>; authProvider?: OAuthClientProvider | SDKOAuthClientProvider }
  | { type: 'http'; url: string; headers?: Record<string, string>; authProvider?: OAuthClientProvider | SDKOAuthClientProvider }
  | { type: 'websocket'; url: string; headers?: Record<string, string> };

/**
 * Supplies access tokens for an MCP server.
 *
 * For a full sign-in in the browser, pass an `OAuthClientProvider` of
 * `@modelcontextprotocol/sdk` instead.
 */
export interface OAuthClientProvider {
  /** Get the current access token */
  getAccessToken(): Promise<string | null>;
  /** Get a new access token, after the server refused the current one */
  refreshToken?(): Promise<string | null>;
  /** Not called: only the MCP SDK's own provider can start a sign-in */
  handleRedirect?(url: string): Promise<void>;
}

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
  execute: (args: any) => Promise<any>;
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
const clientPool = new Map<string, MCPClient>();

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
  const transport = await createNativeTransport(config.transport);

  const client = createToolDiscoveryClient(Client, {
    name: config.name ?? 'praisonai-ts-mcp',
    version: config.version ?? '1.0.0',
  });

  // No try/catch: a failure to connect is a real failure and must surface.
  await client.connect(transport);

  const wrapTool = (tool: any): MCPTool => ({
    name: tool.name,
    description: tool.description,
    inputSchema: tool.inputSchema,
    execute: async (args: any) => client.callTool({ name: tool.name, arguments: args }),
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

/** Transport options for either kind of auth provider. The SDK can only use its own kind. */
function authOptions(
  provider?: OAuthClientProvider | SDKOAuthClientProvider
): { authProvider?: SDKOAuthClientProvider; fetch?: typeof fetch } {
  if (!provider) return {};
  return 'tokens' in provider
    ? { authProvider: provider as SDKOAuthClientProvider }
    : { fetch: fetchWithToken(provider) };
}

/** `fetch` with the provider's token, refreshed once when the server answers 401. */
function fetchWithToken(provider: OAuthClientProvider): typeof fetch {
  let refreshing: Promise<string | null> | undefined;

  return async (input, init) => {
    const send = (token: string | null) => {
      const headers = new Headers(init?.headers);
      // As in the SDK, a header set by the caller wins.
      if (token && !headers.has('Authorization')) headers.set('Authorization', `Bearer ${token}`);
      return fetch(input, { ...init, headers });
    };

    const used = await provider.getAccessToken();
    const response = await send(used);
    if (response.status !== 401 || !provider.refreshToken) return response;

    // Requests refused at about the same time share one refresh.
    let token = await provider.getAccessToken();
    if (!token || token === used) {
      refreshing ??= provider.refreshToken().finally(() => { refreshing = undefined; });
      token = await refreshing;
    }
    if (!token) return response;
    await response.body?.cancel();
    return send(token);
  };
}

/**
 * Build a `@modelcontextprotocol/sdk` transport for a PraisonAI transport config.
 */
async function createNativeTransport(config: MCPTransportConfig): Promise<any> {
  switch (config.type) {
    case 'stdio': {
      // `else`, so that webpack leaves the import out of an edge route.
      if (process.env.NEXT_RUNTIME === 'edge') {
        throw new Error('An MCP server that is started as a command needs the Node.js runtime. Use `url` here.');
      } else {
        const { StdioClientTransport } = await import('@modelcontextprotocol/sdk/client/stdio.js');
        return new StdioClientTransport({
          command: config.command,
          args: config.args ?? [],
          env: config.env
            ? { ...(process.env as Record<string, string>), ...config.env }
            : undefined,
        });
      }
    }
    case 'sse': {
      const { SSEClientTransport } = await import('@modelcontextprotocol/sdk/client/sse.js');
      return new SSEClientTransport(new URL(config.url), {
        requestInit: config.headers ? { headers: config.headers } : undefined,
        ...authOptions(config.authProvider),
      });
    }
    case 'http': {
      const { StreamableHTTPClientTransport } = await import(
        '@modelcontextprotocol/sdk/client/streamableHttp.js'
      );
      return new StreamableHTTPClientTransport(new URL(config.url), {
        requestInit: config.headers ? { headers: config.headers } : undefined,
        ...authOptions(config.authProvider),
      });
    }
    case 'websocket': {
      const { WebSocketClientTransport } = await import(
        '@modelcontextprotocol/sdk/client/websocket.js'
      );
      return new WebSocketClientTransport(new URL(config.url));
    }
    default:
      throw new Error(`Unknown transport type: ${(config as any).type}`);
  }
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
  if (clientPool.has(key)) {
    return clientPool.get(key)!;
  }

  const client = await createMCP(config);
  clientPool.set(key, client);
  return client;
}

/**
 * Close and remove a pooled MCP client.
 */
export async function closeMCPClient(key: string): Promise<void> {
  const client = clientPool.get(key);
  if (client) {
    await client.close();
    clientPool.delete(key);
  }
}

/**
 * Close all pooled MCP clients.
 */
export async function closeAllMCPClients(): Promise<void> {
  for (const [key, client] of clientPool) {
    await client.close();
    clientPool.delete(key);
  }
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
    aiTools[name] = {
      description: tool.description || `MCP tool: ${name}`,
      parameters: tool.inputSchema,
      execute: tool.execute,
    };
  }
  
  return aiTools;
}
