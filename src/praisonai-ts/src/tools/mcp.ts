// Types only: the SDK (and the zod/ajv it pulls in) is loaded when a client connects.
import type { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { MCPTool, MCPToolInfo, MCP as SSEMCP } from './mcpSse';
import { HTTPStreamingTransport, type MCPConnectionOptions } from './mcpHttpStreaming';
import { createMcpLifecycle, createToolDiscoveryClient, discoverMcpTools } from '../utils/mcp-pagination';
import { setHidden } from '../utils/hidden';

export type TransportType = 'auto' | 'sse' | 'http-streaming';

/**
 * Tools from a remote MCP server, for use by an agent.
 *
 * Addresses ending in `/sse` use the older SSE transport and all others
 * streamable HTTP, unless `transport` says otherwise. Call `initialize()` to
 * connect and load the tools, and `close()` when done.
 *
 * @example
 * ```typescript
 * const mcp = new MCP('https://example.com/mcp');
 * await mcp.initialize();
 * const agent = new Agent({ instructions: 'Use the tools.', tools: [...mcp] });
 * ```
 */
export class MCP implements Iterable<MCPTool> {
  tools: MCPTool[] = [];
  private client: Client | null = null;
  private transport: TransportType;
  private actualTransport: 'sse' | 'http-streaming' | null = null;

  constructor(
    private url: string, 
    transport: TransportType = 'auto',
    private debug = false,
    private options: MCPConnectionOptions = {}
  ) {
    setHidden(this, { options });
    this.transport = transport;
    
    // Auto-detect transport type based on URL
    if (transport === 'auto') {
      this.actualTransport = url.endsWith('/sse') ? 'sse' : 'http-streaming';
    } else if (transport === 'sse' || transport === 'http-streaming') {
      this.actualTransport = transport;
    } else {
      throw new Error(`Unknown transport type: ${transport}`);
    }
    
    if (debug) {
      console.log(`MCP client initialized for URL: ${url} with transport: ${this.actualTransport}`);
    }
  }

  private readonly setConnected = createMcpLifecycle(signal => this.openClient(signal), () => this.closeClient());

  initialize(): Promise<void> {
    return this.setConnected(true);
  }

  private async openClient(signal: AbortSignal): Promise<void> {
    try {
      const { Client } = await import('@modelcontextprotocol/sdk/client/index.js');
      this.client = createToolDiscoveryClient(Client, { name: 'praisonai-ts-mcp', version: '1.0.0' });
      
      // Create transport based on selection
      const { headers, authProvider } = this.options;
      let transport;
      if (this.actualTransport === 'sse') {
        const { SSEClientTransport } = await import('@modelcontextprotocol/sdk/client/sse.js');
        transport = new SSEClientTransport(new URL(this.url), {
          requestInit: headers && { headers },
          authProvider
        });
      } else if (this.actualTransport === 'http-streaming') {
        transport = new HTTPStreamingTransport(new URL(this.url), headers, authProvider);
      } else {
        throw new Error(`Invalid transport type: ${this.actualTransport}`);
      }
      
      const { tools } = await discoverMcpTools(this.client, transport, signal);
      this.tools = tools.map((t: any) => new MCPTool({
        name: t.name,
        description: t.description,
        inputSchema: t.inputSchema
      }, this.client as Client));
      
      if (this.debug) {
        console.log(`Initialized MCP with ${this.tools.length} tools using ${this.actualTransport} transport`);
      }
    } catch (error) {
      if (this.client) {
        await this.client.close().catch(() => {});
        this.client = null;
      }
      throw new Error(`Failed to initialize MCP client: ${error instanceof Error ? error.message : 'Unknown error'}`);
    }
  }

  [Symbol.iterator](): Iterator<MCPTool> {
    return this.tools[Symbol.iterator]();
  }

  toOpenAITools() {
    return this.tools.map(t => t.toOpenAITool());
  }

  close(): Promise<void> {
    return this.setConnected(false);
  }

  private async closeClient(): Promise<void> {
    const client = this.client;
    this.client = null;
    this.tools = [];
    if (client) {
      try {
        await client.close();
      } catch (error) {
        if (this.debug) {
          console.warn('Error closing MCP client:', error);
        }
      }
    }
  }

  get isConnected(): boolean {
    return this.client !== null;
  }

  get transportType(): string {
    return this.actualTransport || 'not initialized';
  }
}

// Re-export components for backward compatibility
export { MCPTool, MCPToolInfo } from './mcpSse';
export { HTTPStreamingTransport, type MCPConnectionOptions } from './mcpHttpStreaming';