// Types only: the SDK (and the zod/ajv it pulls in) is loaded when a client connects.
import type { Client } from '@modelcontextprotocol/sdk/client/index.js';
import type { OAuthClientProvider } from '@modelcontextprotocol/sdk/client/auth.js';
import type { StreamableHTTPClientTransport } from '@modelcontextprotocol/sdk/client/streamableHttp.js';
import type { Transport, TransportSendOptions } from '@modelcontextprotocol/sdk/shared/transport.js';
import type { JSONRPCMessage } from '@modelcontextprotocol/sdk/types.js';
import { MCPTool, MCPToolInfo } from './mcpSse';
import { createMcpLifecycle, createToolDiscoveryClient, discoverMcpTools } from '../utils/mcp-pagination';
import { setHidden } from '../utils/hidden';

interface ToolDefinition {
  name: string;
  description?: string;
  inputSchema?: Record<string, any>;
}

/** Connection options for a remote MCP server. */
export interface MCPConnectionOptions {
  /** Extra headers for every request, such as Authorization. */
  headers?: Record<string, string>;
  /** OAuth provider, as defined by the official MCP SDK. */
  authProvider?: OAuthClientProvider;
}

/** How long close() waits for the server to end the session. */
const END_SESSION_TIMEOUT_MS = 1000;

/** The official streamable HTTP transport, loaded when the connection starts. */
export class HTTPStreamingTransport implements Transport {
  onclose?: Transport['onclose'];
  onerror?: Transport['onerror'];
  onmessage?: Transport['onmessage'];

  private closed = false;
  private opening: Promise<StreamableHTTPClientTransport> | null = null;
  private inner!: StreamableHTTPClientTransport | null;
  private messageQueue: JSONRPCMessage[] = [];

  constructor(
    private url: URL,
    private headers: Record<string, string> = {},
    private authProvider?: OAuthClientProvider,
  ) {
    setHidden(this, { headers, authProvider, inner: null });
  }

  private open(): Promise<StreamableHTTPClientTransport> {
    return this.opening ??= (async () => {
      const { StreamableHTTPClientTransport } = await import('@modelcontextprotocol/sdk/client/streamableHttp.js');
      if (this.closed) throw new Error('Transport is closed');
      const inner = new StreamableHTTPClientTransport(this.url, {
        requestInit: { headers: this.headers },
        authProvider: this.authProvider,
      });
      inner.onclose = () => this.onclose?.();
      inner.onerror = error => this.onerror?.(error);
      inner.onmessage = message => {
        if (this.onmessage) this.onmessage(message);
        else this.messageQueue.push(message);
      };
      await inner.start();
      return this.inner = inner;
    })();
  }

  async start(): Promise<void> {
    await this.open();
  }

  get sessionId(): string | undefined {
    return this.inner?.sessionId;
  }

  setProtocolVersion(version: string): void {
    // Added in version 1.13 of the MCP SDK.
    this.inner?.setProtocolVersion?.(version);
  }

  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    const inner = this.inner;
    if (!inner) {
      this.onclose?.();
      return;
    }
    if (inner.sessionId) {
      // Best effort: a server that does not answer must not hold up close().
      let timer: ReturnType<typeof setTimeout> | undefined;
      const waited = new Promise<void>(resolve => { timer = setTimeout(resolve, END_SESSION_TIMEOUT_MS); });
      await Promise.race([inner.terminateSession().catch(() => {}), waited]);
      clearTimeout(timer);
    }
    await inner.close();
  }

  async send(message: JSONRPCMessage | JSONRPCMessage[], options?: TransportSendOptions): Promise<void> {
    const inner = this.closed ? undefined : await this.open();
    if (!inner || this.closed) {
      throw new Error('Transport is closed');
    }
    await inner.send(message, options);
  }

  /** Next message for callers that poll instead of setting `onmessage`. */
  async receive(): Promise<any> {
    if (this.closed) {
      throw new Error('Transport is closed');
    }
    if (this.messageQueue.length > 0) {
      return this.messageQueue.shift();
    }
    // Return empty response if no messages
    return new Promise((resolve) => {
      setTimeout(() => {
        resolve({ jsonrpc: "2.0", id: null, result: {} });
      }, 100);
    });
  }
}

export class MCPHttpStreaming implements Iterable<MCPTool> {
  tools: MCPTool[] = [];
  private client!: Client | null;

  constructor(private url: string, private debug = false, private options: MCPConnectionOptions = {}) {
    setHidden(this, { client: null, options });
    if (debug) {
      console.log(`MCP HTTP-Streaming client initialized for URL: ${url}`);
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
      const transport = new HTTPStreamingTransport(new URL(this.url), this.options.headers, this.options.authProvider);
      const { tools } = await discoverMcpTools(this.client, transport, signal);
      this.tools = tools.map((t: ToolDefinition) => new MCPTool({
        name: t.name,
        description: t.description,
        inputSchema: t.inputSchema
      }, this.client as Client));
      
      if (this.debug) console.log(`Initialized MCP HTTP-Streaming with ${this.tools.length} tools`);
    } catch (error) {
      if (this.client) {
        await this.client.close().catch(() => {});
        this.client = null;
      }
      throw new Error(`Failed to initialize MCP HTTP-Streaming client: ${error instanceof Error ? error.message : 'Unknown error'}`);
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
          console.warn('Error closing MCP HTTP-Streaming client:', error);
        }
      }
    }
  }

  get isConnected(): boolean {
    return this.client !== null;
  }
}