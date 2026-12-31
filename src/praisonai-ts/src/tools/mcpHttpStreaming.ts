// Types only: the SDK (and the zod/ajv it pulls in) is loaded when a client connects.
import type { Client } from '@modelcontextprotocol/sdk/client/index.js';
import type { OAuthClientProvider } from '@modelcontextprotocol/sdk/client/auth.js';
import type { StreamableHTTPClientTransport, StreamableHTTPClientTransportOptions } from '@modelcontextprotocol/sdk/client/streamableHttp.js';
import type { Transport, TransportSendOptions } from '@modelcontextprotocol/sdk/shared/transport.js';
import type { JSONRPCMessage } from '@modelcontextprotocol/sdk/types.js';
import { MCPTool, MCPToolInfo } from './mcpSse';
import { connectFailed, createMcpLifecycle, createToolDiscoveryClient, discoverMcpTools } from '../utils/mcp-pagination';
import { setHidden } from '../utils/hidden';
import type { MCPOAuthOptions, MCPOAuthProvider } from '../mcp/oauth';

interface ToolDefinition {
  name: string;
  description?: string;
  inputSchema?: Record<string, any>;
  annotations?: Record<string, any>;
}

/** Connection options for a remote MCP server. */
export interface MCPConnectionOptions {
  /** Extra headers for every request, such as Authorization. */
  headers?: Record<string, string>;
  /** OAuth provider, as defined by the official MCP SDK. */
  authProvider?: OAuthClientProvider;
  /**
   * `true` signs in with the browser when the server asks for it, and keeps the
   * login. `false` does not use a saved login either.
   */
  oauth?: boolean | MCPOAuthOptions;
}

/** What is needed of the SDK's transport, which streamable HTTP and SSE both have. */
type RemoteTransport = Pick<StreamableHTTPClientTransport, 'start' | 'send' | 'close' | 'finishAuth'> &
  Pick<Transport, 'onclose' | 'onerror' | 'onmessage'> &
  Partial<Pick<StreamableHTTPClientTransport, 'sessionId' | 'setProtocolVersion' | 'terminateSession'>>;

/** How long close() waits for the server to end the session. */
const END_SESSION_TIMEOUT_MS = 1000;

/** The official streamable HTTP transport, loaded when the connection starts. */
export class HTTPStreamingTransport implements Transport {
  onclose?: Transport['onclose'];
  onerror?: Transport['onerror'];
  onmessage?: Transport['onmessage'];

  private closed = false;
  private opening: Promise<RemoteTransport> | null = null;
  private inner!: RemoteTransport | null;
  private messageQueue: JSONRPCMessage[] = [];

  constructor(
    protected readonly address: URL,
    private headers: Record<string, string> = {},
    private authProvider?: OAuthClientProvider,
    private fetchFn?: typeof fetch,
  ) {
    setHidden(this, { headers, authProvider, fetchFn, inner: null });
  }

  /** How long a sign-in in the browser may take, in ms; 0 when there is none. */
  get loginTimeout(): number {
    return (this.authProvider as Partial<MCPOAuthProvider> | undefined)?.loginTimeout ?? 0;
  }

  protected async create(options: StreamableHTTPClientTransportOptions): Promise<RemoteTransport> {
    const { StreamableHTTPClientTransport } = await import('@modelcontextprotocol/sdk/client/streamableHttp.js');
    return new StreamableHTTPClientTransport(this.address, options);
  }

  private open(): Promise<RemoteTransport> {
    return this.opening ??= this.withLogin(async () => {
      const inner = await this.create({
        requestInit: { headers: this.headers },
        authProvider: this.authProvider,
        fetch: this.fetchFn,
      });
      if (this.closed) throw new Error('Transport is closed');
      this.inner = inner;
      inner.onerror = error => this.onerror?.(error);
      inner.onmessage = message => {
        if (this.onmessage) this.onmessage(message);
        else this.messageQueue.push(message);
      };
      await inner.start();
      if (this.closed) throw new Error('Transport is closed');
      inner.onclose = () => this.onclose?.();
      return inner;
    });
  }

  /** Run `attempt` once more after the person has signed in, when it started a sign-in. */
  private async withLogin<T>(attempt: () => Promise<T>): Promise<T> {
    try {
      return await attempt();
    } catch (error) {
      const provider = this.authProvider as Partial<MCPOAuthProvider> | undefined;
      if (!provider?.completeLogin) throw error;
      const { UnauthorizedError } = await import('@modelcontextprotocol/sdk/client/auth.js');
      const inner = this.inner;
      if (!(error instanceof UnauthorizedError) || !inner) throw error;
      if (!(await provider.completeLogin(code => inner.finishAuth(code)))) throw error;
      if (this.closed) throw new Error('Transport is closed');
      return attempt();
    }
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
    if (inner.sessionId && inner.terminateSession) {
      // Best effort: a server that does not answer must not hold up close().
      let timer: ReturnType<typeof setTimeout> | undefined;
      const waited = new Promise<void>(resolve => { timer = setTimeout(resolve, END_SESSION_TIMEOUT_MS); });
      await Promise.race([inner.terminateSession().catch(() => {}), waited]);
      clearTimeout(timer);
    }
    await inner.close();
    // Closed before it had opened: nothing told the client yet.
    if (!inner.onclose) this.onclose?.();
  }

  async send(message: JSONRPCMessage | JSONRPCMessage[], options?: TransportSendOptions): Promise<void> {
    const inner = this.closed ? undefined : await this.open();
    if (!inner || this.closed) {
      throw new Error('Transport is closed');
    }
    await this.withLogin(() => inner.send(message as JSONRPCMessage, options));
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
      const { connectTimeout, createTransport } = await import('../mcp/connect');
      const transport = await createTransport({ type: 'http', url: this.url, ...this.options });
      const { tools } = await discoverMcpTools(this.client, transport, signal, connectTimeout(transport));
      this.tools = tools.map((t: ToolDefinition) => new MCPTool({
        name: t.name,
        description: t.description,
        inputSchema: t.inputSchema,
        annotations: t.annotations
      }, this.client as Client));
      
      if (this.debug) console.log(`Initialized MCP HTTP-Streaming with ${this.tools.length} tools`);
    } catch (error) {
      if (this.client) {
        await this.client.close().catch(() => {});
        this.client = null;
      }
      throw connectFailed('Failed to initialize MCP HTTP-Streaming client', error);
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