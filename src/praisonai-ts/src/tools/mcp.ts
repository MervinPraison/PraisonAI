// Types only: the SDK (and the zod/ajv it pulls in) is loaded when a client connects.
import type { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { MCPTool, MCPToolInfo, type MCPToolSettings } from './mcpSse';
import type { MCPConnectionOptions } from './mcpHttpStreaming';
import { connectFailed, connectWithin, createMcpLifecycle, createToolDiscoveryClient, discoverMcpTools } from '../utils/mcp-pagination';
import { setHidden } from '../utils/hidden';

export type TransportType = 'auto' | 'sse' | 'http-streaming' | 'stdio' | 'websocket';

/** Options of {@link MCP}. */
export interface MCPOptions extends MCPConnectionOptions, MCPToolSettings {
  /** How to reach the server (default: told from the address). */
  transport?: TransportType;
  /** Local server: arguments after those in the command. */
  args?: string[];
  /** Local server: variables it gets, besides basics such as PATH and HOME. */
  env?: Record<string, string>;
  /** Local server: the folder it runs in. */
  cwd?: string;
  /** Only these tools; an empty list gives none. */
  allowedTools?: string[];
  /** All tools but these. */
  disabledTools?: string[];
  /** Log what happens. */
  debug?: boolean;
}

/** A local server that ends is started again at most this often. */
const MAX_RESTARTS = 3;

/**
 * Tools from an MCP server, for use by an agent.
 *
 * Give the address of a remote server, or the command that starts a local one.
 * Addresses ending in `/sse` use the older SSE transport and all others
 * streamable HTTP, unless `transport` says otherwise. Call `initialize()` to
 * connect and load the tools, and `close()` when done.
 *
 * @example
 * ```typescript
 * const mcp = new MCP('https://example.com/mcp', { headers: { Authorization: 'Bearer ...' } });
 * // or: new MCP('npx -y @modelcontextprotocol/server-everything')
 * await mcp.initialize();
 * const agent = new Agent({ instructions: 'Use the tools.', tools: [...mcp] });
 * ```
 */
export class MCP implements Iterable<MCPTool> {
  tools: MCPTool[] = [];
  private client!: Client | null;
  private transport: TransportType;
  private actualTransport: Exclude<TransportType, 'auto'>;
  private debug: boolean;
  private options!: MCPOptions;
  private reopening!: Promise<Client> | undefined;
  private readonly lost!: WeakSet<Client>;
  private restarts = 0;
  private prefix = '';

  constructor(url: string, options?: MCPOptions);
  constructor(url: string, transport?: TransportType, debug?: boolean, options?: MCPOptions);
  constructor(
    private url: string,
    transport: TransportType | MCPOptions = 'auto',
    debug = false,
    options: MCPOptions = {},
  ) {
    if (typeof transport === 'object') {
      options = transport;
      transport = options.transport ?? 'auto';
      debug = options.debug ?? false;
    }
    setHidden(this, { options, client: null, reopening: undefined, lost: new WeakSet() });
    this.transport = transport;
    this.debug = debug;

    // Auto-detect transport type based on URL
    if (transport === 'auto') {
      this.actualTransport = /^wss?:\/\//i.test(url) ? 'websocket'
        : !/^https?:\/\//i.test(url) ? 'stdio'
        : url.endsWith('/sse') ? 'sse' : 'http-streaming';
    } else if (['sse', 'http-streaming', 'stdio', 'websocket'].includes(transport)) {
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
      const client = this.client = this.createClient(Client);
      const { transport, timeout } = await this.createTransport();
      const { tools } = await discoverMcpTools(client, transport, signal, timeout);
      const remote = { callTool: this.callTool.bind(this) as Client['callTool'] };
      const { timeout: callTimeout, approval } = this.options;
      this.restarts = 0;
      this.tools = [
        ...tools.map((t: any) => new MCPTool({
          name: t.name,
          description: t.description,
          inputSchema: t.inputSchema,
          annotations: t.annotations
        }, remote, { timeout: callTimeout, approval })),
        // As in Python, for local servers only.
        ...(this.actualTransport === 'stdio' ? await this.resourceTools(client, tools.map((t: any) => t.name)) : []),
      ].filter(tool => this.allows(tool.name));
      if (this.prefix) this.withToolPrefix(this.prefix);

      if (this.debug) {
        console.log(`Initialized MCP with ${this.tools.length} tools using ${this.actualTransport} transport`);
      }
    } catch (error) {
      if (this.client) {
        await this.client.close().catch(() => {});
        this.client = null;
      }
      throw connectFailed('Failed to initialize MCP client', error);
    }
  }

  private createClient(ClientClass: typeof Client): Client {
    const client = createToolDiscoveryClient(ClientClass, { name: 'praisonai-ts-mcp', version: '1.0.0' });
    client.onclose = () => { this.lost.add(client); };
    return client;
  }

  private async createTransport() {
    const { connectTimeout, createTransport, defaultConnectTimeout } = await import('../mcp/connect');
    const { splitCommand } = await import('../utils/split-command');
    const { transport: _transport, args = [], ...options } = this.options;
    const [command, ...words] = this.actualTransport === 'stdio' ? splitCommand(this.url) : [];
    const transport = await createTransport({
      ...options,
      type: this.actualTransport === 'http-streaming' ? 'http' : this.actualTransport,
      ...(this.actualTransport === 'stdio' ? { command, args: [...words, ...args] } : { url: this.url }),
    });
    return { transport, timeout: connectTimeout(transport, options.timeout ?? defaultConnectTimeout(command)) };
  }

  /** Call a tool, on a new connection when the server was restarted or has forgotten the session. */
  private async callTool(...request: Parameters<Client['callTool']>): Promise<any> {
    let client = this.client;
    if (!client) throw new Error('the MCP client is closed');
    if (this.lost.has(client)) client = await this.reopen(client);
    try {
      return await client.callTool(...request);
    } catch (error) {
      const { isLostSession } = await import('../mcp/connect');
      if (!isLostSession(error)) throw error;
      return (await this.reopen(client)).callTool(...request);
    }
  }

  private reopen(old: Client): Promise<Client> {
    if (this.client && this.client !== old) return Promise.resolve(this.client);
    return this.reopening ??= (async () => {
      if (this.actualTransport === 'stdio' && this.restarts++ >= MAX_RESTARTS) {
        throw new Error(`the MCP server ended ${MAX_RESTARTS + 1} times`);
      }
      const { Client } = await import('@modelcontextprotocol/sdk/client/index.js');
      const client = this.createClient(Client);
      const { transport, timeout } = await this.createTransport();
      try {
        await connectWithin(client, transport, timeout);
        if (this.client !== old) throw new Error('the MCP client is closed');
      } catch (error) {
        await client.close().catch(() => {});
        throw error;
      }
      this.client = client;
      old.close().catch(() => {});
      return client;
    })().finally(() => { this.reopening = undefined; });
  }

  private allows(name: string): boolean {
    const { allowedTools, disabledTools } = this.options;
    return allowedTools ? allowedTools.includes(name) : !disabledTools?.includes(name);
  }

  /** Tools with which the model reads the resources and prompts of a server that has some. */
  private async resourceTools(client: Client, taken: string[]): Promise<MCPTool[]> {
    const offers = client.getServerCapabilities?.();
    const none = () => undefined;
    const [resources, templates, prompts] = await Promise.all([
      offers?.resources ? client.listResources().catch(none) : undefined,
      offers?.resources ? client.listResourceTemplates().catch(none) : undefined,
      offers?.prompts ? client.listPrompts().catch(none) : undefined,
    ]);
    const text = { type: 'string' };
    const live = () => this.client && !this.lost.has(this.client) ? this.client : this.reopen(this.client ?? client);
    const make = (name: string, description: string, properties: object, required: string[], run: (args: any) => Promise<unknown>) =>
      new MCPTool({ name, description, inputSchema: { type: 'object', properties, required } }, {
        callTool: (async ({ arguments: args }: any) => ({
          content: [{ type: 'text', text: JSON.stringify(await run(args)) }],
        })) as unknown as Client['callTool'],
      });
    return [
      ...(resources?.resources.length || templates?.resourceTemplates.length ? [
        make('list_mcp_resources', 'List the resources available from the connected MCP server.', {}, [],
          async () => (await (await live()).listResources()).resources),
        make('list_mcp_resource_templates', 'List the resource templates available from the MCP server.', {}, [],
          async () => (await (await live()).listResourceTemplates()).resourceTemplates),
        make('read_mcp_resource', 'Read a resource from the MCP server by its URI.', { uri: text }, ['uri'],
          async ({ uri }) => (await (await live()).readResource({ uri })).contents),
      ] : []),
      ...(prompts?.prompts.length ? [
        make('list_mcp_prompts', 'List the prompt templates available from the MCP server.', {}, [],
          async () => (await (await live()).listPrompts()).prompts),
        make('get_mcp_prompt', 'Fetch an MCP prompt template rendered with the given arguments.',
          { name: text, arguments: { type: 'object' } }, ['name'],
          async ({ name, arguments: args }) => (await (await live()).getPrompt({ name, arguments: args ?? {} })).messages),
      ] : []),
    ].filter(tool => !taken.includes(tool.name));
  }

  /**
   * Put `prefix_` before the name of every tool, for servers whose tools have
   * the same names. Returns this object.
   */
  withToolPrefix(prefix: string): this {
    this.prefix = prefix.replace(/[^a-zA-Z0-9_]/g, '_').replace(/^_+|_+$/g, '');
    for (const tool of this.tools) tool.setPrefix(this.prefix);
    return this;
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
export { MCPTool, type MCPToolInfo } from './mcpSse';
export { HTTPStreamingTransport, type MCPConnectionOptions } from './mcpHttpStreaming';
