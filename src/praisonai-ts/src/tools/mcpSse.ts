// Types only: the SDK (and the zod/ajv it pulls in) is loaded when a client connects.
import type { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { approvedArguments } from '../ai/tool-approval';
import { toolCallOutput } from '../mcp/result';
import { BaseTool } from './base';
import type { ToolContext } from './decorator';
import { setHidden } from '../utils/hidden';
import { connectFailed, createMcpLifecycle, createToolDiscoveryClient, discoverMcpTools, markMcpTool, moreTimeOnProgress } from '../utils/mcp-pagination';

export interface MCPToolInfo {
  name: string;
  description?: string;
  inputSchema?: any;
  /** What the server says about the tool, such as `destructiveHint`. */
  annotations?: Record<string, any>;
}

export interface MCPToolSettings {
  /** The longest a call may take without a sign of progress, in ms (default: 60 seconds). */
  timeout?: number;
  /** Ask a person before `'always'` every call or `'never'`; by default when the server calls the tool destructive. */
  approval?: 'always' | 'never';
}

export class MCPTool extends BaseTool<any, any> {
  name: string;
  description: string;
  readonly annotations?: Record<string, any>;
  private client!: Pick<Client, 'callTool'>;
  private inputSchema: any;
  private readonly remoteName: string;

  constructor(info: MCPToolInfo, client: Pick<Client, 'callTool'>, private readonly settings: MCPToolSettings = {}) {
    super();
    this.name = this.remoteName = info.name;
    this.description = info.description || `Call the ${info.name} tool`;
    setHidden(this, { client });
    this.inputSchema = info.inputSchema || { type: 'object', properties: {}, required: [] };
    this.annotations = info.annotations;
    markMcpTool(this);
  }

  /** Offer the tool as `prefix_name`; without a prefix, under the name the server gave it. */
  setPrefix(prefix: string): void {
    this.name = prefix ? `${prefix}_${this.remoteName}` : this.remoteName;
  }

  get schemaProperties(): Record<string, any> | undefined {
    return this.inputSchema?.properties;
  }

  /** Whether an agent asks a person before it uses the tool. */
  get needsApproval(): boolean {
    const { approval } = this.settings;
    return approval === 'always' || (approval !== 'never' && this.annotations?.destructiveHint === true);
  }

  async execute(args: any, context?: ToolContext): Promise<any> {
    return this.run(await this.askFirst(args, context), context);
  }

  /** Ask now, when a person has to agree. Gives the arguments to run the call with. @internal */
  async askFirst(args: any, context?: ToolContext): Promise<any> {
    if (!this.needsApproval || context?.approved === true) return args;
    return approvedArguments({
      toolName: this.name,
      input: args,
      reason: `MCP tool '${this.name}' ${this.annotations?.destructiveHint ? 'can delete or overwrite data' : 'requires approval'}`,
    }, context);
  }

  async run(args: any = {}, context?: ToolContext): Promise<any> {
    try {
      const result = await this.client.callTool({ name: this.remoteName, arguments: args ?? {} }, undefined, {
        signal: context?.signal, timeout: this.settings.timeout, ...moreTimeOnProgress,
      });
      return toolCallOutput(this.name, result, context?.addPicture);
    } catch (error) {
      throw new Error(`Failed to execute tool ${this.name}: ${error instanceof Error ? error.message : String(error)}`);
    }
  }

  toOpenAITool() {
    return {
      type: 'function',
      function: {
        name: this.name,
        description: this.description,
        parameters: this.inputSchema
      }
    };
  }
}

export class MCP implements Iterable<MCPTool> {
  tools: MCPTool[] = [];
  protected client!: Client | null;

  constructor(protected url: string, protected debug = false) {
    setHidden(this, { client: null });
    if (debug) {
      console.log(`${this.clientLabel} client initialized for URL: ${url}`);
    }
  }

  protected get transportKind(): 'sse' | 'http' {
    return 'sse';
  }

  protected get clientLabel(): string {
    return 'MCP';
  }

  protected getConnectionOptions(): Record<string, unknown> {
    return {};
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
      const transport = await createTransport({
        type: this.transportKind,
        url: this.url,
        ...this.getConnectionOptions(),
      });
      const { tools } = await discoverMcpTools(this.client, transport, signal, connectTimeout(transport));
      this.tools = tools.map((t: any) => new MCPTool({
        name: t.name,
        description: t.description,
        inputSchema: t.inputSchema,
        annotations: t.annotations
      }, this.client as Client));

      if (this.debug) console.log(`Initialized ${this.clientLabel} with ${this.tools.length} tools`);
    } catch (error) {
      if (this.client) {
        await this.client.close().catch(() => {});
        this.client = null;
      }
      throw connectFailed(`Failed to initialize ${this.clientLabel} client`, error);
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
          console.warn(`Error closing ${this.clientLabel} client:`, error);
        }
      }
    }
  }

  get isConnected(): boolean {
    return this.client !== null;
  }
}
