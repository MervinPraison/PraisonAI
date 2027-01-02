// Types only: the SDK (and the zod/ajv it pulls in) is loaded when a client connects.
import type { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { approvedArguments } from '../ai/tool-approval';
import { toolCallOutput } from '../mcp/result';
import { BaseTool } from './base';
import type { ToolContext } from './decorator';
import { setHidden } from '../utils/hidden';
import { createToolDiscoveryClient, discoverMcpTools, markMcpTool, MCPToolClient, moreTimeOnProgress } from '../utils/mcp-pagination';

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

export class MCP extends MCPToolClient {
  protected client: Client | null = null;

  constructor(private url: string, protected debug = false) {
    super();
    if (debug) {
      console.log(`MCP client initialized for URL: ${url}`);
    }
  }

  protected async loadTools(signal: AbortSignal): Promise<void> {
    const { Client } = await import('@modelcontextprotocol/sdk/client/index.js');
    const { connectTimeout, createTransport } = await import('../mcp/connect');
    this.client = createToolDiscoveryClient(Client, { name: 'praisonai-ts-mcp', version: '1.0.0' });
    const transport = await createTransport({ type: 'sse', url: this.url });
    const { tools } = await discoverMcpTools(this.client, transport, signal, connectTimeout(transport));
    this.tools = tools.map((t: MCPToolInfo) => new MCPTool(t, this.client as Client));

    if (this.debug) console.log(`Initialized MCP with ${this.tools.length} tools`);
  }
}
