import type { Client } from '@modelcontextprotocol/sdk/client/index.js';
import type { Tool } from '@modelcontextprotocol/sdk/types.js';
import type { MCPTool } from '../tools/mcpSse';
import { timerDelay } from './timers';

/** Progress from the server starts the time limit of a call again. Servers report it only to a client that listens. */
export const moreTimeOnProgress = { onprogress: () => undefined, resetTimeoutOnProgress: true };

const MAX_TOOL_DISCOVERY_PAGES = 1_000;

interface ToolPage<T> {
  tools?: T[];
  nextCursor?: string;
}

/** Collect tool pages within the same limit as the Python SDK. */
export async function listAllTools<T>(
  page: ToolPage<T>,
  fetchNext: (cursor: string) => Promise<ToolPage<T>>,
): Promise<T[]> {
  const tools = [...(page.tools ?? [])];
  const seen = new Set<string>();
  while (typeof page.nextCursor === 'string' && !seen.has(page.nextCursor)) {
    if (seen.size + 1 >= MAX_TOOL_DISCOVERY_PAGES) {
      throw new Error(`MCP tool discovery exceeded ${MAX_TOOL_DISCOVERY_PAGES} pages`);
    }
    seen.add(page.nextCursor);
    page = await fetchNext(page.nextCursor);
    for (const tool of page.tools ?? []) tools.push(tool);
  }
  return tools;
}

/** Let the SDK see one result so its validators and task metadata cover every page. */
export function createToolDiscoveryClient(
  ClientClass: typeof Client,
  info: ConstructorParameters<typeof Client>[0],
): Client {
  const client = new ClientClass(info);
  const request = client.request.bind(client);
  client.request = async (message, schema, options) => {
    const first = await request(message, schema, options);
    if (message.method !== 'tools/list' || message.params?.cursor !== undefined) {
      return first;
    }

    const page = first as ToolPage<Tool>;
    const tools = await listAllTools(page, async cursor => await request(
      { ...message, params: { ...message.params, cursor } }, schema, options,
    ) as ToolPage<Tool>);
    return { ...page, tools, nextCursor: undefined } as typeof first;
  };
  return client;
}

/** Connect within `timeout` ms. The SDK limits only the first request, not the wait for the connection before it. */
export async function connectWithin(
  client: Client,
  transport: Parameters<Client['connect']>[0],
  timeout = 60_000,
  signal?: AbortSignal,
): Promise<void> {
  signal?.throwIfAborted();
  let timer: ReturnType<typeof setTimeout> | undefined;
  let onAbort: (() => void) | undefined;
  const guards: Array<Promise<never>> = [
    new Promise<never>((_, reject) => {
      timer = setTimeout(() => {
        // As the SDK reports a request that timed out.
        reject(Object.assign(new Error(`MCP error -32001: Request timed out. The server did not answer within ${timeout} ms.`), { code: -32001 }));
        transport.close().catch(() => {});
      }, timerDelay(timeout));
    }),
  ];
  if (signal) {
    guards.push(new Promise<never>((_, reject) => {
      onAbort = () => {
        reject(signal.reason);
        transport.close().catch(() => {});
      };
      signal.addEventListener('abort', onAbort, { once: true });
    }));
  }
  try {
    await Promise.race([client.connect(transport, signal ? { timeout, signal } : { timeout }), ...guards]);
  } finally {
    clearTimeout(timer);
    if (signal && onAbort) signal.removeEventListener('abort', onAbort);
  }
}

/** Let close interrupt both connection setup and tool discovery. */
export async function discoverMcpTools(
  client: Client, transport: Parameters<Client['connect']>[0], signal: AbortSignal, connectTimeout?: number,
) {
  signal.throwIfAborted();
  let cancel!: () => void;
  const closed = new Promise<never>((_, reject) => {
    cancel = () => reject(signal.reason);
    signal.addEventListener('abort', cancel, { once: true });
  });
  try {
    await Promise.race([connectWithin(client, transport, connectTimeout), closed]);
    signal.throwIfAborted();
    return await Promise.race([client.listTools(), closed]);
  } finally {
    signal.removeEventListener('abort', cancel);
  }
}

/** Share duplicate transitions and order close/reopen across lazy SDK imports. */
export function createMcpLifecycle(connect: (signal: AbortSignal) => Promise<void>, disconnect: () => Promise<void>) {
  let current: AbortController | undefined;
  let pending = Promise.resolve();
  return (open: boolean): Promise<void> => {
    if (open === Boolean(current)) return pending;
    if (!open) current?.abort(new Error('MCP client closed'));
    const next = open ? new AbortController() : undefined;
    current = next;
    const run = next ? () => connect(next.signal) : disconnect;
    const attempt = pending.then(run, run);
    pending = attempt;
    attempt.catch(() => {
      if (pending === attempt) {
        current = undefined;
        pending = Promise.resolve();
      }
    });
    return attempt;
  };
}

/** The error for a connection that failed; `cause` is the original one. */
export function connectFailed(what: string, error: unknown): Error {
  return Object.assign(new Error(`${what}: ${(error as Error | undefined)?.message ?? 'Unknown error'}`), { cause: error });
}

/** On a tool that calls an MCP server, so an agent can tell it from a local one (`pre_mcp_tool_use`). */
export const MCP_TOOL = Symbol.for('praisonai.mcp-tool');

export function markMcpTool<T extends object>(tool: T): T {
  // Not enumerable: a copy or a log of the tool looks as before.
  return Object.defineProperty(tool, MCP_TOOL, { value: true });
}

/** What the MCP clients that give an agent tools share: the tools, one connection at a time, and its end. @internal */
export abstract class MCPToolClient implements Iterable<MCPTool> {
  tools: MCPTool[] = [];
  /** Set by the subclass: here it would become a visible field, also where it has to stay hidden. */
  protected abstract client: Client | null;
  protected abstract debug: boolean;

  private readonly setConnected = createMcpLifecycle(signal => this.openClient(signal), () => this.closeClient());

  /** Set `client`, connect it, and set `tools`. */
  protected abstract loadTools(signal: AbortSignal): Promise<void>;

  /** The client's name in messages. */
  protected get label(): string {
    return 'MCP client';
  }

  initialize(): Promise<void> {
    return this.setConnected(true);
  }

  private async openClient(signal: AbortSignal): Promise<void> {
    try {
      await this.loadTools(signal);
    } catch (error) {
      if (this.client) {
        await this.client.close().catch(() => {});
        this.client = null;
      }
      throw connectFailed(`Failed to initialize ${this.label}`, error);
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
          console.warn(`Error closing ${this.label}:`, error);
        }
      }
    }
  }

  get isConnected(): boolean {
    return this.client !== null;
  }
}
