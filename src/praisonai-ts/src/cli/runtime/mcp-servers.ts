/**
 * The MCP servers saved with `mcp add`, and their tools.
 */
import type { Client } from '@modelcontextprotocol/sdk/client/index.js';
import type { Transport } from '@modelcontextprotocol/sdk/shared/transport.js';
import type { MCPTool } from '../../tools/mcpSse';
import { buildChildEnv } from '../../utils/child-env';
import { cliPath, readJson, updateJson } from './local-store';

export interface SavedMcpServer {
  name: string;
  /** A program, or the http(s) address of a remote server. */
  command: string;
  args?: string[];
}

type Registry = Record<string, Omit<SavedMcpServer, 'name'>>;
const file = () => cliPath('mcp.json');
const empty = (): Registry => Object.create(null);

export const isRemote = ({ command }: Pick<SavedMcpServer, 'command'>) => /^https?:\/\//i.test(command);

export const listMcpServers = (): SavedMcpServer[] =>
  Object.entries(readJson(file(), empty())).map(([name, server]) => ({ name, ...server }));

export const findMcpServer = (name: string): SavedMcpServer | undefined =>
  listMcpServers().find((server) => server.name === name);

export async function saveMcpServer({ name, command, args }: SavedMcpServer): Promise<void> {
  await updateJson(file(), empty(), (registry) => {
    // Not an assignment: a server may be called __proto__.
    Object.defineProperty(registry, name, { value: { command, args }, enumerable: true, configurable: true, writable: true });
  });
}

export async function removeMcpServer(name: string): Promise<boolean> {
  return findMcpServer(name) !== undefined && updateJson(file(), empty(), (registry) => {
    const known = Object.prototype.hasOwnProperty.call(registry, name);
    delete registry[name];
    return known;
  });
}

/** The servers named in a comma-separated list; `all` is every saved one. An unknown name is an error. */
export function mcpServers(names: string): SavedMcpServer[] {
  if (names.trim() === 'all') return listMcpServers();
  return names.split(',').map((name) => name.trim()).filter(Boolean).map((name) => {
    const server = findMcpServer(name);
    if (!server) throw new Error(`MCP server not found: ${name}. "praisonai-ts mcp add ${name} <command>" adds it.`);
    return server;
  });
}

/** Connect to the server, starting it when it is a program. */
export async function connectMcp(server: SavedMcpServer, transportName = 'auto'): Promise<{ client: Client; close(): Promise<void> }> {
  if (!['auto', 'stdio', 'sse', 'http-streaming'].includes(transportName)) throw new Error(`Unknown transport: ${transportName}. Use auto, stdio, sse or http-streaming.`);
  const [{ Client }, { createToolDiscoveryClient }] = await Promise.all([
    import('@modelcontextprotocol/sdk/client/index.js'),
    import('../../utils/mcp-pagination'),
  ]);
  const client = createToolDiscoveryClient(Client, { name: 'praisonai-ts', version: '1.0.0' });
  try {
    await client.connect(await transportTo(server, transportName));
  } catch (error) {
    await client.close().catch(() => undefined);
    throw new Error(`MCP server ${server.name}: ${(error as Error).message}`);
  }
  return { client, close: () => client.close() };
}

async function transportTo({ command, args = [] }: SavedMcpServer, name: string): Promise<Transport> {
  if (!isRemote({ command })) {
    const { StdioClientTransport } = await import('@modelcontextprotocol/sdk/client/stdio.js');
    // API keys of this shell stay here, except the names in PRAISONAI_SHELL_ENV_ALLOWLIST.
    return new StdioClientTransport({ command, args, env: buildChildEnv(), stderr: 'inherit' });
  }
  const url = new URL(command);
  if (name === 'sse' || (name !== 'http-streaming' && url.pathname.endsWith('/sse'))) {
    const { SSEClientTransport } = await import('@modelcontextprotocol/sdk/client/sse.js');
    return new SSEClientTransport(url);
  }
  const { HTTPStreamingTransport } = await import('../../tools/mcpHttpStreaming');
  return new HTTPStreamingTransport(url);
}

/** Connect to the server and load its tools. */
export async function openMcpTools(server: SavedMcpServer, transportName?: string): Promise<{ tools: MCPTool[]; close(): Promise<void> }> {
  const { client, close } = await connectMcp(server, transportName);
  try {
    const { MCPTool } = await import('../../tools/mcpSse');
    const { tools } = client.getServerCapabilities()?.tools ? await client.listTools() : { tools: [] };
    return { tools: tools.map((tool: any) => new MCPTool(tool, client)), close };
  } catch (error) {
    await close().catch(() => undefined);
    throw new Error(`MCP server ${server.name}: ${(error as Error).message}`);
  }
}
