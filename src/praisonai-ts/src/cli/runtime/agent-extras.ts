/**
 * What `chat`, `run` and `interactive` give their agent besides the question:
 * tools, the saved memories and knowledge, and the registered MCP servers.
 */
import type { AgentMemoryStore, SimpleAgentConfig } from '../../agent/simple';
import { mcpServers, openMcpTools } from './mcp-servers';
import { SavedList, openStore } from './local-store';
import { closeTools, loadTools } from './tools';

export interface ExtrasOptions {
  /** Comma-separated tool names or files. */
  tools?: string;
  /** Use the memories saved with `memory add`. */
  memory?: boolean;
  /** Use the texts saved with `knowledge add`. */
  knowledge?: boolean;
  /** Comma-separated names given with `mcp add`, or `all`. */
  mcp?: string;
  userId?: string;
  db?: string;
}

export interface AgentExtras {
  config: Pick<SimpleAgentConfig, 'tools' | 'memory'>;
  /** Ends the MCP servers that were started, and what the tools keep open. */
  close(): Promise<void>;
}

/** A read-only memory for the agent: what the user saved, and nothing that is said in the chat. */
async function savedTexts({ memory, knowledge, userId, db }: ExtrasOptions): Promise<AgentMemoryStore | undefined> {
  const { store } = await openStore({ db });
  const lists = [
    ...(memory ? [new SavedList(store, 'memory', userId)] : []),
    ...(knowledge ? [new SavedList(store, 'knowledge')] : []),
  ];
  return {
    search: async (query, limit = 5) =>
      (await Promise.all(lists.map((list) => list.search(query)))).flat()
        .sort((a, b) => b.score - a.score)
        .slice(0, limit)
        .map(({ entry, score }) => ({ entry: { content: entry.content, role: 'system' }, score })),
    add: async () => undefined,
  };
}

const text = (flag: string, value: unknown): string | undefined => {
  if (value === undefined) return undefined;
  if (typeof value !== 'string') throw new Error(`${flag} needs a value`);
  return value;
};

/** Undefined when none of the options was given. */
export async function openExtras(options: ExtrasOptions): Promise<AgentExtras | undefined> {
  const names = text('--tools', options.tools);
  const mcp = text('--mcp', options.mcp);
  if (!names && !mcp && !options.memory && !options.knowledge) return undefined;

  const tools: any[] = await loadTools(names);
  const closers: Array<() => Promise<void>> = [closeTools];
  const close = async () => { await Promise.all(closers.map((end) => end())); };
  try {
    for (const server of mcp ? mcpServers(mcp) : []) {
      const opened = await openMcpTools(server);
      closers.push(opened.close);
      tools.push(...opened.tools);
    }
    const memory = options.memory || options.knowledge ? await savedTexts(options) : undefined;
    return { config: { ...(tools.length > 0 ? { tools } : {}), ...(memory ? { memory } : {}) }, close };
  } catch (error) {
    await close();
    throw error;
  }
}
