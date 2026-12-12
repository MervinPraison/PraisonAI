import type { Client } from '@modelcontextprotocol/sdk/client/index.js';
import type { Tool } from '@modelcontextprotocol/sdk/types.js';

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

/** Share duplicate transitions and order close/reopen across lazy SDK imports. */
export function createMcpLifecycle(connect: () => Promise<void>, disconnect: () => Promise<void>) {
  let opening = false;
  let pending = Promise.resolve();
  return (open: boolean): Promise<void> => {
    if (open === opening) return pending;
    opening = open;
    const run = open ? connect : disconnect;
    // Each caller sees its own error. A failed connection has already cleaned up.
    const attempt = pending.then(run, run);
    pending = attempt;
    attempt.catch(() => {
      if (pending === attempt) {
        opening = false;
        pending = Promise.resolve();
      }
    });
    return attempt;
  };
}
