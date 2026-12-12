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

/** Let close interrupt both connection setup and tool discovery. */
export async function discoverMcpTools(
  client: Client, transport: Parameters<Client['connect']>[0], signal: AbortSignal,
) {
  signal.throwIfAborted();
  let cancel!: () => void;
  const closed = new Promise<never>((_, reject) => {
    cancel = () => reject(signal.reason);
    signal.addEventListener('abort', cancel, { once: true });
  });
  try {
    await Promise.race([client.connect(transport), closed]);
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
