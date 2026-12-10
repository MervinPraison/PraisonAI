import type { Client } from '@modelcontextprotocol/sdk/client/index.js';
import type { AnySchema, SchemaOutput } from '@modelcontextprotocol/sdk/server/zod-compat.js';
import type { RequestOptions } from '@modelcontextprotocol/sdk/shared/protocol.js';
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
  class ToolDiscoveryClient extends ClientClass {
    override async request<T extends AnySchema>(
      request: Parameters<Client['request']>[0],
      schema: T,
      options?: RequestOptions,
    ): Promise<SchemaOutput<T>> {
      const first = await super.request(request, schema, options);
      if (request.method !== 'tools/list' || request.params?.cursor !== undefined) {
        return first;
      }

      const page = first as ToolPage<Tool>;
      const tools = await listAllTools(page, async cursor => await super.request(
        { ...request, params: { ...request.params, cursor } }, schema, options,
      ) as ToolPage<Tool>);
      return { ...page, tools, nextCursor: undefined } as SchemaOutput<T>;
    }
  }

  return new ToolDiscoveryClient(info);
}
