/**
 * Collect every page of an MCP `tools/list` result by following `nextCursor`.
 * A repeated cursor ends the loop so a misbehaving server cannot hang the client.
 */
export async function listAllTools<T = any>(
  fetchPage: (params?: { cursor: string }) => Promise<{ tools?: T[]; nextCursor?: string }>
): Promise<T[]> {
  let page = await fetchPage();
  const tools: T[] = [...(page.tools ?? [])];
  const seen = new Set<string>();
  while (page.nextCursor !== undefined && !seen.has(page.nextCursor)) {
    seen.add(page.nextCursor);
    page = await fetchPage({ cursor: page.nextCursor });
    tools.push(...(page.tools ?? []));
  }
  return tools;
}
