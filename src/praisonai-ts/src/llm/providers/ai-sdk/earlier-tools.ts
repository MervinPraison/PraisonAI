/**
 * A `fetch` for `@ai-sdk/anthropic`. Claude refuses earlier tool rounds in a request
 * without tools, and the package sends none with an object, or when none may be called.
 * As in our own client, the request then names the tools they used, not to be called.
 */
export function withEarlierTools(fetchImpl: typeof fetch): typeof fetch {
  return (input, init) => {
    if (typeof init?.body !== 'string' || !init.body.includes('"tool_use"')) return fetchImpl(input, init);
    const body = JSON.parse(init.body);
    const used = new Set((body.messages ?? []).flatMap(({ content }: any) =>
      (Array.isArray(content) ? content : []).flatMap(({ type, name }) => (type === 'tool_use' ? [name] : []))));
    if (used.size === 0 || body.tools?.length) return fetchImpl(input, init);
    const tools = [...used].map((name) => ({ name, input_schema: { type: 'object', properties: {} } }));
    return fetchImpl(input, { ...init, body: JSON.stringify({ ...body, tools, tool_choice: { type: 'none' } }) });
  };
}
