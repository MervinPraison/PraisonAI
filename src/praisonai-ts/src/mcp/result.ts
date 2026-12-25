/** What a call of an MCP tool gives to an agent: the same as in the Python SDK. */

interface ContentBlock { type?: string; text?: string; mimeType?: string; uri?: string; resource?: { text?: string; uri?: string } }

/** Text for one block. Pictures and other data become a short marker, so base64 never reaches the prompt. */
function blockText(block: ContentBlock): string {
  if (typeof block.text === 'string') return block.text;
  if (block.resource) return block.resource.text ?? `[resource: ${block.resource.uri ?? ''}]`;
  if (block.type === 'resource_link') return `[resource_link: ${block.uri ?? ''}]`;
  return `[${block.type}: ${block.mimeType ?? 'unknown'}]`;
}

const BLOCK_TYPES = ['text', 'image', 'audio', 'resource', 'resource_link'];

/** True for the result of an MCP `tools/call`. */
export function isToolCallResult(value: any): boolean {
  return Array.isArray(value?.content) && (value.isError === true
    || (value.content.length > 0 && value.content.every((block: any) => BLOCK_TYPES.includes(block?.type))));
}

const hasText = (block: ContentBlock) => Boolean((block.text ?? block.resource?.text)?.trim());

/** Whether `text` is only the JSON of `value`, as the MCP specification asks servers to send it. */
function isJsonOf(text: string, value: unknown): boolean {
  try {
    return JSON.stringify(JSON.parse(text)) === JSON.stringify(value);
  } catch {
    return false;
  }
}

/**
 * The text of every block. The structured content instead when there is no text,
 * or when the text only repeats it. Throws when the server says that the tool failed.
 */
export function toolCallOutput(name: string, result: any): any {
  const text = Array.isArray(result?.content) ? result.content.map(blockText).join('\n') : '';
  if (result?.isError) throw new Error(text.trim() || `MCP tool '${name}' reported an error`);
  const structured = result?.structuredContent;
  if (structured && (!result.content?.some(hasText) || isJsonOf(text, structured))) return structured;
  return Array.isArray(result?.content) && result.content.length > 0 ? text : result;
}
