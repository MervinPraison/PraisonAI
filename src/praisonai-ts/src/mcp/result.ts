/** What a call of an MCP tool gives to an agent: the same as in the Python SDK. */

interface ContentBlock { type?: string; text?: string; data?: unknown; mimeType?: string; uri?: string; resource?: { text?: string; uri?: string } }

/** Text for one block. Pictures and other data become a short marker, so base64 never reaches the prompt as text. */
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

/** A picture block with data that can be read; any other stays a short marker. */
const isPicture = (block: ContentBlock) =>
  block?.type === 'image' && typeof block.data === 'string' && /^[A-Za-z0-9+/\s]+={0,2}\s*$/.test(block.data);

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
 * With `pictures`, for a caller that can show them (`ToolContext.pictures`), a result
 * with pictures is a list of text and image parts.
 */
export function toolCallOutput(name: string, result: any, pictures = false): any {
  const text = Array.isArray(result?.content) ? result.content.map(blockText).join('\n') : '';
  if (result?.isError) throw new Error(text.trim() || `MCP tool '${name}' reported an error`);
  const structured = result?.structuredContent;
  if (pictures && result?.content?.some(isPicture)) {
    const parts = result.content.map((block: ContentBlock) =>
      (isPicture(block) ? { type: 'image', data: block.data, mimeType: block.mimeType } : { type: 'text', text: blockText(block) }));
    return structured && !result.content.some(hasText) ? [{ type: 'text', text: JSON.stringify(structured) }, ...parts] : parts;
  }
  if (structured && (!result.content?.some(hasText) || isJsonOf(text, structured))) return structured;
  return Array.isArray(result?.content) && result.content.length > 0 ? text : result;
}
