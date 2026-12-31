/** What a call of an MCP tool gives to an agent: the same as in the Python SDK. */
import type { ToolContext } from '../tools/decorator';
import { isBase64Data } from '../llm/providers/image-parts';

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
  block?.type === 'image' && typeof block.data === 'string' && isBase64Data(block.data);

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
 * The pictures go to `addPicture`, for a caller that can show them; the text is the same without it.
 */
export function toolCallOutput(name: string, result: any, addPicture?: ToolContext['addPicture']): any {
  const text = Array.isArray(result?.content) ? result.content.map(blockText).join('\n') : '';
  if (result?.isError) throw new Error(text.trim() || `MCP tool '${name}' reported an error`);
  const structured = result?.structuredContent;
  if (addPicture) {
    for (const block of Array.isArray(result?.content) ? result.content : []) {
      if (isPicture(block)) addPicture({ type: 'image', data: block.data, mimeType: block.mimeType });
    }
  }
  if (structured && (!result.content?.some(hasText) || isJsonOf(text, structured))) return structured;
  return Array.isArray(result?.content) && result.content.length > 0 ? text : result;
}
