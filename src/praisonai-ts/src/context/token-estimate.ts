/**
 * How many tokens a text is, roughly (port of the heuristics in context/tokens.py).
 * Apart from the policy, because every Agent needs these few functions and not the rest.
 */
import type { ContextMessage, ToolSchema } from './policy';

/** ~4 chars per token for ASCII (Python: ASCII_TOKENS_PER_CHAR). */
const ASCII_TOKENS_PER_CHAR = 0.25;
/** CJK and other scripts are denser (Python: NON_ASCII_TOKENS_PER_CHAR). */
const NON_ASCII_TOKENS_PER_CHAR = 1.3;

/**
 * Estimate token count using the character-based heuristic.
 * Python parity with `estimate_tokens_heuristic(text)` in context/tokens.py.
 *
 * @param text - Text to estimate tokens for
 * @returns Estimated token count (0 for empty text, otherwise at least 1)
 */
export function estimateTokensHeuristic(text: string | null | undefined): number {
  if (!text) {
    return 0;
  }
  let total = 0;
  // Iterate by code point, as Python iterates a str.
  for (const char of text) {
    const codePoint = char.codePointAt(0) ?? 0;
    total += codePoint <= 127 ? ASCII_TOKENS_PER_CHAR : NON_ASCII_TOKENS_PER_CHAR;
  }
  return Math.max(1, Math.floor(total));
}

/**
 * Serialise a value the way Python's `json.dumps(value)` does with default
 * arguments: `", "` / `": "` separators and `ensure_ascii=True`. Used so the
 * tool-schema token estimate matches Python's character count.
 */
function pyJsonDumps(value: unknown): string {
  if (value === null || value === undefined) {
    return 'null';
  }
  if (typeof value === 'boolean') {
    return value ? 'true' : 'false';
  }
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) {
      return value > 0 ? 'Infinity' : value < 0 ? '-Infinity' : 'NaN';
    }
    return String(value);
  }
  if (typeof value === 'string') {
    // JSON.stringify handles quoting/escaping; then escape non-ASCII as \uXXXX
    // (UTF-16 code units, matching Python's ensure_ascii surrogate pairs).
    return JSON.stringify(value).replace(/[\u0080-\uffff]/g, (ch) => {
      return '\\u' + ch.charCodeAt(0).toString(16).padStart(4, '0');
    });
  }
  if (Array.isArray(value)) {
    return '[' + value.map(pyJsonDumps).join(', ') + ']';
  }
  if (typeof value === 'object') {
    const entries = Object.entries(value as Record<string, unknown>)
      .filter(([, v]) => typeof v !== 'function' && typeof v !== 'undefined')
      .map(([k, v]) => pyJsonDumps(String(k)) + ': ' + pyJsonDumps(v));
    return '{' + entries.join(', ') + '}';
  }
  // Functions/symbols are not JSON-serialisable in Python either.
  throw new TypeError(`Object of type ${typeof value} is not JSON serializable`);
}

/**
 * Estimate tokens for a single chat message.
 * Python parity with `estimate_message_tokens(message, use_accurate=False)`
 * in context/tokens.py (heuristic mode only).
 *
 * @param message - Message dict with role, content, optional tool_calls, etc.
 * @returns Estimated token count
 */
export function estimateMessageTokens(message: ContextMessage): number {
  // Role overhead (~4 tokens for role markers)
  let total = 4;

  // Content
  const content = message['content'] ?? '';
  if (typeof content === 'string') {
    total += estimateTokensHeuristic(content);
  } else if (Array.isArray(content)) {
    // Multi-part content (text, images, etc.)
    for (const part of content) {
      if (part !== null && typeof part === 'object' && !Array.isArray(part)) {
        if ('text' in part) {
          total += estimateTokensHeuristic(String(part['text']));
        } else if ('type' in part) {
          // Image or other media - estimate based on type
          if (part['type'] === 'image_url') {
            total += 85; // Base image token cost
          } else {
            total += estimateTokensHeuristic(pyJsonDumps(part));
          }
        }
      } else {
        total += estimateTokensHeuristic(String(part));
      }
    }
  }

  // Tool calls
  if ('tool_calls' in message) {
    const toolCalls = message['tool_calls'] ?? [];
    if (Array.isArray(toolCalls)) {
      for (const toolCall of toolCalls) {
        if (toolCall !== null && typeof toolCall === 'object') {
          // Function name and arguments
          const func = toolCall['function'] ?? {};
          total += estimateTokensHeuristic(String(func['name'] ?? ''));
          total += estimateTokensHeuristic(String(func['arguments'] ?? ''));
          total += 10; // Overhead for tool call structure
        }
      }
    }
  }

  // Tool call ID (for tool responses)
  if ('tool_call_id' in message) {
    total += 10;
  }

  // Name field
  if ('name' in message) {
    total += estimateTokensHeuristic(message['name'] == null ? '' : String(message['name']));
  }

  return total;
}

/**
 * Estimate total tokens for a list of messages.
 * Python parity with `estimate_messages_tokens(messages, use_accurate=False)`
 * in context/tokens.py.
 *
 * @param messages - List of message dicts
 * @returns Total estimated token count
 */
export function estimateMessagesTokens(messages: ContextMessage[] | null | undefined): number {
  if (!messages || messages.length === 0) {
    return 0;
  }
  let total = 0;
  for (const msg of messages) {
    total += estimateMessageTokens(msg);
  }
  // Add overhead for message array structure
  total += 3; // Array markers
  return total;
}

/**
 * Estimate tokens for tool/function schemas.
 * Python parity with `estimate_tool_schema_tokens(tools, use_accurate=False)`
 * in context/tokens.py.
 *
 * @param tools - List of tool definitions
 * @returns Estimated token count
 */
export function estimateToolSchemaTokens(tools: ToolSchema[] | null | undefined): number {
  if (!tools || tools.length === 0) {
    return 0;
  }
  // Serialize tools to JSON and estimate
  try {
    return estimateTokensHeuristic(pyJsonDumps(tools));
  } catch {
    // Fallback: estimate per-tool
    let total = 0;
    for (const tool of tools) {
      if (tool !== null && typeof tool === 'object') {
        try {
          total += estimateTokensHeuristic(pyJsonDumps(tool));
        } catch {
          total += 100;
        }
      } else {
        total += 100; // Default estimate per tool
      }
    }
    return total;
  }
}
