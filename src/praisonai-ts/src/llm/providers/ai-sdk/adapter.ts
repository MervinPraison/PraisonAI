/**
 * AI SDK Adapter
 * 
 * Converts between praisonai-ts message/tool formats and AI SDK formats.
 * Handles prompt construction, tool definitions, and result parsing.
 */

import type { Message, ToolDefinition, ToolCall, GenerateTextResult, TokenUsage as PraisonTokenUsage } from '../types';
import type { 
  AISDKToolDefinition, 
  AISDKToolCall, 
  AISDKToolResult,
  TokenUsage,
  FinishReason,
  PraisonStreamChunk
} from './types';
import { isSchemaObject } from '../../../schema/to-json-schema';
import { toolCallInput } from '../../tool-arguments';
import { pictureOf, withoutEmptyText } from '../image-parts';
import { schemaFor } from '../schema-rules';
import { claudeUsage, tokenUsage } from '../usage';
import { importAISDK } from './import-ai';

/**
 * AI SDK prompt message types (simplified for compatibility)
 */
export interface AISDKSystemMessage {
  role: 'system';
  content: string;
}

export interface AISDKUserMessage {
  role: 'user';
  content: Array<
    | { type: 'text'; text: string }
    | { type: 'image'; image: string; providerOptions?: Record<string, Record<string, unknown>> }
  >;
}

export interface AISDKAssistantMessage {
  role: 'assistant';
  content: Array<
    | { type: 'text'; text: string } | { type: 'reasoning'; text: string }
    | { type: 'tool-call'; toolCallId: string; toolName: string; args: unknown; input: unknown }
  >;
}

export interface AISDKToolMessage {
  role: 'tool';
  content: Array<{
    type: 'tool-result';
    toolCallId: string;
    toolName: string;
    result: unknown;
    output: { type: 'text'; value: string } | { type: 'json'; value: unknown };
  }>;
}

export type AISDKMessage = 
  | AISDKSystemMessage 
  | AISDKUserMessage 
  | AISDKAssistantMessage 
  | AISDKToolMessage;

/** Text, or the text and pictures of a turn with attachments. */
function toAISDKUserContent(content: unknown): AISDKUserMessage['content'] {
  if (!Array.isArray(content)) return [{ type: 'text', text: (content as string) || '' }];
  return withoutEmptyText(content).map(part => {
    const picture = pictureOf(part);
    return picture
      ? {
          type: 'image',
          image: picture.url,
          ...(picture.detail ? { providerOptions: { openai: { imageDetail: picture.detail } } } : {}),
        }
      : part;
  });
}

/**
 * Convert praisonai-ts messages to AI SDK prompt format
 *
 * @param reasoningOf - What the model thought before a message, to send back with it
 */
export function toAISDKPrompt(messages: Message[], reasoningOf?: (message: Message) => string | undefined): AISDKMessage[] {
  return messages.map(msg => {
    const thought = msg.role === 'assistant' ? reasoningOf?.(msg) : undefined;
    const thoughts = thought ? [{ type: 'reasoning' as const, text: thought }] : [];
    switch (msg.role) {
      case 'system':
        return {
          role: 'system' as const,
          content: msg.content || ''
        };
        
      case 'user':
        return {
          role: 'user' as const,
          content: toAISDKUserContent(msg.content)
        };
        
      case 'assistant':
        if (msg.tool_calls && msg.tool_calls.length > 0) {
          // `args`/`result` are the ai@4 field names, `input`/`output` the
          // ai@5+ ones; both are sent so either major accepts the follow-up.
          return {
            role: 'assistant' as const,
            content: [
              ...thoughts,
              ...(msg.content ? [{ type: 'text' as const, text: msg.content }] : []),
              ...msg.tool_calls.map(tc => {
                const args = toolCallInput(tc.function.arguments);
                return {
                  type: 'tool-call' as const,
                  toolCallId: tc.id,
                  toolName: tc.function.name,
                  args,
                  input: args
                };
              })
            ]
          };
        }
        return {
          role: 'assistant' as const,
          content: [...thoughts, { type: 'text' as const, text: msg.content || '' }]
        };
        
      case 'tool': {
        const result = safeParseJSON(msg.content || '');
        return {
          role: 'tool' as const,
          content: [{
            type: 'tool-result' as const,
            toolCallId: msg.tool_call_id || '',
            toolName: msg.name || '',
            result,
            output: typeof result === 'string'
              ? { type: 'text' as const, value: result }
              : { type: 'json' as const, value: result }
          }]
        };
      }
        
      default:
        // Fallback to user message for unknown roles
        return {
          role: 'user' as const,
          content: [{ type: 'text' as const, text: msg.content || '' }]
        };
    }
  });
}

/**
 * The AI SDK takes zod and other schema objects as they are, but fails on a
 * plain JSON Schema unless its own `jsonSchema()` wraps it.
 */
export function toAISDKSchema(schema: any, ai: { jsonSchema?: (schema: any) => unknown }): unknown {
  const isPlain = !!schema && typeof schema === 'object' && !isSchemaObject(schema)
    && !('jsonSchema' in schema) && typeof schema.parse !== 'function' && typeof schema.validate !== 'function';
  return isPlain && ai.jsonSchema ? ai.jsonSchema(schema) : schema;
}

/**
 * Convert praisonai-ts tool definitions to AI SDK format
 * AI SDK expects tools created with the tool() helper from @ai-sdk/provider-utils
 */
export async function toAISDKTools(tools: ToolDefinition[]): Promise<Record<string, any>> {
  const result: Record<string, any> = {};
  
  // The tool()/jsonSchema() helpers live in the `ai` package (they were never
  // exported by @ai-sdk/provider-utils v2). Try `ai` first, then fall back to
  // provider-utils for older setups, tolerating neither being present.
  let toolHelper: any;
  let jsonSchemaHelper: any;
  try {
    const aiPkg: any = await importAISDK();
    toolHelper = aiPkg.tool ?? null;
    jsonSchemaHelper = aiPkg.jsonSchema ?? null;
  } catch {
    toolHelper = null;
    jsonSchemaHelper = null;
  }
  if (!toolHelper || !jsonSchemaHelper) {
    try {
      const names = ['@ai-sdk/provider-utils']; // not a plain string, see importAISDK()
      const providerUtils: any = await import(/* webpackIgnore: true */ /* turbopackIgnore: true */ /* @vite-ignore */ names[0]);
      toolHelper = toolHelper ?? providerUtils.tool ?? null;
      jsonSchemaHelper = jsonSchemaHelper ?? providerUtils.jsonSchema ?? null;
    } catch {
      /* keep nulls — loop below falls back to plain schema objects */
    }
  }
  
  for (const toolDef of tools) {
    // Build a proper JSON Schema for the tool parameters
    const params = toolDef.parameters || {};
    const isZod = typeof params.parse === 'function';
    const schema = {
      // Keep every keyword the tool declared ($defs, descriptions, ...).
      ...(isZod ? {} : params),
      type: 'object' as const,
      properties: params.properties || {},
      required: params.required || [],
    };
    
    // `parameters` is the ai@4 field name, `inputSchema` the ai@5+ one; each
    // major ignores the other, and without its own the model sees no inputs.
    if (toolHelper && jsonSchemaHelper) {
      // Use AI SDK's tool() helper for proper tool creation
      const inputSchema = jsonSchemaHelper(schema);
      result[toolDef.name] = toolHelper({
        description: toolDef.description || '',
        parameters: inputSchema,
        inputSchema,
      });
    } else {
      // Fallback format - create tool-like object manually
      result[toolDef.name] = {
        description: toolDef.description || '',
        parameters: schema,
        inputSchema: schema,
      };
    }
  }
  
  return result;
}

/**
 * Convert AI SDK tool call to praisonai-ts format
 */
export function fromAISDKToolCall(toolCall: AISDKToolCall): ToolCall {
  // ai@4 calls it `args`, ai@5+ `input`.
  const args = toolCall.args ?? toolCall.input ?? {};
  return {
    id: toolCall.toolCallId,
    type: 'function',
    function: {
      name: toolCall.toolName,
      arguments: typeof args === 'string' ? args : JSON.stringify(args)
    }
  };
}

/**
 * Convert praisonai-ts tool result to AI SDK format
 */
export function toAISDKToolResult(
  toolCallId: string,
  toolName: string,
  result: unknown
): AISDKToolResult {
  return {
    toolCallId,
    toolName,
    result
  };
}

/**
 * Extract text content from AI SDK response content
 */
export function extractTextFromContent(content: unknown[]): string {
  if (!Array.isArray(content)) {
    return '';
  }
  
  return content
    .filter((part): part is { type: 'text'; text: string } => 
      typeof part === 'object' && 
      part !== null && 
      'type' in part && 
      part.type === 'text' &&
      'text' in part
    )
    .map(part => part.text)
    .join('');
}

/**
 * Extract tool calls from AI SDK response content
 */
export function extractToolCallsFromContent(content: unknown[]): ToolCall[] {
  if (!Array.isArray(content)) {
    return [];
  }
  
  return content
    .filter((part): part is { type: 'tool-call'; toolCallId: string; toolName: string; args?: unknown; input?: unknown } =>
      typeof part === 'object' &&
      part !== null &&
      'type' in part &&
      part.type === 'tool-call'
    )
    .map(part => fromAISDKToolCall({
      toolCallId: part.toolCallId,
      toolName: part.toolName,
      args: part.args ?? part.input
    }));
}

/**
 * Normalize AI SDK usage to praisonai-ts token counts. AI SDK v5+ reports
 * `inputTokens`/`outputTokens`; v4 reported `promptTokens`/`completionTokens`.
 * The model objects of v6+ give each count as `{ total, ... }`.
 *
 * Before v6 the packages for Claude and Bedrock count the cache apart from the input, as
 * their servers do, and name what was written there only in `metadata`, the `providerMetadata`.
 */
export function toPraisonUsage(usage: any, metadata?: any): PraisonTokenUsage | undefined {
  if (!usage) return undefined;
  const num = (v: any): number => (typeof v === 'number' && Number.isFinite(v) ? v : v?.total ? num(v.total) : 0);
  // ai 5 has `cachedInputTokens`, ai 6 and 7 `inputTokenDetails`, and their model objects `inputTokens: { cacheRead }`.
  const { inputTokens: read, outputTokens: written, inputTokenDetails: details } = usage;
  const own = metadata?.anthropic ?? metadata?.bedrock;
  const input = num(read ?? usage.promptTokens);
  const cachedTokens = num(read?.cacheRead ?? details?.cacheReadTokens ?? usage.cachedInputTokens ?? own?.cacheReadInputTokens);
  const cacheWriteTokens = num(read?.cacheWrite ?? details?.cacheWriteTokens ?? own?.cacheCreationInputTokens ?? own?.usage?.cacheWriteInputTokens);
  // v6+ says how much was not cached. A gateway may have added the cache already.
  const apart = own && (read?.noCache ?? details?.noCacheTokens) === undefined
    && !(own.usage?.input_tokens !== undefined && input === claudeUsage(own.usage).promptTokens);
  return tokenUsage(input + (apart ? cachedTokens + cacheWriteTokens : 0), num(written ?? usage.completionTokens), {
    cachedTokens,
    cacheWriteTokens,
    reasoningTokens: num(written?.reasoning ?? usage.outputTokenDetails?.reasoningTokens ?? usage.reasoningTokens),
  });
}

/** Puts `marks` on the instructions and on the last message: up to there the next request says the same. */
export function markForCache(prompt: ReadonlyArray<Record<string, any>>, marks: Record<string, object>, key = 'providerOptions'): void {
  for (const index of new Set([prompt.map(({ role }) => role).lastIndexOf('system'), prompt.length - 1])) {
    const message = prompt[index];
    if (message) message[key] = { ...message[key], ...marks };
  }
}

/** `messages` with one more line at the end of the instructions. */
export function withInstruction(messages: Message[], text: string): Message[] {
  const last = messages.map((message) => message.role).lastIndexOf('system');
  if (last < 0) return [{ role: 'system', content: text }, ...messages];
  return messages.map((message, index) => (index === last ? { ...message, content: `${message.content}\n\n${text}` } : message));
}

/** Whether `modelId` is a Claude that cannot take `schema`. The package passes on what Claude then refuses, such as a map or a schema within itself. */
export const claudeRefuses = (modelId: string, schema: object): boolean => /claude/i.test(modelId) && !schemaFor('claude', schema);

/** `messages` with `schema` in the instructions, for a model that cannot take it in another way. */
export function withSchema(messages: Message[], schema: object): Message[] {
  const system = messages.filter((m) => m.role === 'system').map((m) => m.content);
  const content = [...system, `Respond only with JSON that matches this schema:\n${JSON.stringify(schema)}`].join('\n\n');
  return [{ role: 'system', content }, ...messages.filter((m) => m.role !== 'system')];
}

/**
 * Convert AI SDK generate result to praisonai-ts format
 */
export function fromAISDKResult(result: {
  text?: string;
  content?: unknown[];
  toolCalls?: AISDKToolCall[];
  usage?: { promptTokens: number; completionTokens: number };
  providerMetadata?: unknown;
  finishReason?: string;
}): GenerateTextResult {
  // Extract text from content or use text directly
  let text = result.text || '';
  if (!text && result.content) {
    text = extractTextFromContent(result.content);
  }
  
  // Extract tool calls
  let toolCalls: ToolCall[] = [];
  if (result.toolCalls && result.toolCalls.length > 0) {
    toolCalls = result.toolCalls.map(fromAISDKToolCall);
  } else if (result.content) {
    toolCalls = extractToolCallsFromContent(result.content);
  }
  
  // Map usage - provide defaults if not available
  const usage: PraisonTokenUsage = toPraisonUsage(result.usage, result.providerMetadata) ?? {
    promptTokens: 0,
    completionTokens: 0,
    totalTokens: 0
  };
  
  // Map finish reason to praisonai-ts format
  const finishReason = mapFinishReasonToProvider(result.finishReason);
  
  return {
    text,
    toolCalls: toolCalls.length > 0 ? toolCalls : undefined,
    usage,
    finishReason,
    raw: result
  };
}

/**
 * Map AI SDK finish reason to internal format
 */
export function mapFinishReason(reason?: string): FinishReason {
  if (!reason) return 'unknown';
  
  switch (reason.toLowerCase()) {
    case 'stop':
    case 'end_turn':
    case 'end':
      return 'stop';
    case 'length':
    case 'max_tokens':
      return 'length';
    case 'tool_calls':
    case 'tool-calls':
    case 'function_call':
      return 'tool-calls';
    case 'content_filter':
    case 'content-filter':
      return 'content-filter';
    case 'error':
      return 'error';
    case 'cancelled':
    case 'canceled':
      return 'cancelled';
    default:
      return 'unknown';
  }
}

/**
 * Map AI SDK finish reason to praisonai-ts provider format
 * Uses underscore format for tool_calls as expected by GenerateTextResult
 */
export function mapFinishReasonToProvider(reason?: string): 'stop' | 'length' | 'tool_calls' | 'content_filter' | 'error' {
  if (!reason) return 'stop';
  
  switch (reason.toLowerCase()) {
    case 'stop':
    case 'end_turn':
    case 'end':
      return 'stop';
    case 'length':
    case 'max_tokens':
      return 'length';
    case 'tool_calls':
    case 'tool-calls':
    case 'function_call':
      return 'tool_calls';
    case 'content_filter':
    case 'content-filter':
      return 'content_filter';
    case 'error':
    case 'cancelled':
    case 'canceled':
    default:
      return 'error';
  }
}

/**
 * Convert AI SDK stream chunk to praisonai-ts format
 */
export function fromAISDKStreamChunk(chunk: {
  type: string;
  textDelta?: string;
  toolCallId?: string;
  toolName?: string;
  argsTextDelta?: string;
  args?: unknown;
  input?: unknown;
  finishReason?: string;
  usage?: { promptTokens: number; completionTokens: number };
  providerMetadata?: unknown;
}): PraisonStreamChunk | null {
  switch (chunk.type) {
    case 'text-delta':
      if (chunk.textDelta) {
        return { type: 'text', text: chunk.textDelta };
      }
      return null;
      
    case 'tool-call':
      if (chunk.toolCallId && chunk.toolName) {
        return {
          type: 'tool-call-end',
          toolCallId: chunk.toolCallId,
          args: chunk.args ?? chunk.input
        };
      }
      return null;
      
    case 'tool-call-streaming-start':
      if (chunk.toolCallId && chunk.toolName) {
        return {
          type: 'tool-call-start',
          toolCallId: chunk.toolCallId,
          toolName: chunk.toolName
        };
      }
      return null;
      
    case 'tool-call-delta':
      if (chunk.toolCallId && chunk.argsTextDelta) {
        return {
          type: 'tool-call-delta',
          toolCallId: chunk.toolCallId,
          argsTextDelta: chunk.argsTextDelta
        };
      }
      return null;
      
    case 'finish':
    case 'step-finish':
      return {
        type: 'finish',
        finishReason: mapFinishReason(chunk.finishReason),
        usage: toPraisonUsage(chunk.usage, chunk.providerMetadata)
      };
      
    default:
      return null;
  }
}

/**
 * Map praisonai-ts tool choice to AI SDK format
 */
export function toAISDKToolChoice(
  toolChoice?: 'auto' | 'none' | 'required' | { type: 'tool'; toolName: string } | { type: 'function'; function: { name: string } }
): 'auto' | 'none' | 'required' | { type: 'tool'; toolName: string } | undefined {
  if (typeof toolChoice === 'object' && 'function' in toolChoice) return { type: 'tool', toolName: toolChoice.function.name };
  return toolChoice || undefined;
}

/**
 * Safely parse JSON, returning the original string if parsing fails
 */
function safeParseJSON(str: string): unknown {
  if (typeof str !== 'string') {
    return str;
  }
  
  try {
    return JSON.parse(str);
  } catch {
    return str;
  }
}

/**
 * Create a simple prompt from a string
 */
export function createSimplePrompt(prompt: string, systemPrompt?: string): AISDKMessage[] {
  const messages: AISDKMessage[] = [];
  
  if (systemPrompt) {
    messages.push({
      role: 'system',
      content: systemPrompt
    });
  }
  
  messages.push({
    role: 'user',
    content: [{ type: 'text', text: prompt }]
  });
  
  return messages;
}
