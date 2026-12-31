/**
 * The two ways to a model, behind one `ask()`: a provider (`LLMProvider`: the AI
 * SDK, the native clients, a model object) and OpenAI's own service. What only
 * one of them needs is here, so the loop never asks which one it has.
 */
import type { OpenAIService, ResponseFormat } from '../../llm/openai-service';
import type { GenerateObjectOptions, GenerateTextOptions, LLMProvider, ToolDefinition } from '../../llm/providers/types';
import { withObjectRoot } from '../../schema/object-root';
import { isSchemaObject, jsonSchemaOf } from '../../schema/to-json-schema';
import type { HookedChunk } from '../features/agent-hooks';
import type { LoopMessage, LoopToolCall, ModelPort, ModelReply, ModelRequest } from './types';

// -------------------------------------------------------------------- provider

/** `{ type: 'function', function: {...} }` as the flat definition that providers take. A flat one stays as it is. */
export function flatTools(tools: readonly any[] = []): ToolDefinition[] {
  return tools.map((tool) => {
    const { name, description, parameters } = tool?.type === 'function' && tool.function ? tool.function : tool;
    return { name, description, parameters };
  });
}

/** `checksSchemas`: the provider checks an answer against a schema object (zod and the like) itself, as the AI SDK does. */
export function providerPort(provider: LLMProvider, { checksSchemas = false } = {}): ModelPort {
  return {
    ask: (request) => (request.schema ? askForObject(provider, request, checksSchemas) : askForText(provider, request)),
  };
}

async function askForText(provider: LLMProvider, request: ModelRequest): Promise<ModelReply> {
  const { messages, tools, toolChoice = 'auto', temperature, signal, onToken } = request;
  const options = {
    messages,
    temperature,
    signal,
    ...(tools?.length && { tools: flatTools(tools), toolChoice }),
  } as GenerateTextOptions;
  let shown = false;
  try {
    if (!onToken) {
      const { text, toolCalls, finishReason } = await provider.generateText(options);
      return { text: text ?? '', toolCalls: toolCalls as LoopToolCall[] | undefined, finishReason };
    }
    const reply: ModelReply = { text: '' };
    for await (const chunk of await provider.streamText(options)) {
      if (chunk.finishReason) reply.finishReason = chunk.finishReason;
      if (chunk.text) {
        shown = true;
        onToken(chunk.text);
        reply.text += chunk.text;
      }
      reply.text = (chunk as HookedChunk).replacesText ?? reply.text;
      if (chunk.toolCalls?.length) (reply.toolCalls ??= []).push(...(chunk.toolCalls as LoopToolCall[]));
    }
    return reply;
  } catch (error) {
    // `ai` 7 refuses a reply that calls a tool when none may run. In the last request its text still counts.
    const refused = (error as { cause?: { name?: string; content?: { type: string; text?: string }[] } })?.cause;
    if (!request.wrapUp || refused?.name !== 'AI_ToolChoiceViolationError') throw error;
    const text = (refused.content ?? []).map((part) => (part.type === 'text' ? part.text : '')).join('');
    if (!shown && text) onToken?.(text);
    return { text };
  }
}

/** The structured answer as text. One that is no JSON comes back as it is, for the check of the answer to reject. */
async function askForObject(provider: LLMProvider, request: ModelRequest, checksSchemas: boolean): Promise<ModelReply> {
  const { schema, temperature, signal } = request;
  // Without the draft of the answer: Claude refuses a structured request that ends with an assistant message.
  const messages = draftOf(request.messages) === undefined ? request.messages : request.messages.slice(0, -1);
  try {
    const { object } = await provider.generateObject({ messages, schema, temperature, signal } as GenerateObjectOptions);
    const decoded = typeof object === 'string';
    // What the AI SDK has checked it also parsed: that need not fit the schema again.
    return { text: decoded ? object : JSON.stringify(object) ?? '', decoded, fits: checksSchemas && isSchemaObject(schema) };
  } catch (error) {
    const { code, partialText } = error as { code?: string; partialText?: string };
    if (code !== 'INVALID_OUTPUT' || partialText === undefined) throw error;
    return { text: partialText };
  }
}

/** The answer that the conversation already ends with. */
function draftOf(messages: readonly LoopMessage[]): string | undefined {
  const last = messages[messages.length - 1];
  return last?.role === 'assistant' ? String(last.content ?? '') : undefined;
}

// -------------------------------------------------------------- OpenAI service

/** How Chat Completions is asked for an answer that fits `schema`. */
export function responseFormat(schema: Record<string, any>, name: string): Extract<ResponseFormat, { type: 'json_schema' }> {
  return { type: 'json_schema', json_schema: { name, schema: jsonSchemaOf(schema) } };
}

/** `schemaName` names the schema of a structured answer in the request. */
export function servicePort(service: OpenAIService, schemaName = 'response'): ModelPort {
  return {
    async ask({ messages: sent, tools, toolChoice, schema, temperature, signal, onToken, watchObject, mayBeEmpty }) {
      const messages = sent as any[];
      let finishReason: string | undefined;
      const onFinish = (reason: string) => { finishReason = reason; };

      if (onToken && !tools && !schema) {
        const text = await service.streamChat(messages, temperature, onToken, signal, onFinish);
        return { text, finishReason };
      }
      if (!tools && !schema && !mayBeEmpty && isOnePrompt(sent)) {
        const system = messages.length > 1 ? messages[0].content : '';
        const text = await service.generateText(
          messages[messages.length - 1].content, system, temperature, undefined, undefined, undefined, signal, onFinish,
        );
        return { text, finishReason };
      }
      const format = schema && responseFormat(schema, schemaName);
      // The pieces of an answer that is no object come with a wrapper around them, which only `watchObject` takes off.
      const show = format && (!tools || withObjectRoot(format.json_schema.schema).wrapped) ? undefined : onToken;
      const watch = format && await watchObject?.();
      const listen = show && watch ? (piece: string) => { show(piece); watch(piece); } : show ?? watch;
      const { content, tool_calls: toolCalls, finishReason: reason } = listen
        ? await service.streamChatWithTools(messages, temperature, tools, listen, toolChoice, format, signal)
        : await service.generateChat(messages, temperature, tools, toolChoice, format, signal);
      // OpenAI takes the draft along with the schema. A server that has nothing to add to it leaves it as the answer.
      return { text: content || (schema && draftOf(sent)) || '', toolCalls, finishReason: reason };
    },
  };
}

/** Only instructions and a text: for this `generateText` also says why there is no answer. */
function isOnePrompt(messages: readonly LoopMessage[]): boolean {
  const [system, prompt] = messages.length === 1 ? [undefined, messages[0]] : messages;
  return messages.length <= 2 && prompt?.role === 'user' && typeof prompt.content === 'string'
    && (!system || (system.role === 'system' && typeof system.content === 'string'));
}
