/**
 * OpenAI Provider - Implementation for OpenAI API
 */

import type { ChatCompletionChunk, ChatCompletionMessageParam, ChatCompletionTool } from 'openai/resources/chat/completions';
import { buildOpenAIClientOptions, isOpenAIHost, resolveOpenAIApiKey } from '../openaiClientOptions';
import { openaiSettings, withOpenAISettings } from '../openai-settings';
import {
  openaiSamplingParams,
  openaiTokenLimitParam,
  isUnverifiedStreamError,
  openCountedStream,
  warnUnverifiedStreamFallback,
} from '../openai-service';
import { isSchemaObject, jsonSchemaOf } from '../../schema/to-json-schema';
import { unwrappedText, withObjectRoot } from '../../schema/object-root';
import { BaseProvider } from './base';
import { toOpenAIContent } from './image-parts';
import { checkModelRequest } from '../../model-harness/guard';
import { spokenText } from '../answer-outcome';
import { fitsStrictMode } from './schema-rules';
import { openaiUsage } from './usage';
import { OpenAIFetchClient, type ChatClient } from '../openai-fetch';
import { createChat } from '../chat-request';
import { ToolCallCollector } from '../tool-call-collector';
import { openAIToolCalls } from '../tool-arguments';
import type {
  ProviderConfig,
  GenerateTextOptions,
  GenerateTextResult,
  StreamTextOptions,
  StreamChunk,
  GenerateObjectOptions,
  GenerateObjectResult,
  Message,
  ToolDefinition,
} from './types';

export class OpenAIProvider extends BaseProvider {
  readonly providerId = 'openai';
  private client: ChatClient;
  private unverifiedStreamWarned = new Set<string>();

  constructor(modelId: string, config: ProviderConfig = {}) {
    super(modelId, config);
    this.client = new OpenAIFetchClient(buildOpenAIClientOptions(
      {
        apiKey: resolveOpenAIApiKey(config.apiKey, config.baseUrl),
        baseURL: config.baseUrl,
        api: config.api,
        timeout: config.timeout || 600_000,
      },
      { fetch: config.fetch, dangerouslyAllowBrowser: config.dangerouslyAllowBrowser }
    ));
  }

  async generateText(options: GenerateTextOptions): Promise<GenerateTextResult> {
    return this.withRetry(async () => {
      const response = await createChat(this.client, this.requestBody(options), { signal: options.signal, maxRetries: 0 });

      const choice = response.choices[0];
      const message = choice.message;

      return {
        text: spokenText(message),
        toolCalls: message.tool_calls?.map(tc => ({
          id: tc.id,
          type: 'function' as const,
          function: {
            name: tc.function.name,
            arguments: tc.function.arguments,
          },
        })),
        usage: openaiUsage(response.usage),
        finishReason: this.mapFinishReason(choice.finish_reason),
        raw: response,
      };
    }, undefined, options.signal);
  }

  async streamText(options: StreamTextOptions): Promise<AsyncIterable<StreamChunk>> {
    const self = this;
    
    return this.whole({
      async *[Symbol.asyncIterator]() {
        checkModelRequest(self.modelId);
        let stream: AsyncIterable<ChatCompletionChunk>;
        try {
          ({ stream } = await openCountedStream(self.client, self.requestBody(options), { signal: options.signal, maxRetries: self.config.maxRetries }));
        } catch (err) {
          if (!isUnverifiedStreamError(err)) throw err;
          await warnUnverifiedStreamFallback(self.modelId, self.unverifiedStreamWarned);
          const result = await self.generateText(options);
          if (result.text && options.onToken) {
            options.onToken(result.text);
          }
          yield {
            ...(result.text ? { text: result.text } : {}),
            toolCalls: result.toolCalls && result.toolCalls.length > 0 ? result.toolCalls : undefined,
            usage: result.usage,
            finishReason: result.finishReason,
          };
          return;
        }

        const toolCalls = new ToolCallCollector();
        let usageSent = false;
        let latestUsage: StreamChunk['usage'];
        
        for await (const chunk of stream) {
          // The chunk with the usage has no choice, and on some servers no `choices`.
          const choice = chunk.choices?.[0];
          const delta = choice?.delta;
          
          const text = spokenText(delta);
          if (text) {
            options.onToken?.(text);
            yield { text };
          }
          
          for (const piece of delta?.tool_calls ?? []) toolCalls.add(piece);
          
          const finishReason = choice?.finish_reason;
          if (!usageSent && chunk.usage) {
            latestUsage = openaiUsage(chunk.usage);
          }
          const hasTerminalUsage = chunk.usage && (finishReason || !choice);
          const usage = !usageSent && hasTerminalUsage ? latestUsage : undefined;
          if (usage) usageSent = true;
          if (finishReason) {
            const ordered = toolCalls.list();
            yield {
              finishReason,
              toolCalls: ordered.length > 0 ? ordered : undefined,
              usage,
            };
          } else if (usage) {
            // With include_usage the API sends usage in a final chunk whose
            // `choices` is empty, after the finish_reason chunk.
            yield { usage };
          }
        }
        if (!usageSent && latestUsage) yield { usage: latestUsage };
      },
    }, options.signal);
  }

  async generateObject<T = any>(options: GenerateObjectOptions<T>): Promise<GenerateObjectResult<T>> {
    const asked = jsonSchemaOf(options.schema);
    const { schema, wrapped } = withObjectRoot(asked);
    return this.withRetry(async () => {
      const response = await createChat(this.client, {
        ...this.requestBody(options),
        response_format: {
          type: 'json_schema',
          json_schema: { name: 'response', schema, strict: !isSchemaObject(options.schema) && fitsStrictMode(asked) },
        },
      }, { signal: options.signal, maxRetries: 0 });

      const { message, finish_reason: reason } = response.choices[0];
      const refused = message.refusal ? 'content_filter' : this.mapFinishReason(reason);
      const answer = spokenText(message) || (refused === 'length' ? '' : '{}');
      const usage = openaiUsage(response.usage);
      return {
        object: await this.objectIn<T>(wrapped ? unwrappedText(answer) : answer, refused, options.schema, usage),
        usage,
        raw: response,
      };
    }, options.maxRetries, options.signal);
  }

  /** The same request for a whole answer, a streamed one and a structured one. */
  private requestBody(options: GenerateTextOptions | GenerateObjectOptions): Record<string, any> {
    const { tools: given, toolChoice } = options as GenerateTextOptions;
    const tools = given && this.formatTools(given);
    const { baseURL } = this.client;
    return withOpenAISettings({
      model: this.modelId,
      messages: this.formatMessages(options.messages),
      ...openaiSamplingParams(this.modelId, options.temperature, this.needsNoReasoning(tools), false, baseURL),
      ...openaiTokenLimitParam(this.modelId, options.maxTokens ?? this.config.maxTokens),
      ...(given ? { tools, tool_choice: toolChoice } : {}),
    }, openaiSettings(this.modelId, options), isOpenAIHost(baseURL));
  }

  /** Chat Completions takes tools with some models only when they do not reason; the Responses API always does. */
  private needsNoReasoning(tools?: unknown[]): boolean {
    return Boolean(tools?.length) && this.config.api !== 'responses';
  }

  protected formatMessages(messages: Message[]): ChatCompletionMessageParam[] {
    return messages.map(msg => {
      if (msg.role === 'tool') {
        return {
          role: 'tool' as const,
          content: msg.content || '',
          tool_call_id: msg.tool_call_id || '',
        };
      }
      if (msg.role === 'assistant' && msg.tool_calls) {
        return {
          role: 'assistant' as const,
          content: msg.content,
          tool_calls: openAIToolCalls(msg.tool_calls),
        };
      }
      return {
        role: msg.role as 'system' | 'user' | 'assistant',
        content: toOpenAIContent(msg.content) || '',
      };
    });
  }

  protected formatTools(tools: ToolDefinition[]): ChatCompletionTool[] {
    return tools.map(tool => ({
      type: 'function' as const,
      function: {
        name: tool.name,
        description: tool.description || `Function ${tool.name}`,
        parameters: tool.parameters || { type: 'object', properties: {} },
      },
    }));
  }

  private mapFinishReason(reason: string | null): GenerateTextResult['finishReason'] {
    switch (reason) {
      case 'stop': return 'stop';
      case 'length': return 'length';
      case 'tool_calls': return 'tool_calls';
      case 'content_filter': return 'content_filter';
      default: return 'stop';
    }
  }
}
