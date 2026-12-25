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
import { BaseProvider } from './base';
import { toOpenAIContent } from './image-parts';
import { checkModelRequest } from '../../model-harness/guard';
import { readObject, readStreamChunk, spokenText, untilFinished } from '../answer-outcome';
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
  ModelSettings,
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
      const tools = options.tools ? this.formatTools(options.tools) : undefined;
      const hasCustomSampling =
        options.topP !== undefined ||
        options.frequencyPenalty !== undefined ||
        options.presencePenalty !== undefined;
      const sampling = openaiSamplingParams(
        this.modelId,
        options.temperature ?? 0.7,
        this.needsNoReasoning(tools),
        hasCustomSampling,
        this.client.baseURL
      );
      const tokenLimit = openaiTokenLimitParam(this.modelId, options.maxTokens ?? this.config.maxTokens);
      const reasoningActive =
        'max_completion_tokens' in openaiTokenLimitParam(this.modelId, 1) &&
        (sampling.reasoning_effort as string | undefined) !== 'none';
      const response = await createChat(this.client, this.withSettings({
        model: this.modelId,
        messages: this.formatMessages(options.messages),
        ...sampling,
        ...tokenLimit,
        tools,
        tool_choice: options.toolChoice as any,
        ...(!reasoningActive
          ? {
              top_p: options.topP,
              frequency_penalty: options.frequencyPenalty,
              presence_penalty: options.presencePenalty,
            }
          : {}),
      }, { seed: options.seed, reasoningEffort: options.reasoningEffort, stop: options.stop }), { signal: options.signal, maxRetries: 0 });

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
        usage: {
          promptTokens: response.usage?.prompt_tokens || 0,
          completionTokens: response.usage?.completion_tokens || 0,
          totalTokens: response.usage?.total_tokens || 0,
        },
        finishReason: this.mapFinishReason(choice.finish_reason),
        raw: response,
      };
    }, undefined, options.signal);
  }

  async streamText(options: StreamTextOptions): Promise<AsyncIterable<StreamChunk>> {
    const self = this;
    
    return untilFinished<StreamChunk>({
      async *[Symbol.asyncIterator]() {
        checkModelRequest(self.modelId);
        const tools = options.tools ? self.formatTools(options.tools) : undefined;
        let stream: AsyncIterable<ChatCompletionChunk>;
        try {
          ({ stream } = await openCountedStream(self.client, self.withSettings({
            model: self.modelId,
            messages: self.formatMessages(options.messages),
            ...openaiSamplingParams(self.modelId, options.temperature ?? 0.7, self.needsNoReasoning(tools), false, self.client.baseURL),
            ...openaiTokenLimitParam(self.modelId, options.maxTokens ?? self.config.maxTokens),
            tools,
            tool_choice: options.toolChoice as any,
          }, options), { signal: options.signal, maxRetries: self.config.maxRetries }));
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
          const delta = chunk.choices?.[0]?.delta;
          
          const text = spokenText(delta);
          if (text) {
            options.onToken?.(text);
            yield { text };
          }
          
          for (const piece of delta?.tool_calls ?? []) toolCalls.add(piece);
          
          const finishReason = chunk.choices[0]?.finish_reason;
          if (!usageSent && chunk.usage) {
            latestUsage = {
              promptTokens: chunk.usage.prompt_tokens,
              completionTokens: chunk.usage.completion_tokens,
              totalTokens: chunk.usage.total_tokens,
            };
          }
          const hasTerminalUsage = chunk.usage && (finishReason || chunk.choices.length === 0);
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
    }, readStreamChunk, options.signal);
  }

  async generateObject<T = any>(options: GenerateObjectOptions<T>): Promise<GenerateObjectResult<T>> {
    return this.withRetry(async () => {
      const response = await createChat(this.client, this.withSettings({
        model: this.modelId,
        messages: this.formatMessages(options.messages),
        ...openaiSamplingParams(this.modelId, options.temperature ?? 0.7),
        ...openaiTokenLimitParam(this.modelId, options.maxTokens ?? this.config.maxTokens),
        response_format: {
          type: 'json_schema',
          json_schema: {
            name: 'response',
            schema: jsonSchemaOf(options.schema),
            // Strict mode refuses optional fields and open objects, which a
            // converted zod schema may have; your own JSON Schema stays strict.
            strict: !isSchemaObject(options.schema),
          },
        },
      }, options), { signal: options.signal, maxRetries: 0 });

      const choice = response.choices[0];
      const content = spokenText(choice.message) || (['length', 'content_filter'].includes(choice.finish_reason) ? '' : '{}');

      return {
        object: readObject<T>(content, choice.finish_reason === 'length'),
        usage: {
          promptTokens: response.usage?.prompt_tokens || 0,
          completionTokens: response.usage?.completion_tokens || 0,
          totalTokens: response.usage?.total_tokens || 0,
        },
        raw: response,
      };
    }, options.maxRetries, options.signal);
  }

  /** Chat Completions takes tools with some models only when they do not reason; the Responses API always does. */
  private needsNoReasoning(tools?: unknown[]): boolean {
    return Boolean(tools?.length) && this.config.api !== 'responses';
  }

  private withSettings(params: Record<string, any>, settings: ModelSettings): Record<string, any> {
    return withOpenAISettings(params, openaiSettings(this.modelId, settings), isOpenAIHost(this.client.baseURL));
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
