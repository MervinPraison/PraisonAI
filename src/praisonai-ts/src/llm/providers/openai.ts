/**
 * OpenAI Provider - Implementation for OpenAI API
 */

import OpenAI from 'openai';
import type { ChatCompletionMessageParam, ChatCompletionTool } from 'openai/resources/chat/completions';
import { buildOpenAIClientOptions, resolveOpenAIApiKey } from '../openaiClientOptions';
import {
  openaiSamplingParams,
  openaiTokenLimitParam,
  assertChatToolsSupported,
  isUnverifiedStreamError,
  warnUnverifiedStreamFallback,
} from '../openai';
import { isSchemaObject, toJsonSchema } from '../../schema/to-json-schema';
import { BaseProvider } from './base';
import { checkModelRequest } from '../../model-harness/guard';
import { cutObjectError, readStreamChunk, untilFinished } from '../answer-outcome';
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
  ToolCall,
} from './types';

export class OpenAIProvider extends BaseProvider {
  readonly providerId = 'openai';
  private client: OpenAI;
  private unverifiedStreamWarned = new Set<string>();

  constructor(modelId: string, config: ProviderConfig = {}) {
    super(modelId, config);
    this.client = new OpenAI(buildOpenAIClientOptions(
      {
        apiKey: resolveOpenAIApiKey(config.apiKey, config.baseUrl),
        baseURL: config.baseUrl,
        timeout: config.timeout || 60000,
        maxRetries: 0, // We handle retries ourselves
      },
      { fetch: config.fetch, dangerouslyAllowBrowser: config.dangerouslyAllowBrowser }
    ));
  }

  async generateText(options: GenerateTextOptions): Promise<GenerateTextResult> {
    return this.withRetry(async () => {
      const tools = options.tools ? this.formatTools(options.tools) : undefined;
      if (tools?.length) assertChatToolsSupported(this.modelId, this.client.baseURL);
      const hasCustomSampling =
        options.topP !== undefined ||
        options.frequencyPenalty !== undefined ||
        options.presencePenalty !== undefined;
      const sampling = openaiSamplingParams(
        this.modelId,
        options.temperature ?? 0.7,
        Boolean(tools?.length),
        hasCustomSampling
      );
      const tokenLimit = openaiTokenLimitParam(this.modelId, options.maxTokens);
      const reasoningActive =
        'max_completion_tokens' in openaiTokenLimitParam(this.modelId, 1) &&
        (sampling.reasoning_effort as string | undefined) !== 'none';
      const response = await this.client.chat.completions.create({
        model: this.modelId,
        messages: this.formatMessages(options.messages),
        ...sampling,
        ...tokenLimit,
        tools,
        tool_choice: options.toolChoice as any,
        stop: options.stop,
        ...(!reasoningActive
          ? {
              top_p: options.topP,
              frequency_penalty: options.frequencyPenalty,
              presence_penalty: options.presencePenalty,
            }
          : {}),
      }, { signal: options.signal });

      const choice = response.choices[0];
      const message = choice.message;

      return {
        text: message.content || '',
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
        if (tools?.length) assertChatToolsSupported(self.modelId, self.client.baseURL);
        let stream: AsyncIterable<OpenAI.Chat.Completions.ChatCompletionChunk>;
        try {
          stream = await self.client.chat.completions.create({
            model: self.modelId,
            messages: self.formatMessages(options.messages),
            ...openaiSamplingParams(self.modelId, options.temperature ?? 0.7, Boolean(tools?.length)),
            ...openaiTokenLimitParam(self.modelId, options.maxTokens),
            tools,
            tool_choice: options.toolChoice as any,
            stop: options.stop,
            stream: true,
            // OpenAI-compatible endpoints may reject this optional field.
            stream_options: self.client.baseURL?.replace(/\/+$/, '') === 'https://api.openai.com/v1'
              ? { include_usage: true }
              : undefined,
          }, { signal: options.signal });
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

        const toolCalls: ToolCall[] = [];
        const indexedCalls = new Map<number, ToolCall>();
        const identifiedCalls = new Map<string, ToolCall>();
        let activeCall: ToolCall | undefined;
        let activeIndex: number | undefined;
        let usageSent = false;
        let latestUsage: StreamChunk['usage'];
        
        for await (const chunk of stream) {
          const delta = chunk.choices?.[0]?.delta;
          
          if (delta?.content) {
            if (options.onToken) {
              options.onToken(delta.content);
            }
            yield { text: delta.content };
          }
          
          if (delta?.tool_calls) {
            for (const tc of delta.tool_calls) {
              const index = tc.index ?? undefined;
              const indexed = index === undefined ? undefined : indexedCalls.get(index);
              const fallback = indexed ?? (index === undefined || activeIndex === undefined ? activeCall : undefined);
              let call = tc.id ? identifiedCalls.get(tc.id) : undefined;
              if (!call && fallback && (!tc.id || !fallback.id || tc.id === fallback.id)) {
                call = fallback;
              }
              if (!call) {
                call = { id: '', type: 'function', function: { name: '', arguments: '' } };
                toolCalls.push(call);
              }
              if (call !== activeCall) activeIndex = undefined;
              if (index !== undefined) {
                indexedCalls.set(index, call);
                activeIndex = index;
              }
              activeCall = call;
              if (tc.id) {
                call.id = tc.id;
                identifiedCalls.set(tc.id, call);
              }
              if (tc.function?.name) call.function.name = tc.function.name;
              if (tc.function?.arguments) call.function.arguments += tc.function.arguments;
            }
          }
          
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
            // Keep protocol index order when every call has a distinct index.
            const ordered = indexedCalls.size === toolCalls.length && new Set(indexedCalls.values()).size === toolCalls.length
              ? [...indexedCalls.entries()].sort(([a], [b]) => a - b).map(([, call]) => call)
              : toolCalls;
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
      const response = await this.client.chat.completions.create({
        model: this.modelId,
        messages: this.formatMessages(options.messages),
        ...openaiSamplingParams(this.modelId, options.temperature ?? 0.7),
        ...openaiTokenLimitParam(this.modelId, options.maxTokens),
        response_format: {
          type: 'json_schema',
          json_schema: {
            name: 'response',
            schema: isSchemaObject(options.schema) ? toJsonSchema(options.schema) : options.schema,
            // Strict mode refuses optional fields and open objects, which a
            // converted zod schema may have; your own JSON Schema stays strict.
            strict: !isSchemaObject(options.schema),
          },
        },
      }, { signal: options.signal });

      const choice = response.choices[0];
      const content = choice.message.content || '{}';
      if (choice.finish_reason === 'length') throw cutObjectError(choice.message.content || '');
      
      let parsed: T;
      try {
        parsed = JSON.parse(content);
      } catch (e) {
        throw new Error(`Failed to parse JSON response: ${content}`);
      }

      return {
        object: parsed,
        usage: {
          promptTokens: response.usage?.prompt_tokens || 0,
          completionTokens: response.usage?.completion_tokens || 0,
          totalTokens: response.usage?.total_tokens || 0,
        },
        raw: response,
      };
    }, undefined, options.signal);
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
          tool_calls: msg.tool_calls,
        };
      }
      return {
        role: msg.role as 'system' | 'user' | 'assistant',
        content: msg.content || '',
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
