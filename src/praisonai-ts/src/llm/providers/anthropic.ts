/**
 * Anthropic Provider - Implementation for Anthropic Claude API
 */

import { BaseProvider } from './base';
import { convertContent } from './image-parts';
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
import { getEnv } from '../openaiClientOptions';
import { cutObjectError, readStreamChunk, untilFinished } from '../answer-outcome';
import { readEventData } from '../sse';

/** Major and minor version of a Claude model id; a date after them is not a version. */
const CLAUDE_VERSION_RE = /^claude-(?:[a-z]+-)?(\d+)(?:[.-](\d{1,2})(?!\d))?/i;

function bareAnthropicModel(model: string): string {
  return model.split('/').pop() ?? model;
}

/**
 * Claude models from 4.7 on, of every family (e.g. `claude-opus-4-8`,
 * `claude-haiku-5-5`), reject sampling parameters (`temperature`, `top_p`, `top_k`).
 */
export function anthropicRejectsSamplingParams(model: string): boolean {
  const [, major, minor = 0] = CLAUDE_VERSION_RE.exec(bareAnthropicModel(model)) ?? [];
  return Number(major) > 4 || (Number(major) === 4 && Number(minor) >= 7);
}

/** HTTP status for an error sent inside a stream, so it reads like any other API error. */
const STREAM_ERROR_STATUS: Record<string, number> = {
  invalid_request_error: 400,
  authentication_error: 401,
  permission_error: 403,
  not_found_error: 404,
  request_too_large: 413,
  rate_limit_error: 429,
  api_error: 500,
  timeout_error: 504,
  overloaded_error: 529,
};

interface AnthropicMessage {
  role: 'user' | 'assistant';
  content: string | Array<{ type: string; text?: string; tool_use_id?: string; content?: string; source?: any }>;
}

interface AnthropicTool {
  name: string;
  description: string;
  input_schema: Record<string, any>;
}

export class AnthropicProvider extends BaseProvider {
  readonly providerId = 'anthropic';
  private apiKey: string;
  private baseUrl: string;

  constructor(modelId: string, config: ProviderConfig = {}) {
    super(modelId, config);
    this.apiKey = config.apiKey || getEnv('ANTHROPIC_API_KEY') || '';
    this.baseUrl = config.baseUrl || 'https://api.anthropic.com';
    
    if (!this.apiKey) {
      throw new Error('ANTHROPIC_API_KEY is required');
    }
  }

  async generateText(options: GenerateTextOptions): Promise<GenerateTextResult> {
    return this.withRetry(async () => {
      const { systemPrompt, messages } = this.extractSystemPrompt(options.messages);
      
      const response = await fetch(`${this.baseUrl}/v1/messages`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'x-api-key': this.apiKey,
          'anthropic-version': '2023-06-01',
        },
        body: JSON.stringify({
          model: this.modelId,
          max_tokens: options.maxTokens || 4096,
          system: systemPrompt,
          messages: this.formatMessages(messages),
          ...this.samplingParams(options),
          tools: options.tools ? this.formatTools(options.tools) : undefined,
          stop_sequences: options.stop,
        }),
        signal: options.signal,
      });

      if (!response.ok) {
        throw await this.apiError(response);
      }

      const data = await response.json();
      
      let text = '';
      const toolCalls: ToolCall[] = [];
      
      for (const block of data.content || []) {
        if (block.type === 'text') {
          text += block.text;
        } else if (block.type === 'tool_use') {
          toolCalls.push({
            id: block.id,
            type: 'function',
            function: {
              name: block.name,
              arguments: JSON.stringify(block.input),
            },
          });
        }
      }

      return {
        text,
        toolCalls: toolCalls.length > 0 ? toolCalls : undefined,
        usage: {
          promptTokens: data.usage?.input_tokens || 0,
          completionTokens: data.usage?.output_tokens || 0,
          totalTokens: (data.usage?.input_tokens || 0) + (data.usage?.output_tokens || 0),
        },
        finishReason: this.mapStopReason(data.stop_reason),
        raw: data,
      };
    }, undefined, options.signal);
  }

  async streamText(options: StreamTextOptions): Promise<AsyncIterable<StreamChunk>> {
    const self = this;
    const { systemPrompt, messages } = this.extractSystemPrompt(options.messages);
    
    return untilFinished<StreamChunk>({
      async *[Symbol.asyncIterator]() {
        // Nothing has reached the caller yet, so a failed open can be retried.
        const response = await self.withRetry(async () => {
          const response = await fetch(`${self.baseUrl}/v1/messages`, {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              'x-api-key': self.apiKey,
              'anthropic-version': '2023-06-01',
            },
            body: JSON.stringify({
              model: self.modelId,
              max_tokens: options.maxTokens || 4096,
              system: systemPrompt,
              messages: self.formatMessages(messages),
              ...self.samplingParams(options),
              stop_sequences: options.stop,
              tools: options.tools ? self.formatTools(options.tools) : undefined,
              stream: true,
            }),
            signal: options.signal,
          });

          if (!response.ok) {
            throw await self.apiError(response);
          }
          return response;
        }, undefined, options.signal);

        const toolCalls: ToolCall[] = [];
        let currentToolCall: Partial<ToolCall> | null = null;
        let inputTokens = 0;
        let outputTokens: number | undefined;
        let stopReason: string | null = null;
        let finished = false;
        const finalChunk = (): StreamChunk => ({
          finishReason: self.mapStopReason(stopReason),
          toolCalls: toolCalls.length > 0 ? toolCalls : undefined,
          usage: outputTokens !== undefined ? {
            promptTokens: inputTokens,
            completionTokens: outputTokens,
            totalTokens: inputTokens + outputTokens,
          } : undefined,
        });

        for await (const data of readEventData(response)) {
          try {
            const event = JSON.parse(data);
            
            if (event.type === 'error') {
              throw Object.assign(new Error(event.error?.message || 'Anthropic API error'), {
                status: STREAM_ERROR_STATUS[event.error?.type],
                type: event.error?.type,
              });
            } else if (event.type === 'message_start') {
              inputTokens = event.message?.usage?.input_tokens ?? 0;
              outputTokens = event.message?.usage?.output_tokens;
            } else if (event.type === 'content_block_delta') {
              if (event.delta?.type === 'text_delta') {
                const text = event.delta.text;
                if (options.onToken) options.onToken(text);
                yield { text };
              } else if (event.delta?.type === 'input_json_delta') {
                if (currentToolCall) {
                  currentToolCall.function!.arguments += event.delta.partial_json;
                }
              }
            } else if (event.type === 'content_block_start') {
              if (event.content_block?.type === 'tool_use') {
                currentToolCall = {
                  id: event.content_block.id,
                  type: 'function',
                  function: {
                    name: event.content_block.name,
                    arguments: '',
                  },
                };
              }
            } else if (event.type === 'content_block_stop') {
              if (currentToolCall) {
                // A tool without parameters streams no JSON at all.
                currentToolCall.function!.arguments ||= '{}';
                toolCalls.push(currentToolCall as ToolCall);
                currentToolCall = null;
              }
            } else if (event.type === 'message_delta') {
              // These counts are cumulative across message_delta events.
              inputTokens = event.usage?.input_tokens ?? inputTokens;
              outputTokens = event.usage?.output_tokens ?? outputTokens;
              stopReason = event.delta?.stop_reason ?? stopReason;
            } else if (event.type === 'message_stop') {
              finished = true;
              yield finalChunk();
            }
          } catch (e) {
            // Skip malformed JSON
            if (!(e instanceof SyntaxError)) throw e;
          }
        }
        // Some gateways leave out message_stop. Without a stop reason the answer was cut.
        if (stopReason && !finished) yield finalChunk();
      },
    }, readStreamChunk, options.signal);
  }

  async generateObject<T = any>(options: GenerateObjectOptions<T>): Promise<GenerateObjectResult<T>> {
    const { systemPrompt, messages } = this.extractSystemPrompt(options.messages);
    
    // Add JSON instruction to system prompt
    const jsonSystemPrompt = `${systemPrompt}\n\nYou must respond with valid JSON matching this schema:\n${JSON.stringify(options.schema, null, 2)}`;
    
    return this.withRetry(async () => {
      const response = await fetch(`${this.baseUrl}/v1/messages`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'x-api-key': this.apiKey,
          'anthropic-version': '2023-06-01',
        },
        body: JSON.stringify({
          model: this.modelId,
          max_tokens: options.maxTokens || 4096,
          system: jsonSystemPrompt,
          messages: this.formatMessages(messages),
          ...this.samplingParams(options),
        }),
        signal: options.signal,
      });

      if (!response.ok) {
        throw await this.apiError(response);
      }

      const data = await response.json();
      let text = '';
      
      for (const block of data.content || []) {
        if (block.type === 'text') {
          text += block.text;
        }
      }

      const cut = this.mapStopReason(data.stop_reason) === 'length';

      // Extract JSON from response
      const jsonMatch = text.match(/\{[\s\S]*\}/);
      if (!jsonMatch) {
        if (cut) throw cutObjectError(text);
        throw new Error(`No JSON found in response: ${text}`);
      }

      let parsed: T;
      try {
        parsed = JSON.parse(jsonMatch[0]);
      } catch (e) {
        if (cut) throw cutObjectError(text);
        throw new Error(`Failed to parse JSON: ${jsonMatch[0]}`);
      }

      return {
        object: parsed,
        usage: {
          promptTokens: data.usage?.input_tokens || 0,
          completionTokens: data.usage?.output_tokens || 0,
          totalTokens: (data.usage?.input_tokens || 0) + (data.usage?.output_tokens || 0),
        },
        raw: data,
      };
    }, undefined, options.signal);
  }

  private async apiError(response: Response): Promise<Error> {
    const error = await response.json().catch(() => ({}));
    return Object.assign(new Error(error.error?.message || `Anthropic API error: ${response.status}`), {
      status: response.status,
    });
  }

  private samplingParams(options: {
    temperature?: number;
    topP?: number;
    topK?: number;
  }): { temperature?: number; top_p?: number; top_k?: number } {
    if (anthropicRejectsSamplingParams(this.modelId)) {
      return {};
    }
    // Claude takes temperature or top_p, so a given top_p replaces the default temperature.
    const temperature = options.temperature ?? (options.topP === undefined ? 0.7 : undefined);
    return {
      ...(temperature !== undefined ? { temperature } : {}),
      ...(options.topP !== undefined ? { top_p: options.topP } : {}),
      ...(options.topK !== undefined ? { top_k: options.topK } : {}),
    };
  }

  private extractSystemPrompt(messages: Message[]): { systemPrompt: string; messages: Message[] } {
    const systemMessages = messages.filter(m => m.role === 'system');
    const otherMessages = messages.filter(m => m.role !== 'system');
    const systemPrompt = systemMessages.map(m => m.content).join('\n');
    return { systemPrompt, messages: otherMessages };
  }

  protected formatMessages(messages: Message[]): AnthropicMessage[] {
    const result: AnthropicMessage[] = [];
    let previousRole: Message['role'] | undefined;
    
    for (const msg of messages) {
      if (msg.role === 'system') continue; // Handled separately
      
      if (msg.role === 'tool') {
        // Claude takes the results of parallel calls together, in one user message.
        if (previousRole !== 'tool') result.push({ role: 'user', content: [] });
        (result[result.length - 1].content as any[]).push({
          type: 'tool_result',
          tool_use_id: msg.tool_call_id || '',
          content: msg.content || '',
        });
      } else if (msg.role === 'assistant' && msg.tool_calls) {
        const content: any[] = [];
        if (msg.content) {
          content.push({ type: 'text', text: msg.content });
        }
        for (const tc of msg.tool_calls) {
          content.push({
            type: 'tool_use',
            id: tc.id,
            name: tc.function.name,
            input: JSON.parse(tc.function.arguments),
          });
        }
        result.push({ role: 'assistant', content });
      } else {
        result.push({
          role: msg.role as 'user' | 'assistant',
          content: Array.isArray(msg.content)
            ? convertContent<any>(msg.content, (text) => ({ type: 'text', text }), (image) => ({
                type: 'image',
                source: 'url' in image
                  ? { type: 'url', url: image.url }
                  : { type: 'base64', media_type: image.mediaType, data: image.data },
              }))
            : msg.content || '',
        });
      }
      previousRole = msg.role;
    }
    
    return result;
  }

  protected formatTools(tools: ToolDefinition[]): AnthropicTool[] {
    return tools.map(tool => ({
      name: tool.name,
      description: tool.description || `Function ${tool.name}`,
      input_schema: tool.parameters || { type: 'object', properties: {} },
    }));
  }

  private mapStopReason(reason: string | null): GenerateTextResult['finishReason'] {
    switch (reason) {
      case 'end_turn': return 'stop';
      case 'max_tokens': return 'length';
      case 'tool_use': return 'tool_calls';
      case 'refusal': return 'content_filter';
      case 'model_context_window_exceeded': return 'length';
      default: return 'stop';
    }
  }
}
