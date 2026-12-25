/**
 * Anthropic Provider - Implementation for Anthropic Claude API
 */

import { hasNoEffect, notYetHonoured } from '../../utils/parity-notice';
import { BaseProvider, CHAT_SO_FAR } from './base';
import { convertContent } from './image-parts';
import { claudeReasoning, claudeVersion } from './reasoning';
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
import { readObject, readStreamChunk, untilFinished } from '../answer-outcome';
import { readEventData } from '../sse';
import { toolCallInput } from '../tool-arguments';
import { setHidden } from '../../utils/hidden';

function bareAnthropicModel(model: string): string {
  return model.split('/').pop() ?? model;
}

/**
 * Claude models from 4.7 on, of every family (e.g. `claude-opus-4-8`,
 * `claude-haiku-5-5`), reject sampling parameters (`temperature`, `top_p`, `top_k`).
 */
export function anthropicRejectsSamplingParams(model: string): boolean {
  const [major, minor] = claudeVersion(bareAnthropicModel(model)) ?? [0, 0];
  return major > 4 || (major === 4 && minor >= 7);
}

/**
 * Claude 5.1 and later refuse a request that forces a tool call; Haiku takes it. See
 * https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools#forcing-tool-use
 */
function anthropicRejectsForcedTools(model: string): boolean {
  const name = bareAnthropicModel(model);
  const [major, minor] = claudeVersion(name) ?? [0, 0];
  return !/haiku/i.test(name) && (major > 5 || (major === 5 && minor >= 1));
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
  private apiKey!: string;
  private baseUrl: string;
  /** The thinking before a round of tool calls. Claude wants it back with their results. */
  private readonly thoughts = new WeakMap<object, unknown[]>();

  constructor(modelId: string, config: ProviderConfig = {}) {
    super(modelId, config);
    setHidden(this, { apiKey: config.apiKey || getEnv('ANTHROPIC_API_KEY') || '' });
    // Written with /v1 by the AI SDK, and without it by Anthropic's own client.
    this.baseUrl = (config.baseUrl || getEnv('ANTHROPIC_BASE_URL') || 'https://api.anthropic.com').replace(/\/+$/, '').replace(/\/v1$/, '');
    
    if (!this.apiKey) {
      throw new Error('ANTHROPIC_API_KEY is required');
    }
  }

  async generateText(options: GenerateTextOptions): Promise<GenerateTextResult> {
    return this.withRetry(async () => {
      const response = await this.send(this.requestBody(options), options.signal);

      const data = await response.json();
      
      let text = '';
      const toolCalls: ToolCall[] = [];
      const thoughts: unknown[] = [];
      
      for (const block of data.content || []) {
        if (block.type === 'text') {
          text += block.text;
        } else if (/^(redacted_)?thinking$/.test(block.type)) {
          thoughts.push(block);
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

      this.keepThoughts(toolCalls, thoughts);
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
    const body = { ...this.requestBody(options), stream: true };
    
    return untilFinished<StreamChunk>({
      async *[Symbol.asyncIterator]() {
        // Nothing has reached the caller yet, so a failed open can be retried.
        const response = await self.withRetry(() => self.send(body, options.signal), undefined, options.signal);

        const toolCalls: ToolCall[] = [];
        const thoughts: Array<Record<string, any>> = [];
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
              } else if (event.delta?.type === 'thinking_delta') {
                if (thoughts.length) thoughts[thoughts.length - 1].thinking += event.delta.thinking;
              } else if (event.delta?.type === 'signature_delta') {
                if (thoughts.length) thoughts[thoughts.length - 1].signature += event.delta.signature;
              }
            } else if (event.type === 'content_block_start') {
              if (/^(redacted_)?thinking$/.test(event.content_block?.type)) {
                thoughts.push({ ...event.content_block, ...(event.content_block.type === 'thinking' ? { thinking: '', signature: '' } : {}) });
              } else if (event.content_block?.type === 'tool_use') {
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
                options.onToolCall?.(currentToolCall as ToolCall);
                currentToolCall = null;
              }
            } else if (event.type === 'message_delta') {
              // These counts are cumulative across message_delta events.
              inputTokens = event.usage?.input_tokens ?? inputTokens;
              outputTokens = event.usage?.output_tokens ?? outputTokens;
              stopReason = event.delta?.stop_reason ?? stopReason;
            } else if (event.type === 'message_stop') {
              finished = true;
              self.keepThoughts(toolCalls, thoughts);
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
    const jsonSystemPrompt = `${systemPrompt}\n\nYou must respond with valid JSON matching this schema:\n${this.schemaText(options.schema)}`;
    
    return this.withRetry(async () => {
      const response = await this.send({
        model: this.modelId,
        system: jsonSystemPrompt,
        ...this.answerParams(options, messages),
        stop_sequences: options.stop,
        ...this.earlierTools(messages),
      }, options.signal);

      const data = await response.json();
      let text = '';
      
      for (const block of data.content || []) {
        if (block.type === 'text') {
          text += block.text;
        }
      }

      return {
        object: readObject<T>(text, this.mapStopReason(data.stop_reason) === 'length'),
        usage: {
          promptTokens: data.usage?.input_tokens || 0,
          completionTokens: data.usage?.output_tokens || 0,
          totalTokens: (data.usage?.input_tokens || 0) + (data.usage?.output_tokens || 0),
        },
        raw: data,
      };
    }, options.maxRetries, options.signal);
  }

  private send(body: unknown, signal?: AbortSignal): Promise<Response> {
    return this.post(`${this.baseUrl}/v1/messages`, {
      'x-api-key': this.apiKey,
      'anthropic-version': '2023-06-01',
    }, body, 'Anthropic', signal);
  }

  private requestBody(options: GenerateTextOptions) {
    const { systemPrompt, messages } = this.extractSystemPrompt(options.messages);
    const choice = options.tools?.length ? this.formatToolChoice(options.toolChoice) : undefined;
    // Where a call cannot be forced, Claude is asked for it.
    const ask = choice && choice.type !== 'none' && anthropicRejectsForcedTools(this.modelId)
      ? `Call ${choice.name ? `the \`${choice.name}\` tool` : 'at least one of your tools'} before you answer.` : '';
    return {
      model: this.modelId,
      system: ask && systemPrompt ? `${systemPrompt}\n\n${ask}` : ask || systemPrompt,
      ...this.answerParams(options, messages, Boolean(choice && choice.type !== 'none' && !ask)),
      tools: options.tools ? this.formatTools(options.tools) : undefined,
      tool_choice: ask ? undefined : choice,
      stop_sequences: options.stop,
      ...(options.tools?.length ? {} : this.earlierTools(messages)),
    };
  }

  /** The conversation, and how the answer is written: its length, the sampling and the reasoning. */
  private answerParams(options: GenerateTextOptions | GenerateObjectOptions, messages: Message[], forced = false) {
    const limit = options.maxTokens || this.config.maxTokens || undefined;
    const asked = messages.slice(messages.map((msg) => msg.role).lastIndexOf('user') + 1).filter((msg) => msg.tool_calls?.length);
    const plain = forced || asked.some((msg) => !this.thoughts.has(msg.tool_calls![0]));
    const { thinking, effort, maxTokens } = claudeReasoning(this.modelId, options.reasoningEffort, limit, plain);
    const thinks = thinking !== undefined && thinking.type !== 'disabled';
    for (const name of ['seed', 'frequencyPenalty', 'presencePenalty'] as const) {
      if (options[name] !== undefined) notYetHonoured('Agent', `llm.${name}`, 'Claude has no such setting, so it is not sent.');
    }
    return {
      max_tokens: maxTokens ?? limit ?? 4096,
      messages: this.formatMessages(messages, thinks),
      ...this.samplingParams(options, thinks),
      ...(thinking ? { thinking } : {}),
      ...(effort ? { output_config: { effort } } : {}),
    };
  }

  private keepThoughts(calls: ToolCall[], thoughts: unknown[]): void {
    if (calls.length > 0 && thoughts.length > 0) this.thoughts.set(calls[0], thoughts);
  }

  /** Claude decides by itself (`auto`) when nothing is sent. */
  private formatToolChoice(choice: GenerateTextOptions['toolChoice']): { type: string; name?: string } | undefined {
    if (!choice || choice === 'auto') return undefined;
    if (typeof choice === 'object') return { type: 'tool', name: choice.function.name };
    return { type: choice === 'required' ? 'any' : 'none' };
  }

  /**
   * Claude refuses earlier tool rounds in a request without tools. Such a
   * request names the tools they used, and says that none may be called.
   */
  private earlierTools(messages: Message[]) {
    const used = new Set(messages.flatMap((msg) => (msg.tool_calls ?? []).map((call) => call.function.name)));
    if (used.size === 0) return {};
    return { tools: this.formatTools([...used].map((name) => ({ name }))), tool_choice: { type: 'none' } };
  }

  private samplingParams(options: {
    temperature?: number;
    topP?: number;
    topK?: number;
  }, thinks: boolean): { temperature?: number; top_p?: number; top_k?: number } {
    const refuses = anthropicRejectsSamplingParams(this.modelId);
    if (options.topP !== undefined && (refuses || thinks || options.temperature !== undefined)) {
      hasNoEffect('Agent', 'llm.topP', refuses || thinks
        ? `${this.modelId} takes no topP${refuses ? '' : ' when it reasons'}, so it is not sent.`
        : `${this.modelId} takes a temperature or a topP, so only the temperature is sent.`);
    }
    if (refuses || thinks) return {};
    // A given top_p replaces the default temperature.
    const temperature = options.temperature ?? (options.topP === undefined ? 0.7 : undefined);
    return {
      ...(temperature !== undefined ? { temperature } : { top_p: options.topP }),
      ...(options.topK !== undefined ? { top_k: options.topK } : {}),
    };
  }

  private extractSystemPrompt(messages: Message[]): { systemPrompt: string; messages: Message[] } {
    const systemMessages = messages.filter(m => m.role === 'system');
    const otherMessages = messages.filter(m => m.role !== 'system');
    const systemPrompt = systemMessages.map(m => m.content).join('\n');
    return { systemPrompt, messages: otherMessages };
  }

  protected formatMessages(messages: Message[], withThoughts = false): AnthropicMessage[] {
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
        const content: any[] = withThoughts && msg.tool_calls[0] ? [...this.thoughts.get(msg.tool_calls[0]) ?? []] : [];
        if (msg.content) {
          content.push({ type: 'text', text: msg.content });
        }
        for (const tc of msg.tool_calls) {
          content.push({
            type: 'tool_use',
            id: tc.id,
            name: tc.function.name,
            input: toolCallInput(tc.function.arguments),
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
    
    // Claude wants the user first. A chat can begin with a greeting, or was shortened.
    if (result[0]?.role === 'assistant') result.unshift({ role: 'user', content: CHAT_SO_FAR });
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
