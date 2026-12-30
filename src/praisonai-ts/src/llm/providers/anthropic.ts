/**
 * Anthropic Provider - Implementation for Anthropic Claude API
 */

import { hasNoEffect } from '../../utils/parity-notice';
import { BaseProvider, CHAT_SO_FAR } from './base';
import { convertContent } from './image-parts';
import { anthropicRejectsSamplingParams, claudeChecksThinking, claudeReasoning, claudeVersion, forcedToolText } from './reasoning';
import { dropStaleThinking } from './thinking-prefix';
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
import { toModelError } from '../model-error';
import { jsonSchemaOf } from '../../schema/to-json-schema';
import { schemaFor } from './schema-rules';
import { claudeUsage } from './usage';
import { toolCallInput } from '../tool-arguments';
import { setHidden } from '../../utils/hidden';

export { anthropicRejectsSamplingParams };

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
  protected apiKey!: string;
  private baseUrl!: string;
  /** The thinking before a round of tool calls. Claude wants it back with their results. */
  private readonly thoughts = new WeakMap<object, unknown[]>();
  /** The mark of the request that the thinking of a message replied to, by its first block. */
  private readonly marks = new WeakMap<object, string>();

  constructor(modelId: string, config: ProviderConfig = {}) {
    super(modelId, config);
    setHidden(this, { apiKey: config.apiKey || getEnv('ANTHROPIC_API_KEY') || '' });
    // Written with /v1 by the AI SDK, and without it by Anthropic's own client.
    const address = config.baseUrl || getEnv('ANTHROPIC_BASE_URL') || 'https://api.anthropic.com';
    setHidden(this, { baseUrl: address.replace(/\/+$/, '').replace(/\/v1$/, '') });
    
    if (!this.apiKey) {
      throw new Error('ANTHROPIC_API_KEY is required');
    }
  }

  async generateText(options: GenerateTextOptions): Promise<GenerateTextResult> {
    return this.withRetry(async () => {
      const body = this.requestBody(options);
      const mark = this.checkThinking(body);
      const response = await this.send(body, options.signal);

      const data = await this.read(response);
      
      let text = '';
      const toolCalls: ToolCall[] = [];
      const thoughts: object[] = [];
      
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

      this.keepThoughts(toolCalls, thoughts, mark);
      return {
        text,
        toolCalls: toolCalls.length > 0 ? toolCalls : undefined,
        usage: claudeUsage(data.usage),
        finishReason: this.mapStopReason(data.stop_reason),
        raw: data,
      };
    }, undefined, options.signal);
  }

  async streamText(options: StreamTextOptions): Promise<AsyncIterable<StreamChunk>> {
    const self = this;
    const body = { ...this.requestBody(options), stream: true };
    const mark = this.checkThinking(body);
    
    return this.whole({
      async *[Symbol.asyncIterator]() {
        // Nothing has reached the caller yet, so a failed open can be retried.
        const response = await self.withRetry(() => self.send(body, options.signal), undefined, options.signal);

        const toolCalls: ToolCall[] = [];
        const thoughts: Array<Record<string, any>> = [];
        let currentToolCall: Partial<ToolCall> | null = null;
        let usage: Record<string, unknown> = {};
        let stopReason: string | null = null;
        let finished = false;
        const finalChunk = (): StreamChunk => ({
          finishReason: self.mapStopReason(stopReason),
          toolCalls: toolCalls.length > 0 ? toolCalls : undefined,
          usage: usage.output_tokens !== undefined ? claudeUsage(usage) : undefined,
        });

        for await (const event of self.events(response)) {
          if (event.type === 'error') {
            throw toModelError(Object.assign(new Error(event.error?.message || 'Anthropic API error'), {
              status: STREAM_ERROR_STATUS[event.error?.type],
              type: event.error?.type,
            }), self.asked);
          } else if (event.type === 'message_start') {
            usage = { ...event.message?.usage };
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
            for (const [name, count] of Object.entries(event.usage ?? {})) usage[name] = count ?? usage[name];
            stopReason = event.delta?.stop_reason ?? stopReason;
          } else if (event.type === 'message_stop') {
            finished = true;
            self.keepThoughts(toolCalls, thoughts, mark);
            yield finalChunk();
          }
        }
        // Some gateways leave out message_stop. Without a stop reason the answer was cut.
        if (stopReason && !finished) yield finalChunk();
      },
    }, options.signal);
  }

  async generateObject<T = any>(options: GenerateObjectOptions<T>): Promise<GenerateObjectResult<T>> {
    const { system, messages } = this.splitSystem(options.messages);
    
    // Add JSON instruction to system prompt
    const jsonSystemPrompt = `${system}\n\nYou must respond with valid JSON matching this schema:\n${this.schemaText(options.schema)}`;
    
    // Claude has this from 4.5 on, and not when it is to continue a text.
    const [major, minor] = claudeVersion(this.modelId) ?? [0, 0];
    const takesSchema = (major > 4 || (major === 4 && minor >= 5)) && messages[messages.length - 1]?.role !== 'assistant';
    const schema = takesSchema ? schemaFor('claude', jsonSchemaOf(options.schema)) : undefined;

    return this.withRetry(() => this.askFor(schema, async (native) => {
      const params = this.answerParams(options, messages);
      const body = {
        model: this.modelId,
        system: jsonSystemPrompt,
        ...params,
        ...(native ? { output_config: { ...params.output_config, format: { type: 'json_schema', schema: native } } } : {}),
        ...this.earlierTools(messages),
      };
      this.checkThinking(body);
      const response = await this.send(body, options.signal);

      const data = await this.read(response);
      const text = (data.content || []).map((block: any) => (block.type === 'text' ? block.text : '')).join('');
      const usage = claudeUsage(data.usage);
      return {
        object: await this.objectIn<T>(text, this.mapStopReason(data.stop_reason), options.schema, usage),
        usage,
        raw: data,
      };
    }), options.maxRetries, options.signal);
  }

  private send(body: unknown, signal?: AbortSignal): Promise<Response> {
    return this.post(`${this.baseUrl}/v1/messages`, {
      'x-api-key': this.apiKey,
      'anthropic-version': '2023-06-01',
    }, body, 'Anthropic', signal);
  }

  private requestBody(options: GenerateTextOptions) {
    const { system, messages } = this.splitSystem(options.messages);
    const choice = options.tools?.length ? this.formatToolChoice(options.toolChoice) : undefined;
    // Where a call cannot be forced, Claude is asked for it.
    const ask = choice && forcedToolText(this.modelId, options.toolChoice);
    return {
      model: this.modelId,
      system: ask && system ? `${system}\n\n${ask}` : ask || system,
      ...this.answerParams(options, messages, Boolean(choice && choice.type !== 'none' && !ask)),
      tools: options.tools ? this.formatTools(options.tools) : undefined,
      tool_choice: ask ? undefined : choice,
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
    // From Claude 5 on it also thinks unasked. An unknown name is taken for a new model.
    const [major] = claudeVersion(this.modelId) ?? [5];
    const mayThink = thinks || (major >= 5 && !thinking);
    for (const name of ['seed', 'frequencyPenalty', 'presencePenalty'] as const) {
      if (options[name] !== undefined) hasNoEffect('Agent', `llm.${name}`, 'Claude has no such setting, so it is not sent.');
    }
    return {
      max_tokens: maxTokens ?? limit ?? 4096,
      messages: this.formatMessages(messages, mayThink),
      stop_sequences: options.stop,
      ...this.samplingParams(options, thinks),
      ...(thinking ? { thinking } : {}),
      ...(effort ? { output_config: { effort } } : {}),
      ...(options.promptCaching ? { cache_control: { type: 'ephemeral' } } : {}),
    };
  }

  private keepThoughts(calls: ToolCall[], thoughts: object[], mark: string | undefined): void {
    if (calls.length === 0 || thoughts.length === 0) return;
    this.thoughts.set(calls[0], thoughts);
    if (mark) this.marks.set(thoughts[0], mark);
  }

  /** Leaves out thinking that Claude would refuse in this request, and returns the mark for the next. */
  private checkThinking({ system, tools, messages }: { system?: string; tools?: AnthropicTool[]; messages: AnthropicMessage[] }): string | undefined {
    if (!tools || !claudeChecksThinking(this.modelId)) return undefined;
    return dropStaleThinking([system, tools], messages, ({ content }) => (Array.isArray(content) && content[0] ? this.marks.get(content[0]) : undefined));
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
    return {
      ...(options.temperature !== undefined ? { temperature: options.temperature } : { top_p: options.topP }),
      ...(options.topK !== undefined ? { top_k: options.topK } : {}),
    };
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
