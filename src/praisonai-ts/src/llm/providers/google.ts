/**
 * Google Provider - Implementation for Google Gemini API
 */

import { BaseProvider, CHAT_SO_FAR } from './base';
import { convertContent } from './image-parts';
import { geminiThinking } from './reasoning';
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
  TokenUsage,
} from './types';
import { getEnv } from '../openaiClientOptions';
import { toModelError } from '../model-error';
import { jsonSchemaOf } from '../../schema/to-json-schema';
import { schemaFor } from './schema-rules';
import { geminiUsage } from './usage';
import { toolCallInput } from '../tool-arguments';
import { setHidden } from '../../utils/hidden';

/** Finish reasons that mean Gemini withheld the answer. */
const BLOCKED_REASONS = new Set(['SAFETY', 'RECITATION', 'BLOCKLIST', 'PROHIBITED_CONTENT', 'SPII', 'IMAGE_SAFETY', 'IMAGE_PROHIBITED_CONTENT', 'IMAGE_RECITATION']);

/** Marks an id made here because Gemini gave none (before Gemini 3); it is not sent back. */
const LOCAL_CALL_ID = 'gemini_call_';
const sentCallId = (id?: string): string | undefined => (id?.startsWith(LOCAL_CALL_ID) ? undefined : id);

const toToolCall = ({ functionCall, thoughtSignature }: any): ToolCall => ({
  id: functionCall.id || `${LOCAL_CALL_ID}${Math.random().toString(36).slice(2, 11)}`,
  type: 'function',
  function: { name: functionCall.name, arguments: JSON.stringify(functionCall.args || {}) },
  thoughtSignature,
});

interface GeminiContent {
  role: 'user' | 'model';
  parts: Array<{ text?: string; thought?: boolean; functionCall?: any; functionResponse?: any; thoughtSignature?: string; inlineData?: any; fileData?: any }>;
}

/** The key in the environment, under any of the names in use. */
export function googleApiKey(): string | undefined {
  return getEnv('GOOGLE_API_KEY') || getEnv('GEMINI_API_KEY') || getEnv('GOOGLE_GENERATIVE_AI_API_KEY');
}

export class GoogleProvider extends BaseProvider {
  readonly providerId = 'google';
  protected apiKey!: string;
  private baseUrl!: string;

  constructor(modelId: string, config: ProviderConfig = {}) {
    super(modelId, config);
    setHidden(this, { apiKey: config.apiKey || googleApiKey() || '' });
    setHidden(this, { baseUrl: (config.baseUrl || 'https://generativelanguage.googleapis.com/v1beta').replace(/\/+$/, '') });
    
    if (!this.apiKey) {
      throw new Error('GOOGLE_API_KEY is required');
    }
  }

  async generateText(options: GenerateTextOptions): Promise<GenerateTextResult> {
    return this.withRetry(async () => {
      const response = await this.send('generateContent', this.requestBody(options), options.signal);

      const data = await this.read(response);
      const candidate = data.candidates?.[0];
      
      let text = '';
      const toolCalls: ToolCall[] = [];
      
      for (const part of candidate?.content?.parts || []) {
        if (part.text && !part.thought) {
          text += part.text;
        } else if (part.functionCall) {
          toolCalls.push(toToolCall(part));
        }
      }

      return {
        text,
        toolCalls: toolCalls.length > 0 ? toolCalls : undefined,
        usage: geminiUsage(data.usageMetadata),
        finishReason: this.mapFinishReason(candidate?.finishReason, data.promptFeedback?.blockReason),
        raw: data,
      };
    }, undefined, options.signal);
  }

  async streamText(options: StreamTextOptions): Promise<AsyncIterable<StreamChunk>> {
    const self = this;
    const body = this.requestBody(options);
    
    return this.whole({
      async *[Symbol.asyncIterator]() {
        // Nothing has reached the caller yet, so a failed open can be retried.
        const response = await self.withRetry(
          () => self.send('streamGenerateContent?alt=sse', body, options.signal), undefined, options.signal);

        const toolCalls: ToolCall[] = [];
        let usage: TokenUsage | undefined;
        let usageSent = false;

        for await (const event of self.events(response)) {
          if (event.error) {
            throw toModelError(Object.assign(new Error(event.error.message || 'Google API error'), { status: event.error.code }), self.asked);
          }
          const candidate = event.candidates?.[0];
          const { usageMetadata } = event;
          if (!usageSent && usageMetadata) {
            usage = geminiUsage(usageMetadata);
          }
          
          for (const part of candidate?.content?.parts || []) {
            if (part.text && !part.thought) {
              if (options.onToken) options.onToken(part.text);
              yield { text: part.text };
            } else if (part.functionCall) {
              const toolCall = toToolCall(part);
              toolCalls.push(toolCall);
              options.onToolCall?.(toolCall);
            }
          }
          
          const blockReason = event.promptFeedback?.blockReason;
          if (candidate?.finishReason || blockReason) {
            const terminalUsage = !usageSent && usageMetadata ? usage : undefined;
            if (terminalUsage) usageSent = true;
            yield {
              finishReason: self.mapFinishReason(candidate?.finishReason, blockReason),
              toolCalls: toolCalls.length > 0 ? toolCalls : undefined,
              usage: terminalUsage,
            };
          }
        }
        if (!usageSent && usage) yield { usage };
      },
    }, options.signal);
  }

  async generateObject<T = any>(options: GenerateObjectOptions<T>): Promise<GenerateObjectResult<T>> {
    const { system, messages } = this.splitSystem(options.messages);
    const ask = `Respond with valid JSON matching this schema:\n${this.schemaText(options.schema)}`;
    const instruction = system ? `${system}\n\n${ask}` : ask;
    
    return this.withRetry(() => this.askFor(schemaFor('gemini', jsonSchemaOf(options.schema)), async (native) => {
      const response = await this.send('generateContent', {
        systemInstruction: { parts: [{ text: instruction }] },
        contents: this.formatMessages(messages),
        generationConfig: { ...this.generationConfig(options), responseMimeType: 'application/json', responseJsonSchema: native },
      }, options.signal);

      const data = await this.read(response);
      const candidate = data.candidates?.[0];
      const text = (candidate?.content?.parts || []).map((part: any) => (part.text && !part.thought ? part.text : '')).join('');
      const usage = geminiUsage(data.usageMetadata);
      return {
        object: await this.objectIn<T>(text, this.mapFinishReason(candidate?.finishReason, data.promptFeedback?.blockReason), options.schema, usage),
        usage,
        raw: data,
      };
    }), options.maxRetries, options.signal);
  }

  private send(method: string, body: unknown, signal?: AbortSignal): Promise<Response> {
    return this.post(`${this.baseUrl}/models/${this.modelId}:${method}`, { 'x-goog-api-key': this.apiKey }, body, 'Google', signal);
  }

  private requestBody(options: GenerateTextOptions) {
    const { system, messages } = this.splitSystem(options.messages);
    return {
      systemInstruction: system ? { parts: [{ text: system }] } : undefined,
      contents: this.formatMessages(messages),
      generationConfig: this.generationConfig(options),
      tools: options.tools ? this.formatTools(options.tools) : undefined,
      toolConfig: options.tools?.length ? this.formatToolChoice(options.toolChoice) : undefined,
    };
  }

  private generationConfig(options: GenerateTextOptions | GenerateObjectOptions) {
    return {
      temperature: options.temperature,
      maxOutputTokens: options.maxTokens ?? this.config.maxTokens,
      topP: options.topP,
      frequencyPenalty: options.frequencyPenalty,
      presencePenalty: options.presencePenalty,
      stopSequences: options.stop,
      seed: options.seed,
      thinkingConfig: geminiThinking(this.modelId, options.reasoningEffort),
    };
  }

  /** Gemini decides by itself (`auto`) when nothing is sent. */
  private formatToolChoice(choice: GenerateTextOptions['toolChoice']) {
    if (!choice || choice === 'auto') return undefined;
    return {
      functionCallingConfig: typeof choice === 'object'
        ? { mode: 'ANY', allowedFunctionNames: [choice.function.name] }
        : { mode: choice === 'required' ? 'ANY' : 'NONE' },
    };
  }

  protected formatMessages(messages: Message[]): GeminiContent[] {
    const result: GeminiContent[] = [];
    let previousRole: Message['role'] | undefined;
    
    for (const msg of messages) {
      if (msg.role === 'system') continue;
      
      const role = msg.role === 'assistant' ? 'model' : 'user';
      
      if (msg.role === 'tool') {
        // Gemini takes the results of parallel calls together, in one content.
        if (previousRole !== 'tool') result.push({ role: 'user', parts: [] });
        result[result.length - 1].parts.push({
          functionResponse: {
            id: sentCallId(msg.tool_call_id),
            name: msg.name || 'function',
            response: { result: msg.content },
          },
        });
      } else if (msg.role === 'assistant' && msg.tool_calls) {
        const parts: any[] = [];
        if (msg.content) parts.push({ text: msg.content });
        for (const tc of msg.tool_calls) {
          parts.push({
            functionCall: {
              id: sentCallId(tc.id),
              name: tc.function.name,
              args: toolCallInput(tc.function.arguments),
            },
            // Gemini 3 rejects the next turn if the signature is not sent back
            thoughtSignature: tc.thoughtSignature,
          });
        }
        result.push({ role: 'model', parts });
      } else {
        result.push({
          role,
          parts: convertContent<GeminiContent['parts'][number]>(msg.content, (text) => ({ text }), (image) => 'url' in image
            ? { fileData: { mimeType: image.mediaType, fileUri: image.url } }
            : { inlineData: { mimeType: image.mediaType, data: image.data } }),
        });
      }
      previousRole = msg.role;
    }
    
    // Gemini wants the user before a function call. A shortened chat can begin with one.
    if (result[0]?.parts.some((part) => part.functionCall)) result.unshift({ role: 'user', parts: [{ text: CHAT_SO_FAR }] });
    return result;
  }

  protected formatTools(tools: ToolDefinition[]): any[] {
    return [{
      functionDeclarations: tools.map(tool => {
        const schema = tool.parameters || { type: 'object', properties: {} };
        // `parameters` takes Gemini's own schema format, with types in capitals;
        // `parametersJsonSchema` takes JSON Schema. A request may use only one.
        const field = schema.type === 'OBJECT' ? 'parameters' : 'parametersJsonSchema';
        return {
          name: tool.name,
          description: tool.description || `Function ${tool.name}`,
          [field]: schema,
        };
      }),
    }];
  }

  private mapFinishReason(reason?: string | null, blockReason?: string): GenerateTextResult['finishReason'] {
    if (blockReason || BLOCKED_REASONS.has(reason ?? '')) return 'content_filter';
    if (reason === 'MAX_TOKENS') return 'length';
    // Such as MALFORMED_FUNCTION_CALL: Gemini stopped without a usable answer.
    return reason && reason !== 'STOP' ? 'error' : 'stop';
  }
}
