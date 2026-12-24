/**
 * Google Provider - Implementation for Google Gemini API
 */

import { BaseProvider } from './base';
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
import { cutObjectError, readStreamChunk, untilFinished } from '../answer-outcome';

/** Finish reasons that mean Gemini withheld the answer. */
const BLOCKED_REASONS = new Set(['SAFETY', 'RECITATION', 'BLOCKLIST', 'PROHIBITED_CONTENT', 'SPII', 'IMAGE_SAFETY']);

interface GeminiContent {
  role: 'user' | 'model';
  parts: Array<{ text?: string; thought?: boolean; functionCall?: any; functionResponse?: any; thoughtSignature?: string }>;
}

interface GeminiUsageMetadata {
  promptTokenCount?: number;
  candidatesTokenCount?: number;
  thoughtsTokenCount?: number;
  totalTokenCount?: number;
}

export class GoogleProvider extends BaseProvider {
  readonly providerId = 'google';
  private apiKey: string;
  private baseUrl: string;

  constructor(modelId: string, config: ProviderConfig = {}) {
    super(modelId, config);
    this.apiKey = config.apiKey || getEnv('GOOGLE_API_KEY') || getEnv('GEMINI_API_KEY') || '';
    this.baseUrl = config.baseUrl || 'https://generativelanguage.googleapis.com/v1beta';
    
    if (!this.apiKey) {
      throw new Error('GOOGLE_API_KEY is required');
    }
  }

  async generateText(options: GenerateTextOptions): Promise<GenerateTextResult> {
    return this.withRetry(async () => {
      const { systemInstruction, contents } = this.formatRequest(options.messages);
      
      const response = await fetch(
        `${this.baseUrl}/models/${this.modelId}:generateContent`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'x-goog-api-key': this.apiKey },
          body: JSON.stringify({
            systemInstruction: systemInstruction ? { parts: [{ text: systemInstruction }] } : undefined,
            contents,
            generationConfig: {
              temperature: options.temperature ?? 0.7,
              maxOutputTokens: options.maxTokens,
              topP: options.topP,
              stopSequences: options.stop,
            },
            tools: options.tools ? this.formatTools(options.tools) : undefined,
          }),
          signal: options.signal,
        }
      );

      if (!response.ok) {
        throw await this.apiError(response);
      }

      const data = await response.json();
      const candidate = data.candidates?.[0];
      
      let text = '';
      const toolCalls: ToolCall[] = [];
      
      for (const part of candidate?.content?.parts || []) {
        if (part.text && !part.thought) {
          text += part.text;
        } else if (part.functionCall) {
          toolCalls.push({
            id: `call_${Math.random().toString(36).substr(2, 9)}`,
            type: 'function',
            function: {
              name: part.functionCall.name,
              arguments: JSON.stringify(part.functionCall.args || {}),
            },
            thoughtSignature: part.thoughtSignature,
          });
        }
      }

      return {
        text,
        toolCalls: toolCalls.length > 0 ? toolCalls : undefined,
        usage: this.mapUsage(data.usageMetadata),
        finishReason: this.mapFinishReason(candidate?.finishReason, data.promptFeedback?.blockReason),
        raw: data,
      };
    }, undefined, options.signal);
  }

  async streamText(options: StreamTextOptions): Promise<AsyncIterable<StreamChunk>> {
    const self = this;
    const { systemInstruction, contents } = this.formatRequest(options.messages);
    
    return untilFinished<StreamChunk>({
      async *[Symbol.asyncIterator]() {
        // Nothing has reached the caller yet, so a failed open can be retried.
        const response = await self.withRetry(async () => {
          const response = await fetch(
            `${self.baseUrl}/models/${self.modelId}:streamGenerateContent?alt=sse`,
            {
              method: 'POST',
              headers: { 'Content-Type': 'application/json', 'x-goog-api-key': self.apiKey },
              body: JSON.stringify({
                systemInstruction: systemInstruction ? { parts: [{ text: systemInstruction }] } : undefined,
                contents,
                generationConfig: {
                  temperature: options.temperature ?? 0.7,
                  maxOutputTokens: options.maxTokens,
                },
                tools: options.tools ? self.formatTools(options.tools) : undefined,
              }),
              signal: options.signal,
            }
          );

          if (!response.ok) {
            throw await self.apiError(response);
          }
          return response;
        }, undefined, options.signal);

        const reader = response.body?.getReader();
        if (!reader) throw new Error('No response body');

        const decoder = new TextDecoder();
        let buffer = '';
        const toolCalls: ToolCall[] = [];
        let usage: TokenUsage | undefined;
        let usageSent = false;

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split('\n');
          buffer = lines.pop() || '';

          for (const line of lines) {
            if (!line.startsWith('data: ')) continue;
            const data = line.slice(6);
            if (data === '[DONE]') continue;

            try {
              const event = JSON.parse(data);
              if (event.error) {
                throw Object.assign(new Error(event.error.message || 'Google API error'), { status: event.error.code });
              }
              const candidate = event.candidates?.[0];
              const usageMetadata: GeminiUsageMetadata | undefined = event.usageMetadata;
              if (!usageSent && usageMetadata) {
                usage = self.mapUsage(usageMetadata);
              }
              
              for (const part of candidate?.content?.parts || []) {
                if (part.text && !part.thought) {
                  if (options.onToken) options.onToken(part.text);
                  yield { text: part.text };
                } else if (part.functionCall) {
                  toolCalls.push({
                    id: `call_${Math.random().toString(36).substr(2, 9)}`,
                    type: 'function',
                    function: {
                      name: part.functionCall.name,
                      arguments: JSON.stringify(part.functionCall.args || {}),
                    },
                    thoughtSignature: part.thoughtSignature,
                  });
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
            } catch (e) {
              // Skip malformed JSON
              if (!(e instanceof SyntaxError)) throw e;
            }
          }
        }
        if (!usageSent && usage) yield { usage };
      },
    }, readStreamChunk, options.signal);
  }

  async generateObject<T = any>(options: GenerateObjectOptions<T>): Promise<GenerateObjectResult<T>> {
    const { systemInstruction, contents } = this.formatRequest(options.messages);
    
    return this.withRetry(async () => {
      const response = await fetch(
        `${this.baseUrl}/models/${this.modelId}:generateContent`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'x-goog-api-key': this.apiKey },
          body: JSON.stringify({
            systemInstruction: systemInstruction 
              ? { parts: [{ text: `${systemInstruction}\n\nRespond with valid JSON matching this schema:\n${JSON.stringify(options.schema, null, 2)}` }] }
              : { parts: [{ text: `Respond with valid JSON matching this schema:\n${JSON.stringify(options.schema, null, 2)}` }] },
            contents,
            generationConfig: {
              temperature: options.temperature ?? 0.7,
              maxOutputTokens: options.maxTokens,
              responseMimeType: 'application/json',
            },
          }),
          signal: options.signal,
        }
      );

      if (!response.ok) {
        throw await this.apiError(response);
      }

      const data = await response.json();
      const candidate = data.candidates?.[0];
      let text = '';
      
      for (const part of candidate?.content?.parts || []) {
        if (part.text && !part.thought) text += part.text;
      }

      if (candidate?.finishReason === 'MAX_TOKENS') throw cutObjectError(text);

      let parsed: T;
      try {
        parsed = JSON.parse(text);
      } catch (e) {
        // Try to extract JSON from text
        const jsonMatch = text.match(/\{[\s\S]*\}/);
        if (!jsonMatch) throw new Error(`No JSON found: ${text}`);
        parsed = JSON.parse(jsonMatch[0]);
      }

      return {
        object: parsed,
        usage: this.mapUsage(data.usageMetadata),
        raw: data,
      };
    }, undefined, options.signal);
  }

  private async apiError(response: Response): Promise<Error> {
    const error = await response.json().catch(() => ({}));
    return Object.assign(new Error(error.error?.message || `Google API error: ${response.status}`), {
      status: response.status,
    });
  }

  private formatRequest(messages: Message[]): { systemInstruction: string | null; contents: GeminiContent[] } {
    const systemMessages = messages.filter(m => m.role === 'system');
    const otherMessages = messages.filter(m => m.role !== 'system');
    const systemInstruction = systemMessages.length > 0 
      ? systemMessages.map(m => m.content).join('\n')
      : null;
    
    return {
      systemInstruction,
      contents: this.formatMessages(otherMessages),
    };
  }

  protected formatMessages(messages: Message[]): GeminiContent[] {
    const result: GeminiContent[] = [];
    
    for (const msg of messages) {
      if (msg.role === 'system') continue;
      
      const role = msg.role === 'assistant' ? 'model' : 'user';
      
      if (msg.role === 'tool') {
        result.push({
          role: 'user',
          parts: [{
            functionResponse: {
              name: msg.name || 'function',
              response: { result: msg.content },
            },
          }],
        });
      } else if (msg.role === 'assistant' && msg.tool_calls) {
        const parts: any[] = [];
        if (msg.content) parts.push({ text: msg.content });
        for (const tc of msg.tool_calls) {
          parts.push({
            functionCall: {
              name: tc.function.name,
              args: JSON.parse(tc.function.arguments),
            },
            // Gemini 3 rejects the next turn if the signature is not sent back
            thoughtSignature: tc.thoughtSignature,
          });
        }
        result.push({ role: 'model', parts });
      } else {
        result.push({
          role,
          parts: [{ text: msg.content || '' }],
        });
      }
    }
    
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

  // Thinking models report thought tokens separately from candidatesTokenCount;
  // they are billed as output, so count them as completion tokens.
  private mapUsage(usage?: GeminiUsageMetadata): TokenUsage {
    return {
      promptTokens: usage?.promptTokenCount ?? 0,
      completionTokens: (usage?.candidatesTokenCount ?? 0) + (usage?.thoughtsTokenCount ?? 0),
      totalTokens: usage?.totalTokenCount ?? 0,
    };
  }

  private mapFinishReason(reason?: string | null, blockReason?: string): GenerateTextResult['finishReason'] {
    if (blockReason || BLOCKED_REASONS.has(reason ?? '')) return 'content_filter';
    if (reason === 'MAX_TOKENS') return 'length';
    // Such as MALFORMED_FUNCTION_CALL: Gemini stopped without a usable answer.
    return reason && reason !== 'STOP' ? 'error' : 'stop';
  }
}
