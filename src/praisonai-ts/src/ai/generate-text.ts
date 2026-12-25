/**
 * Generate Text - AI SDK Wrapper
 * 
 * Provides generateText and streamText functions that wrap the AI SDK.
 * These are the primary text generation primitives.
 */

import type { Message } from './types';
import { loadGoogleProvider, loadOpenAIProvider, requireAISDK } from './load-ai-sdk';
import { linkAbortSignal } from '../utils/abort-link';
import { checkModelObject, checkModelRequest } from '../model-harness/guard';
import { withDevTools } from './devtools';

export interface GenerateTextOptions {
  /** Model to use (e.g., 'gpt-6-luna', 'claude-3-sonnet', 'openai/gpt-6-luna') */
  model: string;
  /** Simple text prompt */
  prompt?: string;
  /** Chat messages (alternative to prompt) */
  messages?: Message[];
  /** System message */
  system?: string;
  /** Tools available to the model */
  tools?: Record<string, any>;
  /** Tool choice strategy */
  toolChoice?: 'auto' | 'none' | 'required' | { type: 'tool'; toolName: string };
  /** Maximum tokens to generate */
  maxTokens?: number;
  /** Temperature (0-2) */
  temperature?: number;
  /** Top P (0-1) */
  topP?: number;
  /** Top K */
  topK?: number;
  /** Presence penalty */
  presencePenalty?: number;
  /** Frequency penalty */
  frequencyPenalty?: number;
  /** Stop sequences */
  stopSequences?: string[];
  /** Seed for reproducibility */
  seed?: number;
  /** Maximum retries */
  maxRetries?: number;
  /** Abort signal */
  abortSignal?: AbortSignal;
  /** Additional headers */
  headers?: Record<string, string>;
  /** Maximum steps for tool calling */
  maxSteps?: number;
  /** Callback on step finish */
  onStepFinish?: (step: StepResult) => void | Promise<void>;
  /** Callback on finish */
  onFinish?: (result: GenerateTextResult) => void | Promise<void>;
}

export interface StepResult {
  text: string;
  toolCalls: ToolCall[];
  toolResults: ToolResult[];
  usage: TokenUsage;
  finishReason: string;
}

export interface ToolCall {
  toolCallId: string;
  toolName: string;
  args: any;
}

export interface ToolResult {
  toolCallId: string;
  toolName: string;
  result: any;
}

export interface TokenUsage {
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
}

export interface GenerateTextResult {
  /** Generated text */
  text: string;
  /** Tool calls made */
  toolCalls: ToolCall[];
  /** Tool results */
  toolResults: ToolResult[];
  /** Token usage */
  usage: TokenUsage;
  /** Finish reason */
  finishReason: string;
  /** All steps (for multi-step) */
  steps: StepResult[];
  /** Response messages */
  responseMessages: Message[];
  /** Warnings */
  warnings?: any[];
}

export interface StreamTextOptions extends GenerateTextOptions {
  /** Callback for each text chunk */
  onChunk?: (chunk: TextStreamPart) => void | Promise<void>;
}

export interface TextStreamPart {
  type: 'text-delta' | 'tool-call' | 'tool-result' | 'finish' | 'error';
  textDelta?: string;
  toolCall?: ToolCall;
  toolResult?: ToolResult;
  finishReason?: string;
  usage?: TokenUsage;
  error?: Error;
}

export interface StreamTextResult {
  /** Async iterator for text chunks */
  textStream: AsyncIterable<string>;
  /** Full text stream with all events */
  fullStream: AsyncIterable<TextStreamPart>;
  /** Promise that resolves to the final text */
  text: Promise<string>;
  /** Promise that resolves to tool calls */
  toolCalls: Promise<ToolCall[]>;
  /** Promise that resolves to tool results */
  toolResults: Promise<ToolResult[]>;
  /** Promise that resolves to usage */
  usage: Promise<TokenUsage>;
  /** Promise that resolves to finish reason */
  finishReason: Promise<string>;
  /** Promise that resolves to all steps */
  steps: Promise<StepResult[]>;
  /** Promise that resolves to response messages */
  responseMessages: Promise<Message[]>;
  /** Convert to Response object for streaming */
  toDataStreamResponse(options?: { headers?: Record<string, string> }): Response;
  /** Pipe to a writable stream */
  pipeDataStreamToResponse(response: any, options?: { headers?: Record<string, string> }): void;
}

/**
 * Resolve model string to AI SDK model instance
 */
async function resolveModel(modelString: string) {
  checkModelRequest(modelString);
  const sdk = await requireAISDK('aiGenerateText');

  // Parse provider/model format
  let provider = 'openai';
  let modelId = modelString;
  
  if (modelString.includes('/')) {
    const parts = modelString.split('/');
    provider = parts[0].toLowerCase();
    modelId = parts.slice(1).join('/');
  } else {
    // Infer provider from model name
    if (modelString.startsWith('claude')) {
      provider = 'anthropic';
    } else if (modelString.startsWith('gemini')) {
      provider = 'google';
    } else if (modelString.startsWith('gpt') || modelString.startsWith('o1') || modelString.startsWith('o3')) {
      provider = 'openai';
    }
  }

  // Load provider
  let providerModule: any;
  try {
    switch (provider) {
      case 'openai':
        return (await loadOpenAIProvider())(modelId);
      case 'anthropic':
        providerModule = await import('@ai-sdk/anthropic');
        return providerModule.anthropic(modelId);
      case 'google':
        return (await loadGoogleProvider())(modelId);
      default:
        // Try OpenAI-compatible
        return (await loadOpenAIProvider())(modelId);
    }
  } catch (error: any) {
    const { getInstallHint } = await import('../llm/providers/ai-sdk/provider-map');
    throw new Error(`Failed to load provider '${provider}': ${error.message}. ${getInstallHint(provider)}`);
  }
}

/**
 * Generate text using a language model.
 * 
 * @example Simple prompt
 * ```typescript
 * const result = await generateText({
 *   model: 'gpt-6-luna',
 *   prompt: 'What is the capital of France?'
 * });
 * console.log(result.text);
 * ```
 * 
 * @example Chat messages
 * ```typescript
 * const result = await generateText({
 *   model: 'claude-3-sonnet',
 *   messages: [
 *     { role: 'user', content: 'Hello!' }
 *   ]
 * });
 * ```
 * 
 * @example With tools
 * ```typescript
 * const result = await generateText({
 *   model: 'gpt-6-luna',
 *   prompt: 'What is the weather in Paris?',
 *   tools: {
 *     getWeather: {
 *       description: 'Get weather for a city',
 *       parameters: z.object({ city: z.string() }),
 *       execute: async ({ city }) => `Weather in ${city}: 20°C`
 *     }
 *   },
 *   maxSteps: 5
 * });
 * ```
 */
export async function generateText(options: GenerateTextOptions): Promise<GenerateTextResult> {
  const sdk = await requireAISDK('aiGenerateText');
  const { fromSDKResult, fromSDKStep, toSDKPrompt, toSDKStepLimit, toSDKTools } = await import('./sdk-compat');

  // Handle both string model names and pre-resolved model objects
  const model = typeof options.model === 'string' 
    ? await resolveModel(options.model)
    : options.model;
  if (typeof options.model !== 'string') checkModelObject(model);

  const result = await sdk.generateText({
    model: withDevTools(model, sdk),
    prompt: options.prompt,
    ...toSDKPrompt(options.system, options.messages, sdk),
    tools: toSDKTools(options.tools, sdk),
    toolChoice: options.toolChoice,
    maxOutputTokens: options.maxTokens,
    maxTokens: options.maxTokens,
    temperature: options.temperature,
    topP: options.topP,
    topK: options.topK,
    presencePenalty: options.presencePenalty,
    frequencyPenalty: options.frequencyPenalty,
    stopSequences: options.stopSequences,
    seed: options.seed,
    maxRetries: options.maxRetries,
    abortSignal: options.abortSignal,
    headers: options.headers,
    ...toSDKStepLimit(options.maxSteps, sdk),
    onStepFinish: options.onStepFinish && ((step: any) => options.onStepFinish!(fromSDKStep(step))),
    onFinish: options.onFinish && ((event: any) => options.onFinish!(fromSDKResult(event))),
  });

  return fromSDKResult(result);
}

/**
 * Stream text using a language model.
 * 
 * @example Simple streaming
 * ```typescript
 * const result = await streamText({
 *   model: 'gpt-6-luna',
 *   prompt: 'Write a poem about AI'
 * });
 * 
 * for await (const chunk of result.textStream) {
 *   process.stdout.write(chunk);
 * }
 * ```
 * 
 * @example With tools and multi-step
 * ```typescript
 * const result = await streamText({
 *   model: 'gpt-6-luna',
 *   prompt: 'Search for AI news and summarize',
 *   tools: { webSearch },
 *   maxSteps: 5,
 *   onChunk: (chunk) => console.log(chunk)
 * });
 * 
 * const text = await result.text;
 * ```
 */
export async function streamText(options: StreamTextOptions): Promise<StreamTextResult> {
  const sdk = await requireAISDK('aiStreamText');
  const { fromSDKResult, fromSDKStep, fromSDKStream, fromSDKStreamPart, toSDKPrompt, toSDKStepLimit, toSDKTools } = await import('./sdk-compat');

  // Handle both string model names and pre-resolved model objects
  const model = typeof options.model === 'string' 
    ? await resolveModel(options.model)
    : options.model;
  if (typeof options.model !== 'string') checkModelObject(model);

  // Leaving the answer early stops the model, as the caller's own signal does.
  const run = linkAbortSignal(options.abortSignal);
  const result = sdk.streamText({
    model: withDevTools(model, sdk),
    prompt: options.prompt,
    ...toSDKPrompt(options.system, options.messages, sdk),
    tools: toSDKTools(options.tools, sdk),
    toolChoice: options.toolChoice,
    maxOutputTokens: options.maxTokens,
    maxTokens: options.maxTokens,
    temperature: options.temperature,
    topP: options.topP,
    topK: options.topK,
    presencePenalty: options.presencePenalty,
    frequencyPenalty: options.frequencyPenalty,
    stopSequences: options.stopSequences,
    seed: options.seed,
    maxRetries: options.maxRetries,
    abortSignal: run.signal,
    headers: options.headers,
    ...toSDKStepLimit(options.maxSteps, sdk),
    onStepFinish: options.onStepFinish && ((step: any) => options.onStepFinish!(fromSDKStep(step))),
    onFinish: (event: any) => {
      run.unlink();
      return options.onFinish?.(fromSDKResult(event));
    },
    // ai 5+ passes `{ chunk }`; the wrapper stays readable for code that used it.
    onChunk: options.onChunk ? async (event: any) => {
      await options.onChunk!({ ...event, ...fromSDKStreamPart(event.chunk ?? event) } as TextStreamPart);
    } : undefined,
  });

  return fromSDKStream(result, run);
}
