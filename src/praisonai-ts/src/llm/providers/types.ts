/**
 * LLM Provider Types - Core type definitions for the provider abstraction layer
 */

export interface Message {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string | null;
  name?: string;
  tool_call_id?: string;
  tool_calls?: ToolCall[];
}

export interface ToolCall {
  id: string;
  type: 'function';
  function: {
    name: string;
    arguments: string;
  };
  /** Opaque Gemini reasoning signature, replayed with the call on later turns */
  thoughtSignature?: string;
}

export interface ToolDefinition {
  name: string;
  description?: string;
  parameters?: Record<string, any>;
}

export interface TokenUsage {
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
}

export interface GenerateTextOptions {
  messages: Message[];
  temperature?: number;
  maxTokens?: number;
  tools?: ToolDefinition[];
  toolChoice?: 'auto' | 'none' | 'required' | { type: 'function'; function: { name: string } };
  stop?: string[];
  topP?: number;
  frequencyPenalty?: number;
  presencePenalty?: number;
  /** Abort signal for cancellation — aborts the underlying HTTP request */
  signal?: AbortSignal;
}

export interface GenerateTextResult {
  text: string;
  toolCalls?: ToolCall[];
  usage: TokenUsage;
  finishReason: 'stop' | 'length' | 'tool_calls' | 'content_filter' | 'error';
  raw?: any;
}

export interface StreamTextOptions extends GenerateTextOptions {
  onToken?: (token: string) => void;
  onToolCall?: (toolCall: ToolCall) => void;
}

export interface StreamChunk {
  text?: string;
  toolCalls?: ToolCall[];
  usage?: Partial<TokenUsage>;
  finishReason?: string;
}

export interface GenerateObjectOptions<T = any> {
  messages: Message[];
  schema: Record<string, any> | any; // JSON Schema or Zod schema
  temperature?: number;
  maxTokens?: number;
  maxRetries?: number;
  /** Abort signal for cancellation — aborts the underlying HTTP request */
  signal?: AbortSignal;
}

export interface GenerateObjectResult<T = any> {
  object: T;
  usage: TokenUsage;
  raw?: any;
}

export interface ProviderConfig {
  apiKey?: string;
  baseUrl?: string;
  maxRetries?: number;
  /** Milliseconds to wait for an answer to start. */
  timeout?: number;
  /** Most tokens to write in an answer, for calls that do not say. */
  maxTokens?: number;
  defaultModel?: string;
  /**
   * Custom fetch implementation. Lets a host route provider egress through
   * native code (e.g. a Tauri command), keeping the API key out of the JS
   * heap and avoiding CORS for embedded webviews. Implies browser support.
   */
  fetch?: typeof fetch;
  /**
   * Force-enable the OpenAI SDK's browser guard. Auto-detected for
   * browser-like runtimes when omitted.
   */
  dangerouslyAllowBrowser?: boolean;
}

/**
 * Base interface for all LLM providers
 */
export interface LLMProvider {
  readonly providerId: string;
  readonly modelId: string;

  generateText(options: GenerateTextOptions): Promise<GenerateTextResult>;
  streamText(options: StreamTextOptions): Promise<AsyncIterable<StreamChunk>>;
  generateObject<T = any>(options: GenerateObjectOptions<T>): Promise<GenerateObjectResult<T>>;
  /** The same client with another number of retries. An Agent with `retry` asks for 0, as it counts the tries itself. */
  withMaxRetries?(maxRetries: number): LLMProvider;
}

/**
 * Provider factory function type
 */
export type ProviderFactory = (modelId: string, config?: ProviderConfig) => LLMProvider;
