/**
 * Base Provider - Abstract base class for LLM providers
 */

import type {
  LLMProvider,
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
import { checkModelRequest } from '../../model-harness/guard';
import { cancelledOr } from '../answer-outcome';

export abstract class BaseProvider implements LLMProvider {
  abstract readonly providerId: string;
  readonly modelId: string;
  protected config: ProviderConfig;

  constructor(modelId: string, config: ProviderConfig = {}) {
    this.modelId = modelId;
    this.config = {
      maxRetries: 3,
      timeout: 60000,
      ...config,
    };
  }

  abstract generateText(options: GenerateTextOptions): Promise<GenerateTextResult>;
  abstract streamText(options: StreamTextOptions): Promise<AsyncIterable<StreamChunk>>;
  abstract generateObject<T = any>(options: GenerateObjectOptions<T>): Promise<GenerateObjectResult<T>>;

  /**
   * Convert tool definitions to provider-specific format
   */
  protected abstract formatTools(tools: ToolDefinition[]): any[];

  /**
   * Convert messages to provider-specific format
   */
  protected abstract formatMessages(messages: Message[]): any[];

  /**
   * Retry logic with exponential backoff. Aborting `signal` ends the wait too.
   */
  protected async withRetry<T>(
    fn: () => Promise<T>,
    maxRetries: number = this.config.maxRetries ?? 3,
    signal?: AbortSignal
  ): Promise<T> {
    let lastError: Error | undefined;
    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      checkModelRequest(this.modelId);
      try {
        return await fn();
      } catch (error: any) {
        if (signal?.aborted) throw cancelledOr(error, signal);
        lastError = error;
        // Check if error is retryable (rate limit, server error)
        const isRetryable = 
          error.status === 429 || 
          error.status >= 500 ||
          error.code === 'ECONNRESET' ||
          error.code === 'ETIMEDOUT';
        
        if (!isRetryable || attempt === maxRetries) {
          throw error;
        }
        
        // Exponential backoff
        const delay = Math.min(1000 * Math.pow(2, attempt), 30000);
        await new Promise<void>(resolve => {
          const done = () => {
            clearTimeout(timer);
            signal?.removeEventListener('abort', done);
            resolve();
          };
          const timer = setTimeout(done, delay);
          signal?.addEventListener('abort', done, { once: true });
        });
        if (signal?.aborted) throw cancelledOr(error, signal);
      }
    }
    throw lastError;
  }
}
