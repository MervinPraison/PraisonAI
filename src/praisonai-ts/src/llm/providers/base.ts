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
import { DEFAULT_MAX_RETRIES, withRetries } from '../retry';
import { jsonSchemaOf } from '../../schema/to-json-schema';
import { linkAbortSignal } from '../../utils/abort-link';
import { timerDelay } from '../../utils/timers';
import { setHidden, withoutKeys } from '../../utils/hidden';

/** Stands for the user in a chat that begins with the model, where the provider refuses that. */
export const CHAT_SO_FAR = '(The conversation so far:)';

export abstract class BaseProvider implements LLMProvider {
  abstract readonly providerId: string;
  readonly modelId: string;
  protected config!: ProviderConfig;
  /** The caller's own `timeout`; the default below is not applied here. */
  private readonly timeLimit?: number;

  constructor(modelId: string, config: ProviderConfig = {}) {
    this.modelId = modelId;
    this.timeLimit = config.timeout;
    setHidden(this, {
      config: { maxRetries: DEFAULT_MAX_RETRIES, timeout: 600_000, ...config },
    });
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

  /** POST `body` through the caller's `fetch`, if any, and return the answer once it starts. */
  protected async post(
    url: string, headers: Record<string, string>, body: unknown, provider: string, signal?: AbortSignal
  ): Promise<Response> {
    const link = this.timeLimit ? linkAbortSignal(signal) : undefined;
    let expired: Error | undefined;
    const timer = link && setTimeout(() => {
      expired = Object.assign(new Error('Request timed out.'), { code: 'TIMEOUT' });
      link.abort(expired);
    }, timerDelay(this.timeLimit!));
    try {
      const response = await (this.config.fetch ?? fetch)(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...headers },
        body: JSON.stringify(body),
        signal: link?.signal ?? signal,
      });
      if (!response.ok) {
        const refused = await this.httpError(response, provider);
        refused.message = withoutKeys(refused.message, headers);
        throw refused;
      }
      return response;
    } catch (error) {
      link?.unlink();
      throw expired ?? error;
    } finally {
      clearTimeout(timer);
    }
  }

  /** The schema of a structured answer, as text for the model. */
  protected schemaText(schema: unknown): string {
    return JSON.stringify(jsonSchemaOf(schema), null, 2);
  }

  /** The error for a refused request: the provider's own message, and what a retry needs to know. */
  protected async httpError(response: Response, provider: string): Promise<Error> {
    const { error } = (await response.json().catch(() => null)) ?? {};
    return Object.assign(new Error(error?.message || `${provider} API error: ${response.status}`), {
      status: response.status,
      type: error?.type ?? error?.status,
      headers: response.headers,
    });
  }

  /** Throws while `allowModelRequests(false)` blocks real requests. */
  protected checkRequest(): void {
    checkModelRequest(this.modelId);
  }

  /** Run `fn`, and again after a rate limit, server error or lost connection. */
  protected async withRetry<T>(
    fn: () => Promise<T>,
    maxRetries: number = this.config.maxRetries ?? DEFAULT_MAX_RETRIES,
    signal?: AbortSignal
  ): Promise<T> {
    return withRetries(() => {
      this.checkRequest();
      return fn();
    }, { maxRetries, signal });
  }

  /** This client, for a caller that does its own retries. */
  withMaxRetries(maxRetries: number): this {
    return setHidden(Object.create(this), { config: { ...this.config, maxRetries } });
  }
}
