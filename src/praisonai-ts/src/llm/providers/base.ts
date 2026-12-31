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
  TokenUsage,
  Message,
  ToolDefinition,
} from './types';
import type { LLMError } from '../../errors-base';
import { checkModelRequest } from '../../model-harness/guard';
import { readObject, readStreamChunk, refusedError, untilFinished, withUsage } from '../answer-outcome';
import { checkHeaders, jsonOrText, nameModel, noAnswer, readJson, statusIn, toModelError, type AskedModel } from '../model-error';
import { DEFAULT_MAX_RETRIES, withRetries } from '../retry';
import { readEventData } from '../sse';
import { allJsonIn } from '../../schema/json-in-text';
import { jsonSchemaOf } from '../../schema/to-json-schema';
import { linkAbortSignal } from '../../utils/abort-link';
import { timerDelay } from '../../utils/timers';
import { setHidden } from '../../utils/hidden';

/** Stands for the user in a chat that begins with the model, where the provider refuses that. */
export const CHAT_SO_FAR = '(The conversation so far:)';

/** A refusal that names the schema field or its limits, or that does not say what was wrong, as Gemini often does. */
const MAY_BE_THE_SCHEMA = /schema|grammar|structured|(output|response).?(config\.)?(format|mime.?type)|json.?(mode|output)|contains an invalid argument|API error: 400(?: \{\})?$/i;

export abstract class BaseProvider implements LLMProvider {
  abstract readonly providerId: string;
  readonly modelId: string;
  protected config!: ProviderConfig;
  /** Of a provider that is asked here and not through a client. */
  protected apiKey?: string;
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
    const sent = { 'Content-Type': 'application/json', ...headers };
    const link = this.timeLimit ? linkAbortSignal(signal) : undefined;
    let expired: Error | undefined;
    const timer = link && setTimeout(() => {
      expired = Object.assign(new Error('Request timed out.'), { code: 'TIMEOUT' });
      link.abort(expired);
    }, timerDelay(this.timeLimit!));
    try {
      checkHeaders(sent);
      const response = await (this.config.fetch ?? fetch)(url, {
        method: 'POST',
        headers: sent,
        body: JSON.stringify(body),
        signal: link?.signal ?? signal,
      });
      if (!response.ok) throw await this.httpError(response, provider);
      return response;
    } catch (error) {
      link?.unlink();
      if (signal?.aborted) throw error;
      throw toModelError(expired ?? error, { ...this.asked, url, headers });
    } finally {
      clearTimeout(timer);
    }
  }

  protected get asked(): AskedModel {
    return { provider: this.providerId, model: this.modelId, headers: { 'api-key': this.apiKey } };
  }

  /** Claude and Gemini take the instructions apart from the conversation. */
  protected splitSystem(messages: Message[]): { system: string; messages: Message[] } {
    return {
      system: messages.filter((m) => m.role === 'system').map((m) => m.content).join('\n'),
      messages: messages.filter((m) => m.role !== 'system'),
    };
  }

  /** The body of an answer. The connection can still break while it comes. */
  protected async read(response: Response): Promise<any> {
    try {
      const answer = await readJson(response, undefined, this.asked.headers);
      if (answer?.error) throw this.refusal(answer.error, statusIn(answer.error), response);
      if (!answer || typeof answer !== 'object') throw new Error(noAnswer(JSON.stringify(answer), response.url, this.asked.headers));
      return answer;
    } catch (error) {
      throw toModelError(error, this.asked);
    }
  }

  /** The events of a streamed answer. A line that is not JSON is skipped. */
  protected async *events(response: Response): AsyncGenerator<any, void, undefined> {
    const noEvents = (text: string): Error => {
      const error = jsonOrText(text)?.error;
      return error ? this.refusal(error, statusIn(error), response) : new Error(noAnswer(text, response.url, this.asked.headers));
    };
    try {
      for await (const data of readEventData(response, noEvents)) {
        let event: any;
        try {
          event = JSON.parse(data);
        } catch {
          continue;
        }
        yield event;
      }
    } catch (error) {
      throw toModelError(error, this.asked);
    }
  }

  /** `chunks`, or an error when the answer is cut short. */
  protected async *whole(chunks: AsyncIterable<StreamChunk>, signal?: AbortSignal): AsyncGenerator<StreamChunk, void, undefined> {
    try {
      yield* untilFinished(chunks, readStreamChunk, signal);
    } catch (error) {
      throw nameModel(error, this.asked);
    }
  }

  /** The value of a structured answer, or the error that says why there is none. Of several, the last one that fits `schema`. The error carries `usage`. */
  protected async objectIn<T>(text: string, reason: GenerateTextResult['finishReason'], schema?: unknown, usage?: TokenUsage): Promise<T> {
    try {
      if (reason === 'content_filter') throw refusedError(text);
      if (schema && allJsonIn(text).length > 1) {
        const { checkAnswer } = await import('../../schema/check-answer');
        const checked = await checkAnswer(schema, text);
        if ('text' in checked) return readObject<T>(checked.text, false);
      }
      return readObject<T>(text, reason === 'length');
    } catch (error) {
      throw withUsage(nameModel(error, this.asked), usage);
    }
  }

  /**
   * Ask for a structured answer with `native`, the schema in the provider's own
   * form. The prompt has it as well, so a server that refuses the form (an older
   * model, a schema too large for it) is asked again without.
   */
  protected async askFor<T>(native: object | undefined, ask: (native?: object) => Promise<T>): Promise<T> {
    try {
      return await ask(native);
    } catch (error) {
      const { status, errorCategory, message } = error as LLMError & { status?: number };
      if (!native || status !== 400 || errorCategory !== 'format_error' || !MAY_BE_THE_SCHEMA.test(message)) throw error;
      return ask();
    }
  }

  /** The schema of a structured answer, as text for the model. */
  protected schemaText(schema: unknown): string {
    return JSON.stringify(jsonSchemaOf(schema), null, 2);
  }

  /** The error for a refused request: the provider's own message, and what a retry needs to know. */
  protected async httpError(response: Response, provider: string): Promise<Error> {
    const text = await response.text().catch(() => '');
    let error: any;
    try {
      ({ error } = JSON.parse(text));
    } catch {
      // Not from the provider but from something on the way to it.
    }
    return this.refusal(error ?? {}, response.status, response, `${provider} API error: ${response.status} ${text}`.trim());
  }

  private refusal(error: any, status: number | undefined, response: Response, otherwise = JSON.stringify(error)): Error {
    const headers = new Headers(response.headers);
    // Gemini says in the answer how long to wait.
    const wait = error?.details?.find?.((detail: any) => detail?.retryDelay)?.retryDelay ?? /retry in ([\d.]+)s/i.exec(error?.message)?.[1];
    if (wait && !headers.has('retry-after')) headers.set('retry-after', String(Number.parseFloat(wait)));
    return Object.assign(new Error(error?.message || otherwise), {
      status,
      type: error?.type ?? error?.status,
      headers,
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
    try {
      return await withRetries(() => {
        this.checkRequest();
        return fn();
      }, { maxRetries, signal });
    } catch (error) {
      throw nameModel(error, this.asked);
    }
  }

  /** This client, for a caller that does its own retries. */
  withMaxRetries(maxRetries: number): this {
    return setHidden(Object.create(this), { config: { ...this.config, maxRetries } });
  }
}
