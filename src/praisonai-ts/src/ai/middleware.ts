/**
 * Middleware - AI SDK Wrapper
 * 
 * Provides middleware utilities for caching, logging, and model wrapping.
 */

import { AISDKModelProvider } from '../llm/providers/ai-sdk/model-object';
import { isAISDKModelObject, type AISDKModelObject } from '../llm/providers/ai-sdk/model-object-types';
import type { GenerateTextOptions, LLMProvider } from '../llm/providers/types';
import { redactText } from '../observability/redact';
import { isSchemaObject, toJsonSchema } from '../schema/to-json-schema';
import { randomUUID } from '../utils/uuid';

export interface Middleware {
  /** Middleware name */
  name: string;
  /** Transform request before sending */
  transformRequest?: (request: MiddlewareRequest) => Promise<MiddlewareRequest> | MiddlewareRequest;
  /** Transform response after receiving */
  transformResponse?: (response: MiddlewareResponse) => Promise<MiddlewareResponse> | MiddlewareResponse;
  /** Handle errors */
  onError?: (error: Error) => Promise<void> | void;
}

export interface MiddlewareRequest {
  model: string;
  /** The provider and the address the request goes to. Set by `wrapModel()`. */
  server?: string;
  prompt?: string;
  messages?: any[];
  system?: string;
  tools?: Record<string, any>;
  [key: string]: any;
}

export interface MiddlewareResponse {
  text?: string;
  object?: any;
  toolCalls?: any[];
  usage?: {
    promptTokens: number;
    completionTokens: number;
    totalTokens: number;
  };
  [key: string]: any;
}

export interface MiddlewareConfig {
  /** Enable caching */
  cache?: boolean;
  /** Cache TTL in seconds */
  cacheTTL?: number;
  /** Enable logging */
  logging?: boolean;
  /** Log level */
  logLevel?: 'debug' | 'info' | 'warn' | 'error';
  /** Custom middlewares */
  middlewares?: Middleware[];
}

// In-memory cache for middleware
const responseCache = new Map<string, { response: any; timestamp: number }>();

/**
 * Create a caching middleware: the same request gets the same answer for `ttl` seconds.
 *
 * Without a `keyGenerator` the key is the whole request as text, so that every message,
 * setting, tool and server counts; `apiKey` and `headers` are left out. A request that has no
 * complete text form, one with a `Blob` for example, is not cached.
 * 
 * @example
 * ```typescript
 * const cachingMiddleware = createCachingMiddleware({
 *   ttl: 3600, // 1 hour
 *   // `wrapModel()` sets `messages`, your own `applyMiddleware()` calls often `prompt`.
 *   keyGenerator: ({ model, prompt, messages }) => JSON.stringify([model, prompt, messages])
 * });
 * ```
 */
export function createCachingMiddleware(options?: {
  ttl?: number;
  keyGenerator?: (request: MiddlewareRequest) => string;
  storage?: {
    get: (key: string) => Promise<any>;
    set: (key: string, value: any, ttl?: number) => Promise<void>;
  };
}): Middleware {
  const ttl = options?.ttl ?? 3600;
  const keyGenerator = options?.keyGenerator ?? defaultKeyGenerator;
  const storage = options?.storage;

  return {
    name: 'caching',
    transformRequest: async (request) => {
      const key = keyGenerator(request);
      if (key === undefined) return request;

      if (storage) {
        const cached = await storage.get(key);
        if (cached) {
          (request as any).__cached = cached;
          (request as any).__cacheHit = true;
        }
      } else {
        const cached = responseCache.get(key);
        if (cached && Date.now() - cached.timestamp < ttl * 1000) {
          (request as any).__cached = cached.response;
          (request as any).__cacheHit = true;
        }
      }
      
      (request as any).__cacheKey = key;
      return request;
    },
    transformResponse: async (response) => {
      const key = (response as any).__cacheKey;
      if (key && !(response as any).__cacheHit) {
        if (storage) {
          await storage.set(key, response, ttl);
        } else {
          responseCache.set(key, { response, timestamp: Date.now() });
        }
      }
      return response;
    },
  };
}

/**
 * Create a logging middleware.
 * 
 * @example
 * ```typescript
 * const loggingMiddleware = createLoggingMiddleware({
 *   level: 'debug',
 *   onRequest: (request) => console.log('Request:', request),
 *   onResponse: (response) => console.log('Response:', response)
 * });
 * ```
 */
export function createLoggingMiddleware(options?: {
  level?: 'debug' | 'info' | 'warn' | 'error';
  onRequest?: (request: MiddlewareRequest) => void;
  onResponse?: (response: MiddlewareResponse) => void;
  onError?: (error: Error) => void;
}): Middleware {
  const level = options?.level ?? 'info';
  const log = (msg: string, data?: any) => {
    const timestamp = new Date().toISOString();
    console[level](`[${timestamp}] ${msg}`, data ?? '');
  };

  return {
    name: 'logging',
    transformRequest: async (request) => {
      log('AI Request', { model: request.model, hasPrompt: !!request.prompt, hasMessages: !!request.messages });
      options?.onRequest?.(request);
      return request;
    },
    transformResponse: async (response) => {
      log('AI Response', { hasText: !!response.text, hasObject: !!response.object, usage: response.usage });
      options?.onResponse?.(response);
      return response;
    },
    onError: async (error) => {
      log('AI Error', { message: error.message });
      options?.onError?.(error);
    },
  };
}

/** What `serverOf` found, so that a model keeps its server when it is wrapped or copied. */
const servers = new WeakMap<object, string>();

/**
 * The provider of a model object and the address it asks. When the address
 * cannot be read from it, a name that no other model has.
 */
function serverOf(model: any): string {
  const known = servers.get(model);
  if (known) return known;
  let address: unknown;
  try {
    // The providers of this package, then those of `@ai-sdk/...` packages.
    const { client, baseUrl, config } = model;
    address = client?.baseURL ?? baseUrl ?? config?.baseURL ?? config?.baseUrl ?? config?.url?.({ path: '', modelId: model.modelId });
    if (typeof address === 'function') address = address();
  } catch {
    // Not one of them.
  }
  const server = `${model.providerId ?? model.provider} ${typeof address === 'string' && address ? redactText(address) : randomUUID()}`;
  servers.set(model, server);
  return server;
}

/**
 * Put middleware around every request of a model object: one of `praisonai/openai`,
 * `/anthropic` and so on, or of an `@ai-sdk/...` package. The result is for the `llm`
 * option of an Agent.
 *
 * A middleware sees the conversation in `messages`, and `prompt` is not set. As it gets
 * the finished answer, a streamed answer arrives in one piece.
 * 
 * @example
 * ```typescript
 * import { openai } from 'praisonai/openai';
 * const model = wrapModel(openai('gpt-6-luna'), [
 *   createCachingMiddleware(),
 *   createLoggingMiddleware()
 * ]);
 * const agent = new Agent({ llm: model });
 * ```
 */
export function wrapModel(model: LLMProvider | AISDKModelObject, middlewares: Middleware[]): LLMProvider {
  const provider = isAISDKModelObject(model) ? new AISDKModelProvider(model) : model as LLMProvider;
  if (typeof provider?.generateText !== 'function') {
    throw new TypeError('wrapModel() needs a model object, such as openai("gpt-6-luna") from "praisonai/openai", not a model name.');
  }
  const server = serverOf(model);
  const run = <T>(options: object, call: (request: any) => Promise<T>): Promise<T> => applyMiddleware(
    middlewares,
    { ...options, model: provider.modelId, server },
    ({ model: _, server: __, ...request }) => call(request) as Promise<MiddlewareResponse>,
  ) as Promise<T>;
  const generateText = (options: GenerateTextOptions) => run(options, (request) => provider.generateText(request));

  const wrapped: LLMProvider = {
    providerId: provider.providerId,
    modelId: provider.modelId,
    generateText,
    generateObject: (options) => run(options, (request) => provider.generateObject(request)),
    async streamText({ onToken, onToolCall, ...options }) {
      const { text, toolCalls, usage, finishReason } = await generateText(options);
      return (async function* () {
        if (text) onToken?.(text);
        toolCalls?.forEach((call) => onToolCall?.(call));
        yield { text, toolCalls, usage, finishReason };
      })();
    },
    ...(provider.withMaxRetries
      ? {
        withMaxRetries: (retries: number) => {
          const copy = provider.withMaxRetries!(retries);
          servers.set(copy, server);
          return wrapModel(copy, middlewares);
        },
      }
      : {}),
  };
  servers.set(wrapped, server);
  return wrapped;
}

/**
 * Apply middleware to a request/response cycle.
 */
export async function applyMiddleware(
  middlewares: Middleware[],
  request: MiddlewareRequest,
  execute: (req: MiddlewareRequest) => Promise<MiddlewareResponse>
): Promise<MiddlewareResponse> {
  // Transform request through all middlewares
  let transformedRequest = request;
  for (const middleware of middlewares) {
    if (middleware.transformRequest) {
      transformedRequest = await middleware.transformRequest(transformedRequest);
    }
  }

  // Check for cache hit
  if ((transformedRequest as any).__cacheHit) {
    return (transformedRequest as any).__cached;
  }

  // Execute the actual request
  let response: MiddlewareResponse;
  try {
    response = await execute(transformedRequest);
    (response as any).__cacheKey = (transformedRequest as any).__cacheKey;
  } catch (error: any) {
    // Handle errors through middlewares
    for (const middleware of middlewares) {
      if (middleware.onError) {
        await middleware.onError(error);
      }
    }
    throw error;
  }

  // Transform response through all middlewares (in reverse order)
  let transformedResponse = response;
  for (const middleware of [...middlewares].reverse()) {
    if (middleware.transformResponse) {
      transformedResponse = await middleware.transformResponse(transformedResponse);
    }
  }

  return transformedResponse;
}

/** The whole request as text, or `undefined` when a part of it cannot be told from another one. */
function defaultKeyGenerator({ apiKey, headers, ...request }: MiddlewareRequest): string | undefined {
  try {
    return JSON.stringify(request, (name, value) => {
      // Notes of this middleware on the request, and what only says when to stop.
      if (name.startsWith('__') || (typeof AbortSignal !== 'undefined' && value instanceof AbortSignal)) return undefined;
      if (isSchemaObject(value)) return toJsonSchema(value);
      if (typeof value === 'function') return String(value);
      if (value && typeof value === 'object' && !Array.isArray(value) && Object.keys(value).length === 0) {
        const kind = Object.getPrototypeOf(value);
        // A Map, a Blob and the like look empty whatever they hold.
        if (kind && Object.getPrototypeOf(kind)) throw new TypeError('no text form');
      }
      return value;
    });
  } catch {
    return undefined;
  }
}

/**
 * Clear the response cache.
 */
export function clearCache(): void {
  responseCache.clear();
}

/**
 * Get cache statistics.
 */
export function getCacheStats(): { size: number; keys: string[] } {
  return {
    size: responseCache.size,
    keys: Array.from(responseCache.keys()),
  };
}
