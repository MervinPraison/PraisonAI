/**
 * Generate Object - AI SDK Wrapper
 * 
 * Provides generateObject and streamObject functions for structured output generation.
 */

import type { Message } from './types';
import { requireAISDK } from './load-ai-sdk';
import { resolveModel } from './models';
import { toAISDKSchema } from '../llm/providers/ai-sdk/adapter';
import { Logger } from '../utils/logger';

export interface GenerateObjectOptions<T = unknown> {
  /** Model to use */
  model: string;
  /** Schema for the output (Zod schema or JSON schema) */
  schema: any;
  /** Schema name for the output */
  schemaName?: string;
  /** Schema description */
  schemaDescription?: string;
  /** Output mode: 'object' | 'array' | 'enum' | 'no-schema' */
  mode?: 'object' | 'array' | 'enum' | 'no-schema';
  /** Simple text prompt */
  prompt?: string;
  /** Chat messages */
  messages?: Message[];
  /** System message */
  system?: string;
  /** Maximum tokens */
  maxTokens?: number;
  /** Temperature */
  temperature?: number;
  /** Top P */
  topP?: number;
  /** Maximum retries */
  maxRetries?: number;
  /** Abort signal */
  abortSignal?: AbortSignal;
  /** Additional headers */
  headers?: Record<string, string>;
  /** Callback on finish */
  onFinish?: (result: GenerateObjectResult<T>) => void | Promise<void>;
}

export interface GenerateObjectResult<T = unknown> {
  /** Generated object */
  object: T;
  /** Token usage */
  usage: {
    promptTokens: number;
    completionTokens: number;
    totalTokens: number;
  };
  /** Finish reason */
  finishReason: string;
  /** Warnings */
  warnings?: any[];
}

export interface StreamObjectOptions<T = unknown> extends GenerateObjectOptions<T> {
  /** Called with the object as far as it has arrived. The answer is then read for you: `await result.object` is enough. */
  onPartialObject?: (partial: Partial<T>) => void | Promise<void>;
}

export interface StreamObjectResult<T = unknown> {
  /** Async iterator for partial objects */
  partialObjectStream: AsyncIterable<Partial<T>>;
  /** Promise that resolves to the final object */
  object: Promise<T>;
  /** Promise that resolves to usage */
  usage: Promise<{
    promptTokens: number;
    completionTokens: number;
    totalTokens: number;
  }>;
  /** Promise that resolves to finish reason */
  finishReason: Promise<string>;
  /** Convert to Response for streaming */
  toTextStreamResponse(options?: { headers?: Record<string, string> }): Response;
}

/** Whether every object in a JSON Schema names all its fields as required and allows no others. */
const isStrict = (schema: any): boolean => !schema || typeof schema !== 'object' || (Object.values(schema).every(isStrict)
  && (!schema.properties || (schema.additionalProperties === false && Object.keys(schema.properties).every((name) => schema.required?.includes(name)))));

/** The schema in the form `ai` takes. OpenAI refuses a plain one that is not strict, unless told that it is not. */
function schemaFor(given: any, sdk: any): object {
  const schema = toAISDKSchema(given, sdk);
  return { schema, ...(schema !== given && !isStrict(given) ? { providerOptions: { openai: { strictJsonSchema: false } } } : {}) };
}

/**
 * Generate a structured object using a language model.
 * 
 * @example With Zod schema
 * ```typescript
 * import { z } from 'zod';
 * 
 * const result = await generateObject({
 *   model: 'gpt-6-luna',
 *   schema: z.object({
 *     name: z.string(),
 *     age: z.number()
 *   }),
 *   prompt: 'Generate a person'
 * });
 * console.log(result.object); // { name: 'John', age: 30 }
 * ```
 * 
 * @example With JSON schema
 * ```typescript
 * const result = await generateObject({
 *   model: 'gpt-6-luna',
 *   schema: {
 *     type: 'object',
 *     properties: {
 *       name: { type: 'string' },
 *       age: { type: 'number' }
 *     },
 *     required: ['name', 'age']
 *   },
 *   prompt: 'Generate a person'
 * });
 * ```
 */
export async function generateObject<T = unknown>(
  options: GenerateObjectOptions<T>
): Promise<GenerateObjectResult<T>> {
  const sdk = await requireAISDK('aiGenerateObject');
  const { fromSDKUsage, toSDKPrompt } = await import('./sdk-compat');

  const model = await resolveModel(options.model);

  const result = await sdk.generateObject({
    model,
    ...schemaFor(options.schema, sdk),
    schemaName: options.schemaName,
    schemaDescription: options.schemaDescription,
    mode: options.mode,
    prompt: options.prompt,
    ...toSDKPrompt(options.system, options.messages, sdk),
    maxOutputTokens: options.maxTokens,
    maxTokens: options.maxTokens,
    temperature: options.temperature,
    topP: options.topP,
    maxRetries: options.maxRetries,
    abortSignal: options.abortSignal,
    headers: options.headers,
  });

  const finished: GenerateObjectResult<T> = {
    object: result.object as T,
    usage: fromSDKUsage(result.usage),
    finishReason: result.finishReason || 'stop',
    warnings: result.warnings,
  };
  await options.onFinish?.(finished); // ai 4 to 6 have it only for streams.
  return finished;
}

/**
 * Stream a structured object using a language model.
 * 
 * @example Streaming partial objects
 * ```typescript
 * import { z } from 'zod';
 * 
 * const result = await streamObject({
 *   model: 'gpt-6-luna',
 *   schema: z.object({
 *     story: z.string(),
 *     characters: z.array(z.string())
 *   }),
 *   prompt: 'Write a short story',
 *   onPartialObject: (partial) => {
 *     console.log('Partial:', partial);
 *   }
 * });
 * 
 * const finalObject = await result.object;
 * ```
 */
export async function streamObject<T = unknown>(
  options: StreamObjectOptions<T>
): Promise<StreamObjectResult<T>> {
  const sdk = await requireAISDK('aiStreamObject');
  const { fromSDKUsage, toSDKPrompt } = await import('./sdk-compat');

  const model = await resolveModel(options.model);

  const result = sdk.streamObject({
    model,
    ...schemaFor(options.schema, sdk),
    schemaName: options.schemaName,
    schemaDescription: options.schemaDescription,
    mode: options.mode,
    prompt: options.prompt,
    ...toSDKPrompt(options.system, options.messages, sdk),
    maxOutputTokens: options.maxTokens,
    maxTokens: options.maxTokens,
    temperature: options.temperature,
    topP: options.topP,
    maxRetries: options.maxRetries,
    abortSignal: options.abortSignal,
    headers: options.headers,
    onFinish: options.onFinish && ((event: any) => options.onFinish!({ ...event, usage: fromSDKUsage(event.usage) })),
  });

  // Read when asked for, as in `ai`: a promise that nobody awaits must not fail on its own.
  const usage = () => Reflect.get(Object.getPrototypeOf(result), 'usage', result);
  Object.defineProperty(result, 'usage', { get: () => Promise.resolve(usage()).then(fromSDKUsage) });

  if (options.onPartialObject) {
    // Nothing arrives until somebody reads. The caller can still read partialObjectStream too.
    const [ours, theirs] = result.partialObjectStream.tee();
    Object.defineProperty(result, 'partialObjectStream', { value: theirs });
    void report(ours, options.onPartialObject);
  }

  return result as StreamObjectResult<T>;
}

async function report(partials: AsyncIterable<any>, tell: (partial: any) => unknown): Promise<void> {
  try {
    for await (const partial of partials) {
      try {
        await tell(partial);
      } catch (error) {
        await Logger.warnAlways(`onPartialObject failed: ${(error as Error)?.message ?? error}`);
      }
    }
  } catch {
    // `result.object` says what went wrong.
  }
}
