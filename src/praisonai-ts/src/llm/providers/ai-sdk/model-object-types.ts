/** What an AI SDK model object looks like. Types and one check only, so the core can load it. */

/**
 * A language model object of AI SDK 4 to 7, such as `openai('gpt-6-luna')` from
 * `@ai-sdk/openai`. Described by its shape, so that the SDK needs no AI SDK package.
 */
export interface AISDKModelObject {
  readonly specificationVersion: string;
  readonly provider: string;
  readonly modelId: string;
  readonly supportsStructuredOutputs?: boolean;
  /** AI SDK 4 only. */
  readonly defaultObjectGenerationMode?: string;
  doGenerate(options: any): PromiseLike<any>;
  doStream(options: any): PromiseLike<any>;
}

/** What an Agent adds to the calls of a model object. */
export interface ModelObjectSettings {
  /** The token limit of calls that name none, if any. */
  maxTokens?(): number | undefined;
  headers?(): Record<string, string> | undefined;
}

export function isAISDKModelObject(value: any): value is AISDKModelObject {
  return typeof value?.doGenerate === 'function' && typeof value.doStream === 'function'
    && typeof value.specificationVersion === 'string';
}
