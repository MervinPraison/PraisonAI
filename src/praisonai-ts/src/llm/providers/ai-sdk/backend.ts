/**
 * AI SDK Backend
 * 
 * Main implementation of the AI SDK backend for praisonai-ts.
 * Provides generateText, streamText, and generateObject methods
 * with retry logic, timeouts, and attribution support.
 */

import type { 
  LLMProvider, 
  GenerateTextOptions, 
  GenerateTextResult,
  StreamTextOptions,
  StreamChunk,
  GenerateObjectOptions,
  GenerateObjectResult,
  Message,
  ToolDefinition
} from '../types';

import type {
  AISDKBackendConfig,
  AttributionContext,
  AISDKErrorCode,
  AISDKProviderOptions,
  PraisonStreamChunk,
  TokenUsage
} from './types';

import { LLMError } from '../../../errors-base';
import { AISDKError, SAFE_DEFAULTS } from './types';
import { timerDelay } from '../../../utils/timers';
import { setHidden } from '../../../utils/hidden';
import { hasNoEffect } from '../../../utils/parity-notice';
import { isOutOfCredit, withRetries } from '../../retry';
import { getApiKeyFromEnv, parseModelString, createAISDKProvider, validateProviderApiKey, getMissingApiKeyMessage } from './provider-map';
import { toJsonSchema } from '../../../schema/to-json-schema';
import { claudeRefuses, toAISDKPrompt, toAISDKSchema, toAISDKTools, fromAISDKResult, fromAISDKStreamChunk, toAISDKToolChoice, mapFinishReasonToProvider, toPraisonUsage, markForCache, withInstruction, withSchema } from './adapter';
import { getAISDKVersion } from './version';
import { importAISDK } from './import-ai';
import { aiSdkCaching, aiSdkReasoning, anthropicRejectsSamplingParams, forcedToolText } from '../reasoning';
import { explain, nameModel, type AskedModel } from '../../model-error';
import { KeptReasoning } from '../../kept-reasoning';
import { isOpenAIHost } from '../../openaiClientOptions';
import { checkModelRequest } from '../../../model-harness/guard';
import {
  cutObjectError,
  incompleteAnswerError,
  invalidOutputError,
  refusedError,
  isDroppedConnection,
  ModelAnswerError,
  withPartialText,
  withUsage,
} from '../../answer-outcome';
import { attributionHeaders } from '../../attribution';

/**
 * Lazy-loaded AI SDK modules
 * These are only imported when actually used to avoid startup cost
 * 
 * Note: We use 'any' type here because the 'ai' package is an optional
 * peer dependency. The actual types are checked at runtime.
 */
let _aiModule: any = null;

/** The object in an answer that came as text, checked as `generateObject` of the AI SDK does. */
async function objectOf<T>({ text, finishReason, usage, providerMetadata }: any, schema: unknown): Promise<T> {
  const reason = mapFinishReasonToProvider(finishReason);
  const { checkAnswer } = await import('../../../schema/check-answer');
  const checked = reason === 'content_filter' ? { problem: '' } : await checkAnswer(schema, text);
  if ('text' in checked) return checked.value as T;
  throw withUsage(reason === 'content_filter' ? refusedError(text) : reason === 'length' ? cutObjectError(text) : invalidOutputError(checked.problem, text),
    toPraisonUsage(usage, providerMetadata));
}

async function getAIModule(): Promise<any> {
  if (!_aiModule) {
    try {
      _aiModule = await importAISDK();
    } catch (error) {
      throw new AISDKError(
        'AI SDK is not installed. Install it with: npm install ai',
        'MISSING_DEPENDENCY',
        false,
        error
      );
    }
  }
  return _aiModule;
}

let promptMajor: Promise<number> | undefined;

async function applyAISDKPrompt(
  call: Record<string, unknown>,
  messages: Message[],
  ai: { defaultInstructionsMiddleware?: unknown },
  reasoning?: KeptReasoning
): Promise<void> {
  const prompt = toAISDKPrompt(messages, reasoning && ((message) => reasoning.of(message)));
  if (typeof ai.defaultInstructionsMiddleware === 'function') {
    // ai 7 takes a picture as a file part, and warns about the form that ai 4 needs.
    for (const message of prompt as any[]) {
      if (message.role !== 'user') continue;
      message.content = message.content.map((part: any) =>
        part.type === 'image' ? { type: 'file', mediaType: 'image', data: part.image, providerOptions: part.providerOptions } : part);
    }
  }
  if (!prompt.some(message => message.role === 'system')) {
    call.messages = prompt;
    return;
  }

  promptMajor ??= getAISDKVersion().then(version => Number.parseInt(version ?? '', 10));
  const major = await promptMajor;
  // Bundlers can hide package.json. The instructions middleware is a v7 API.
  const usesInstructions = Number.isNaN(major)
    ? typeof ai.defaultInstructionsMiddleware === 'function'
    : major >= 7;
  if (!usesInstructions) {
    // Older AI SDK versions support positional system messages. Later releases of 5 and 6
    // print a warning about each one, unless told that they are meant.
    call.messages = prompt;
    call.allowSystemInMessages = true;
    return;
  }

  const instructions = prompt.flatMap(message =>
    message.role === 'system' && message.content ? [message.content] : []);
  call.messages = prompt.filter(message => message.role !== 'system');
  if (instructions.length > 0) {
    call.instructions = instructions.join('\n\n');
  }
}

const stripModelPrefix = (modelId: string): string => modelId.split('/').pop() ?? modelId;
const isOpenAIGpt6Luna = (modelId: string): boolean => /^gpt-6-luna(?:$|-)/i.test(stripModelPrefix(modelId));
const isOpenAIReasoning = (modelId: string): boolean => /^(gpt-5|gpt-6|o1|o3|o4)(?:$|[.-])/i.test(stripModelPrefix(modelId));

function mergeOpenAIProviderOptions(
  callOptions: Record<string, unknown>,
  openaiOpts: Record<string, unknown>
): void {
  const existing = (callOptions.providerOptions as Record<string, Record<string, unknown>> | undefined) ?? {};
  callOptions.providerOptions = { ...existing, openai: { ...existing.openai, ...openaiOpts } };
}

/**
 * Apply model-specific call option compatibility for Vercel AI SDK providers
 * (Claude 4.7+ sampling rejection, OpenAI gpt-6-luna / reasoning models).
 */
function applyModelCompatCallOptions(callOptions: Record<string, unknown>, modelId: string): void {
  if (anthropicRejectsSamplingParams(modelId)) {
    if (callOptions.topP !== undefined) hasNoEffect('Agent', 'llm.topP', `${modelId} takes no topP, so it is not sent.`);
    delete callOptions.temperature;
    delete callOptions.topP;
    delete callOptions.topK;
    return;
  }
  if (isOpenAIGpt6Luna(modelId)) {
    const hasTools = Boolean(
      callOptions.tools && typeof callOptions.tools === 'object' && Object.keys(callOptions.tools as object).length > 0
    );
    const hasCustomTemp = callOptions.temperature !== undefined;
    const hasCustomTopP = callOptions.topP !== undefined;
    delete callOptions.frequencyPenalty;
    delete callOptions.presencePenalty;
    if (!hasCustomTemp) delete callOptions.temperature;
    if (hasTools || hasCustomTemp || hasCustomTopP) {
      mergeOpenAIProviderOptions(callOptions, { reasoningEffort: 'none', forceReasoning: true });
    } else {
      delete callOptions.topP;
      mergeOpenAIProviderOptions(callOptions, { forceReasoning: true });
    }
    return;
  }
  if (isOpenAIReasoning(modelId)) {
    delete callOptions.temperature;
    delete callOptions.topP;
    delete callOptions.frequencyPenalty;
    delete callOptions.presencePenalty;
    if (/^gpt-6(?:$|[.-])/i.test(stripModelPrefix(modelId))) {
      mergeOpenAIProviderOptions(callOptions, { forceReasoning: true });
    }
  }
}

/** `ai` 4 sends a temperature of 0 when it gets none, which many models refuse. Later versions send none. */
function withoutTemperature(model: any): unknown {
  if (model?.specificationVersion !== 'v1') return model;
  return new Proxy(model, {
    get(target, name) {
      const value = Reflect.get(target, name);
      if (typeof value !== 'function') return value;
      if (name !== 'doGenerate' && name !== 'doStream') return value.bind(target);
      return (options: object) => value.call(target, { ...options, temperature: undefined });
    },
  });
}

/**
 * AI SDK Backend - implements LLMProvider interface
 */
export class AISDKBackend implements LLMProvider {
  public readonly providerId: string;
  public readonly modelId: string;
  
  private readonly config!: AISDKBackendConfig;
  private readonly attribution?: AttributionContext;
  private provider: unknown | null = null;
  private model: unknown | null = null;
  /** Only for vendors that want plain reasoning text back; the others sign it, or take none. */
  private readonly reasoning?: KeptReasoning;
  
  constructor(
    modelString: string,
    config: AISDKBackendConfig = {}
  ) {
    const parsed = parseModelString(modelString, config.defaultProvider);
    this.providerId = parsed.providerId;
    this.modelId = parsed.modelId;
    
    // Merge with safe defaults
    setHidden(this, {
      config: { ...SAFE_DEFAULTS, ...config },
      reasoning: /^(deepseek|moonshot|nvidia-nim|openai-compatible|ollama|lm-studio)/.test(this.providerId) ? new KeptReasoning() : undefined,
    });
    
    this.attribution = config.attribution;
  }
  
  /**
   * Initialize the AI SDK provider and model (lazy)
   */
  private async ensureInitialized(): Promise<void> {
    if (this.model) {
      return;
    }
    
    // Get provider options from config
    const providerOptions: AISDKProviderOptions = 
      this.config.providers?.[this.providerId] || {};

    // Validate API key. A key passed via provider options counts: it is handed
    // straight to the AI SDK provider below, so requiring the env var too would
    // reject a perfectly authenticated request.
    if (!validateProviderApiKey(this.providerId, providerOptions.apiKey)) {
      throw this.failure(new AISDKError(getMissingApiKeyMessage(this.providerId), 'AUTHENTICATION', false));
    }
    
    // Create the AI SDK provider
    this.provider = await createAISDKProvider(this.providerId, providerOptions);
    
    // Get the language model from the provider
    if (this.providerId === 'openai' && providerOptions.baseURL && !isOpenAIHost(providerOptions.baseURL)
      && typeof (this.provider as any)?.chat === 'function') {
      // A server of the caller's own speaks chat completions; the callable
      // provider asks for OpenAI's Responses API.
      this.model = (this.provider as any).chat(this.modelId);
    } else if (typeof this.provider === 'function') {
      // Provider is callable (e.g., openai('gpt-6-luna'))
      this.model = (this.provider as Function)(this.modelId);
    } else if (this.provider && typeof (this.provider as any).languageModel === 'function') {
      // Provider has languageModel method
      this.model = (this.provider as any).languageModel(this.modelId);
    } else if (this.provider && typeof (this.provider as any).chat === 'function') {
      // Provider has chat method (OpenAI style)
      this.model = (this.provider as any).chat(this.modelId);
    } else {
      throw new AISDKError(
        `Could not get language model from provider '${this.providerId}'`,
        'PROVIDER_ERROR',
        false
      );
    }
  }
  
  /**
   * Generate text (non-streaming)
   */
  async generateText(options: GenerateTextOptions): Promise<GenerateTextResult> {
    checkModelRequest(this.modelId);
    await this.ensureInitialized();
    
    const ai = await getAIModule();
    
    const callOptions = await this.callOptions(options, ai);

    return withRetries(async () => {
      if (options.signal?.aborted) throw cancelledError(options.signal.reason);
      // Each try has its own timeout.
      const controller = new AbortController();
      const timeoutId = setTimeout(() => {
        controller.abort();
      }, timerDelay(this.config.timeout || SAFE_DEFAULTS.timeout));
      const merged = mergeSignals(controller.signal, options.signal);
      let partialText = '';
      try {
        callOptions.abortSignal = merged.signal;
        const result = await ai.generateText(callOptions as any);
        if (result.finishReason === 'error') {
          partialText = result.text;
          throw failedAnswerError();
        }

        const answer = fromAISDKResult({
          text: result.text,
          toolCalls: result.toolCalls?.map((tc: any) => ({
            toolCallId: tc.toolCallId,
            toolName: tc.toolName,
            // ai@4 calls it `args`, ai@5+ `input`.
            args: tc.args ?? tc.input
          })),
          usage: result.usage,
          providerMetadata: result.providerMetadata,
          finishReason: result.finishReason
        });
        this.reasoning?.keep({ content: answer.text, tool_calls: answer.toolCalls }, result.reasoningText);
        return answer;
      } catch (error) {
        throw this.failure(options.signal?.aborted ? cancelledError(error)
          : controller.signal.aborted ? timedOutError(error) : classifyError(error, this.asked), partialText);
      } finally {
        clearTimeout(timeoutId);
        merged.cleanup();
      }
    }, { maxRetries: this.config.maxRetries, signal: options.signal });
  }
  
  /**
   * Stream text generation
   */
  async streamText(options: StreamTextOptions): Promise<AsyncIterable<StreamChunk>> {
    checkModelRequest(this.modelId);
    await this.ensureInitialized();
    
    const ai = await getAIModule();
    
    const callOptions = await this.callOptions(options, ai);
    // The error is thrown from the stream below, so the SDK need not print it.
    callOptions.onError = () => {};
    
    // Create abort controller for timeout
    const controller = new AbortController();
    const timeoutId = setTimeout(() => {
      controller.abort();
    }, timerDelay(this.config.timeout || SAFE_DEFAULTS.timeout));
    
    const merged = mergeSignals(controller.signal, options.signal);
    callOptions.abortSignal = merged.signal;
    
    const self = this;
    const onToken = options.onToken;
    const onToolCall = options.onToolCall;
    
    // Return async iterable
    return {
      async *[Symbol.asyncIterator](): AsyncGenerator<StreamChunk, void, unknown> {
        let accumulatedText = '';
        try {
          // Until the first part nothing has reached the caller, so a failed try can be repeated.
          const { result, first, parts } = await withRetries(async () => {
            const result = await ai.streamText(callOptions as any);
            // The text stream drops errors; only the full stream carries them.
            const parts = readTextAndErrors(result);
            return { result, parts, first: await parts.next() };
          }, { maxRetries: self.config.maxRetries, signal: merged.signal });
          
          let finish: { finishReason?: string } | undefined;
          for await (const part of startingWith(first, parts)) {
            if (part.text) {
              accumulatedText += part.text;
              
              if (onToken) {
                onToken(part.text);
              }
              
              yield {
                text: part.text
              };
            }
            if (part.finish) finish = part.finish;
          }
          if (finish?.finishReason === 'error') throw failedAnswerError();
          // On an abort the AI SDK ends its stream quietly.
          if (!finish || saysUnfinished(finish)) {
            if (merged.signal.aborted) throw merged.signal.reason;
            throw incompleteAnswerError(accumulatedText);
          }
          
          // Get final result for usage and tool calls
          const finalResult = await result;
          
          // Yield tool calls if any
          // ai@5+ exposes toolCalls as a promise on the stream result.
          const finalToolCalls: any[] | undefined = await finalResult.toolCalls;
          if (finalToolCalls && finalToolCalls.length > 0) {
            for (const tc of finalToolCalls) {
              const tcArgs = tc.args ?? tc.input;
              const toolCall = {
                id: tc.toolCallId,
                type: 'function' as const,
                function: {
                  name: tc.toolName,
                  arguments: typeof tcArgs === 'string' ? tcArgs : JSON.stringify(tcArgs)
                }
              };
              
              if (onToolCall) {
                onToolCall(toolCall);
              }
              
              yield {
                toolCalls: [toolCall]
              };
            }
          }
          
          self.reasoning?.keep(
            { content: accumulatedText, tool_calls: finalToolCalls?.map((tc) => ({ id: tc.toolCallId })) },
            await finalResult.reasoningText
          );
          
          // Yield final chunk with usage
          // In AI SDK v5+ these are promises on the stream result.
          yield {
            usage: toPraisonUsage(await finalResult.usage, await finalResult.providerMetadata),
            finishReason: mapFinishReasonToProvider(await finalResult.finishReason)
          };
          
        } catch (error) {
          throw self.failure(streamFailure(error, accumulatedText, options.signal, controller.signal, self.asked), accumulatedText);
        } finally {
          clearTimeout(timeoutId);
          merged.cleanup();
        }
      }
    };
  }
  
  /**
   * Generate structured object output
   */
  async generateObject<T = unknown>(options: GenerateObjectOptions<T>): Promise<GenerateObjectResult<T>> {
    checkModelRequest(this.modelId);
    await this.ensureInitialized();
    
    const ai = await getAIModule();
    
    const schema = toJsonSchema(options.schema);
    const asText = claudeRefuses(this.modelId, schema);
    const callOptions = await this.callOptions(asText ? { ...options, messages: withSchema(options.messages, schema) } : options, ai);
    if (!asText) callOptions.schema = toAISDKSchema(options.schema, ai);

    // Create abort controller for timeout
    const controller = new AbortController();
    const timeoutId = setTimeout(() => {
      controller.abort();
    }, timerDelay(this.config.timeout || SAFE_DEFAULTS.timeout));
    
    const merged = mergeSignals(controller.signal, options.signal);
    try {
      callOptions.abortSignal = merged.signal;
      
      const result = await withRetries<any>(() => (asText ? ai.generateText(callOptions as any) : ai.generateObject(callOptions as any)), {
        maxRetries: options.maxRetries ?? this.config.maxRetries, signal: merged.signal,
      });
      
      return {
        object: asText ? await objectOf<T>(result, options.schema) : result.object as T,
        usage: toPraisonUsage(result.usage, result.providerMetadata) ?? {
          promptTokens: 0,
          completionTokens: 0,
          totalTokens: 0
        },
        raw: result
      };
    } catch (error) {
      // NoObjectGeneratedError says why the model stopped, and holds its text.
      const stopped = error as { name?: string; message?: string; finishReason?: string; text?: string; usage?: unknown } | null;
      throw withUsage(this.failure(
        options.signal?.aborted ? cancelledError(error)
          : controller.signal.aborted ? timedOutError(error)
          : error instanceof ModelAnswerError ? error
          : stopped?.finishReason === 'length' ? cutObjectError(stopped.text ?? '')
          : stopped?.finishReason === 'content-filter' ? refusedError(stopped.text)
          : stopped?.name === 'AI_NoObjectGeneratedError' && stopped.text ? invalidOutputError(stopped.message ?? '', stopped.text)
          : classifyError(error, this.asked)
      ), error instanceof ModelAnswerError ? undefined : toPraisonUsage(stopped?.usage));
    } finally {
      clearTimeout(timeoutId);
      merged.cleanup();
    }
  }
  
  private get asked(): AskedModel {
    const { providerId, modelId } = this;
    const { apiKey, baseURL } = this.config.providers?.[providerId] ?? {};
    return { provider: providerId, model: modelId, url: baseURL, headers: { 'api-key': apiKey ?? getApiKeyFromEnv(providerId) } };
  }

  /** `error` with the model that failed, and the text that had already arrived. */
  private failure(error: LLMError, partialText = ''): LLMError {
    return withPartialText(nameModel(error, this.asked), partialText);
  }

  /** What the three kinds of call have in common. */
  private async callOptions(options: GenerateTextOptions | GenerateObjectOptions, ai: any): Promise<Record<string, unknown>> {
    const { tools: given, toolChoice } = options as GenerateTextOptions;
    const tools = given ? await toAISDKTools(given) : undefined;
    const limit = options.maxTokens || this.config.maxOutputTokens;
    const callOptions: Record<string, unknown> = {
      model: this.model,
      // AI SDK >= 5 reads `maxOutputTokens` (it renamed `maxTokens`); `maxTokens`
      // stays for the ai@4 peer range. Without it the cap never reached the model.
      maxOutputTokens: limit,
      maxTokens: limit,
      temperature: options.temperature,
      topP: options.topP,
      frequencyPenalty: options.frequencyPenalty,
      presencePenalty: options.presencePenalty,
      stopSequences: options.stop,
      seed: options.seed,
      maxRetries: 0, // We handle retries ourselves
      ...(this.attribution ? { headers: attributionHeaders(this.attribution) } : {}),
    };
    const hasTools = tools !== undefined && Object.keys(tools).length > 0;
    const ask = hasTools ? forcedToolText(this.modelId, toolChoice) : '';
    await applyAISDKPrompt(callOptions, ask ? withInstruction(options.messages, ask) : options.messages, ai, this.reasoning);
    if (hasTools) {
      callOptions.tools = tools;
      callOptions.toolChoice = ask ? 'auto' : toAISDKToolChoice(toolChoice as any);
    }
    applyModelCompatCallOptions(callOptions, this.modelId);
    this.applyReasoning(callOptions, options);
    if (callOptions.temperature === undefined) callOptions.model = withoutTemperature(this.model);
    if (this.config.telemetry) callOptions.experimental_telemetry = this.config.telemetry;
    return callOptions;
  }

  private applyReasoning(callOptions: Record<string, unknown>, options: GenerateTextOptions | GenerateObjectOptions): void {
    // The model's thinking is not kept between tool rounds here.
    const choice = (options as GenerateTextOptions).toolChoice;
    const plain = ((choice === 'required' || typeof choice === 'object') && !forcedToolText(this.modelId, choice)) || options.messages[options.messages.length - 1]?.role === 'tool';
    const { maxOutputTokens } = this.config;
    const given = options.maxTokens || (maxOutputTokens === SAFE_DEFAULTS.maxOutputTokens ? undefined : maxOutputTokens);
    const { providerOptions, maxTokens, thinks } = aiSdkReasoning(this.providerId, this.modelId, options.reasoningEffort, given, plain);
    if (maxTokens !== undefined) callOptions.maxTokens = callOptions.maxOutputTokens = maxTokens;
    if (thinks) delete callOptions.temperature, delete callOptions.topP;
    const known = (callOptions.providerOptions ?? {}) as Record<string, object>;
    const caching = options.promptCaching ? aiSdkCaching(this.providerId, this.modelId) : undefined;
    if (caching?.onMessages) {
      // ai 7 takes the instructions apart from the messages.
      const { instructions } = callOptions;
      const system = typeof instructions === 'string' ? [{ role: 'system', content: instructions }] : [];
      if (system.length > 0) callOptions.instructions = system[0];
      markForCache([...system, ...callOptions.messages as object[]], caching.onMessages);
    }
    for (const [name, value] of Object.entries(caching?.onCall ? { anthropic: { ...providerOptions?.anthropic, ...caching.onCall.anthropic } } : providerOptions ?? {})) {
      callOptions.providerOptions = { ...(callOptions.providerOptions as object | undefined), [name]: { ...known[name], ...value } };
    }
  }

  /** This client, for a caller that does its own retries. */
  withMaxRetries(maxRetries: number): this {
    return setHidden(Object.create(this), { config: { ...this.config, maxRetries } });
  }
  
  /**
   * Get the underlying AI SDK model (for advanced use)
   */
  async getModel(): Promise<unknown> {
    await this.ensureInitialized();
    return this.model;
  }
  
  /**
   * Get the underlying AI SDK provider (for advanced use)
   */
  async getProvider(): Promise<unknown> {
    await this.ensureInitialized();
    return this.provider;
  }
}

/**
 * Create an AI SDK backend instance
 */
export function createAISDKBackend(
  modelString: string,
  config?: AISDKBackendConfig
): AISDKBackend {
  return new AISDKBackend(modelString, config);
}

/** Named as fetch names it, like a cancelled request on every other path. */
const cancelledError = (cause: unknown): AISDKError => Object.assign(
  new AISDKError('Request cancelled by caller', 'CANCELLED', false, cause), { name: 'AbortError' });

const timedOutError = (cause: unknown): AISDKError =>
  new AISDKError('Request timed out. Try again, raise the timeout, or use a faster model.', 'TIMEOUT', true, cause);

const failedAnswerError = (): AISDKError =>
  new AISDKError('The model stopped with an error before completing its answer', 'PROVIDER_ERROR', false);

/** The text, errors and end of an AI SDK stream, across ai 4 (`textDelta`) to 7 (`text`). */
async function* readTextAndErrors(
  result: any
): AsyncGenerator<{ text?: string; finish?: { finishReason?: string } }, void, undefined> {
  // Read once: in ai 5+ every read opens another branch, and an unread one buffers the whole stream.
  const stream = result.fullStream;
  if (!stream) {
    for await (const text of result.textStream) yield { text };
    yield { finish: { finishReason: await result.finishReason } };
    return;
  }
  for await (const part of stream) {
    if (part.type === 'text-delta') yield { text: part.text ?? part.textDelta };
    else if (part.type === 'error') throw part.error;
    else if (part.type === 'finish') yield { finish: part };
  }
}

async function* startingWith<T>(first: IteratorResult<T, void>, rest: AsyncGenerator<T, void, undefined>): AsyncGenerator<T, void, undefined> {
  if (first.done) return;
  try {
    yield first.value;
    yield* rest;
  } finally {
    // Leaving after the first part must still close the stream.
    await rest.return();
  }
}

/**
 * Whether a finish means that the provider never gave a reason, as when the
 * connection closed early. ai 4 and 5 say `unknown`, ai 6 says `other` with
 * no raw reason, and ai 7 says `interrupted`.
 */
function saysUnfinished(finish: { finishReason?: string; rawFinishReason?: string }): boolean {
  return finish.finishReason === 'unknown' || finish.finishReason === 'interrupted'
    || (finish.finishReason === 'other' && 'rawFinishReason' in finish && finish.rawFinishReason === undefined);
}

/** The error a stream ends with. */
function streamFailure(
  error: unknown,
  partialText: string,
  callerSignal: AbortSignal | undefined,
  timeoutSignal: AbortSignal,
  asked: AskedModel
): LLMError {
  if (callerSignal?.aborted) return cancelledError(error);
  if (timeoutSignal.aborted) return timedOutError(error);
  if (error instanceof ModelAnswerError) return error;
  // The second is what recent OpenAI-compatible packages and `ai` 6 say of a stream that just stops.
  if ((partialText && isDroppedConnection(error)) || /ended without a finish (reason|chunk)/i.test(errorMessage(error))) {
    return incompleteAnswerError(partialText, error);
  }
  return classifyError(error, asked);
}

/** The message of an error, including the plain objects providers send in a stream. */
function errorMessage(error: any): string {
  const message = error?.message ?? error?.error?.message;
  return typeof message === 'string' ? message : String(error);
}

type Meaning = [label: string, code: AISDKErrorCode, isRetryable: boolean, status?: number];

/** An error that came with an HTTP status is what that status says, whatever its message mentions. */
function meaningOfStatus(status: number, error: unknown): Meaning {
  if (status === 429) return ['Rate limit exceeded', 'RATE_LIMIT', !isOutOfCredit(error), status];
  if (status === 401 || status === 403) return ['Authentication failed', 'AUTHENTICATION', false, status];
  if (status === 404) return ['Model not found', 'MODEL_NOT_FOUND', false, status];
  if (status >= 500) return ['Server error', 'PROVIDER_ERROR', true, status];
  return ['Invalid request', 'INVALID_REQUEST', status === 408 || status === 409, status];
}

/** What an error without a status means, by the first words found in it. */
const MEANINGS: Array<[RegExp, ...Meaning]> = [
  [/abort|timeout/i, 'Request timed out', 'TIMEOUT', true],
  [/rate limit|\b429\b|too many/i, 'Rate limit exceeded', 'RATE_LIMIT', true, 429],
  [/unauthorized|\b401\b|forbidden|\b403\b|api key|authentication/i, 'Authentication failed', 'AUTHENTICATION', false, 401],
  [/bad request|\b400\b|invalid/i, 'Invalid request', 'INVALID_REQUEST', false, 400],
  [/model not found|\b404\b|does not exist/i, 'Model not found', 'MODEL_NOT_FOUND', false, 404],
  [/network|econnrefused|enotfound|socket|fetch failed|cannot connect/i, 'Network error', 'NETWORK', true],
  [/cancel/i, 'Request cancelled', 'CANCELLED', false],
  [/cannot find module|module_not_found/i, 'Missing dependency', 'MISSING_DEPENDENCY', false],
  [/\b50[0234]\b|server error|overloaded/i, 'Server error', 'PROVIDER_ERROR', true, 500],
];

function classifyError(error: unknown, asked: AskedModel): LLMError {
  if (error instanceof LLMError) return error;
  const { message, status, isRetryable: transient } = explain(error, asked);
  const said = errorMessage(error);
  const [label, code, isRetryable, known] = status !== undefined && status >= 400
    ? meaningOfStatus(status, error)
    // An answer that came with status 200 and cannot be read.
    : (error as { statusCode?: number } | null)?.statusCode ? ['', 'PROVIDER_ERROR', transient] as Meaning
    : MEANINGS.find(([words]) => words.test(said))?.slice(1) as Meaning | undefined ?? ['', 'UNKNOWN', transient];
  return new AISDKError(label ? `${label}: ${message}` : message, code, isRetryable, typeof error === 'string' ? message : error, known);
}

/**
 * Merge a timeout signal with an optional caller signal so aborting EITHER
 * aborts the request. Previously the timeout signal was assigned
 * unconditionally, silently discarding any caller-supplied signal — meaning a
 * Stop button could never reach the provider. Uses AbortSignal.any when
 * available (Node >= 20) with a manual fallback for older runtimes.
 */
function mergeSignals(
  timeoutSignal: AbortSignal,
  callerSignal?: AbortSignal
): { signal: AbortSignal; cleanup: () => void } {
  if (!callerSignal) {
    return { signal: timeoutSignal, cleanup: () => {} };
  }
  const anyFn = (AbortSignal as any).any;
  if (typeof anyFn === 'function') {
    // AbortSignal.any manages its own listeners and releases them once the
    // returned signal is unreferenced — no manual cleanup required.
    return { signal: anyFn([timeoutSignal, callerSignal]), cleanup: () => {} };
  }
  // Manual fallback: forward whichever signal aborts first. Track listeners so
  // the caller can detach them after the request settles — otherwise a shared
  // (e.g. agent-level) signal accumulates listeners across requests and
  // eventually trips MaxListenersExceededWarning.
  const controller = new AbortController();
  const onAbort = (source: AbortSignal) => {
    if (!controller.signal.aborted) {
      controller.abort((source as any).reason);
    }
  };
  const callerListener = () => onAbort(callerSignal);
  const timeoutListener = () => onAbort(timeoutSignal);
  const cleanup = () => {
    callerSignal.removeEventListener('abort', callerListener);
    timeoutSignal.removeEventListener('abort', timeoutListener);
  };
  if (callerSignal.aborted) {
    onAbort(callerSignal);
  } else {
    callerSignal.addEventListener('abort', callerListener, { once: true });
  }
  if (timeoutSignal.aborted) {
    onAbort(timeoutSignal);
  } else {
    timeoutSignal.addEventListener('abort', timeoutListener, { once: true });
  }
  return { signal: controller.signal, cleanup };
}
