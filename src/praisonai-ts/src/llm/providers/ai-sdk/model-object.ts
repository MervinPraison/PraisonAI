/**
 * Runs an AI SDK model object, such as `openai('gpt-6-luna')` from `@ai-sdk/openai`,
 * without the `ai` package: it calls the object's own `doGenerate` / `doStream`.
 *
 * | Specification | AI SDK |
 * |---------------|--------|
 * | v1            | 4      |
 * | v2            | 5      |
 * | v3            | 6      |
 * | v4            | 7      |
 */
import { BaseProvider } from '../base';
import { readImage } from '../image-parts';
import { aiSdkCaching, aiSdkReasoning, claudeChecksThinking, forcedToolText } from '../reasoning';
import { dropStaleThinking } from '../thinking-prefix';
import type {
  GenerateObjectOptions,
  GenerateObjectResult,
  GenerateTextOptions,
  GenerateTextResult,
  Message,
  StreamChunk,
  StreamTextOptions,
  ToolCall,
  ToolDefinition,
} from '../types';
import { LLMError } from '../../../errors-base';
import { incompleteAnswerError } from '../../answer-outcome';
import { toModelError, type AskedModel } from '../../model-error';
import { checkModelObject } from '../../../model-harness/guard';
import { toJsonSchema, toToolParameters } from '../../../schema/to-json-schema';
import { base64Bytes } from '../../../utils/base64';
import { hasNoEffect } from '../../../utils/parity-notice';
import { schemaFor } from '../schema-rules';
import { mapFinishReasonToProvider, toAISDKPrompt, toPraisonUsage, withInstruction } from './adapter';
import type { AISDKModelObject, ModelObjectSettings } from './model-object-types';

type Part = Record<string, any>;

export class AISDKModelProvider extends BaseProvider {
  readonly providerId: string;
  private readonly v1: boolean;
  /** What the model said up to each tool call, with the provider's own marks (signatures, item ids). */
  private readonly said = new WeakMap<object, Part[]>();
  /** The mark of the request that Claude answered, by its first tool call and by that message in a prompt. */
  private readonly marks = new WeakMap<object, string>();

  constructor(private readonly model: AISDKModelObject, private readonly settings: ModelObjectSettings = {}) {
    super(model.modelId, { maxRetries: 2 });
    this.providerId = model.provider;
    this.v1 = model.specificationVersion === 'v1';
  }

  async generateText(options: GenerateTextOptions): Promise<GenerateTextResult> {
    const call = this.callOptions(options);
    const mark = this.checkThinking(call);
    const result = await this.call('doGenerate', call, options.signal);
    const finishReason = finishReasonOf(result.finishReason);
    const parts = this.v1 ? contentOfV1(result) : (result.content ?? []).map(toPromptPart);
    const text = textOf(parts);
    if (finishReason === 'error') throw this.stopped();
    return {
      text,
      toolCalls: this.toolCallsOf(parts, mark),
      usage: toPraisonUsage(result.usage, result.providerMetadata) ?? { promptTokens: 0, completionTokens: 0, totalTokens: 0 },
      finishReason: mapFinishReasonToProvider(finishReason),
      raw: result,
    };
  }

  async streamText(options: StreamTextOptions): Promise<AsyncIterable<StreamChunk>> {
    return this.whole(this.readStream(options), options.signal);
  }

  private async *readStream(options: StreamTextOptions): AsyncGenerator<StreamChunk> {
    const call = this.callOptions(options);
    const mark = this.checkThinking(call);
    const { stream } = await this.call('doStream', call, options.signal);
    const reply = new StreamedReply();
    for await (const part of readAll(stream, this.asked)) {
      if (part.type === 'stream-start') this.sayIgnored(part.warnings);
      const text = reply.add(part);
      if (text) {
        options.onToken?.(text);
        yield { text };
      }
      if (part.type === 'error') {
        const error = toModelError(part.error, this.asked);
        // What recent OpenAI-compatible packages say of a stream that just stops.
        throw /ended without a finish reason/i.test(error.message) ? incompleteAnswerError(textOf(reply.parts), error) : error;
      }
      if (part.type !== 'finish') continue;
      const reason = finishReasonOf(part.finishReason);
      if (reason === 'error') throw this.stopped();
      const toolCalls = this.toolCallsOf(reply.parts, mark);
      toolCalls?.forEach((call) => options.onToolCall?.(call));
      // Without a finish reason the stream counts as cut short.
      yield {
        toolCalls,
        usage: toPraisonUsage(part.usage, part.providerMetadata),
        finishReason: neverFinished(part.finishReason) ? undefined : mapFinishReasonToProvider(reason),
      };
    }
  }

  async generateObject<T = any>(options: GenerateObjectOptions<T>): Promise<GenerateObjectResult<T>> {
    const schema = toJsonSchema(options.schema);
    const { model, v1 } = this;
    const asTool = v1 && model.defaultObjectGenerationMode === 'tool';
    // A model that does not take a schema has to read it in the prompt.
    const inPrompt = !asTool && (v1 ? !model.supportsStructuredOutputs : model.supportsStructuredOutputs === false);
    // The package passes on what Claude then refuses, such as a schema within itself.
    const refused = !v1 && /claude/i.test(this.modelId) && !schemaFor('claude', schema);
    const messages = inPrompt || refused
      ? [{ role: 'system' as const, content: schemaInstruction(options.messages, schema) }, ...options.messages.filter((m) => m.role !== 'system')]
      : options.messages;
    const call = this.callOptions({ ...options, messages });
    this.checkThinking(call);
    if (v1) {
      call.mode = asTool
        ? { type: 'object-tool', tool: { type: 'function', name: 'json', description: 'Respond with a JSON object.', parameters: schema } }
        : { type: 'object-json', schema: inPrompt ? undefined : schema, name: 'response' };
    } else if (!refused) {
      call.responseFormat = { type: 'json', schema, name: 'response' };
      // Strict mode refuses optional fields and open objects. Azure models may read either name.
      const lax = { strictJsonSchema: false };
      const settings = /^(openai|azure)\b/.test(this.providerId) ? { openai: lax, azure: lax }
        : /^groq\b/.test(this.providerId) ? { groq: lax } : undefined;
      for (const [name, value] of Object.entries(settings ?? {})) {
        call.providerOptions = { ...call.providerOptions, [name]: { ...call.providerOptions?.[name], ...value } };
      }
    }
    const result = await this.call('doGenerate', call, options.signal);
    const parts = v1 ? contentOfV1(result) : (result.content ?? []).map(toPromptPart);
    const text = asTool ? result.toolCalls?.[0]?.args ?? '' : textOf(parts);
    const usage = toPraisonUsage(result.usage, result.providerMetadata) ?? { promptTokens: 0, completionTokens: 0, totalTokens: 0 };
    return {
      object: await this.objectIn<T>(text, mapFinishReasonToProvider(finishReasonOf(result.finishReason)), options.schema, usage),
      usage,
      raw: result,
    };
  }

  /** Mock models may answer while real requests are blocked. */
  protected checkRequest(): void {
    checkModelObject(this.model);
  }

  private call(method: 'doGenerate' | 'doStream', options: Part, signal?: AbortSignal): Promise<any> {
    return this.withRetry(async () => {
      try {
        const result = await this.model[method](options);
        this.sayIgnored(result.warnings);
        return result;
      } catch (error) {
        throw toModelError(error, this.asked);
      }
    }, undefined, signal);
  }

  protected get asked(): AskedModel {
    // `openai.responses` and `google.generative-ai` are the same provider as elsewhere.
    const { model } = this;
    return {
      provider: this.providerId.split('.')[0], model: this.modelId,
      // Read after a failure only: the packages of the AI SDK make them with a function.
      get headers() {
        try {
          return (model as { config?: { headers?(): Record<string, unknown> } }).config?.headers?.();
        } catch {
          return undefined;
        }
      },
    };
  }

  private stopped(): LLMError {
    const { provider, model: modelName } = this.asked;
    return new LLMError('The model stopped with an error before completing its answer', { provider, modelName });
  }

  /** The model object says which settings its provider does not have. */
  private sayIgnored(warnings: Part[] = []): void {
    for (const { type, feature, setting = feature, details } of warnings) {
      // Judges ask for a low temperature by themselves: not a setting of the caller's.
      if (!/^unsupported/.test(type) || !setting || setting === 'temperature') continue;
      hasNoEffect('Agent', `llm.${setting}`, details ?? `${this.modelId} has no such setting.`);
    }
  }

  private callOptions(options: GenerateTextOptions): Part {
    const given = options.maxTokens ?? this.settings.maxTokens?.();
    const ask = options.tools?.length ? forcedToolText(this.modelId, options.toolChoice) : '';
    const forced = !ask && (options.toolChoice === 'required' || typeof options.toolChoice === 'object');
    const last = options.messages[options.messages.length - 1];
    const asked = last?.role === 'tool' && options.messages.filter((m) => m.tool_calls?.length).pop();
    const reasoning = aiSdkReasoning(this.providerId, this.modelId, options.reasoningEffort, given, forced || Boolean(asked && !this.saidBefore(asked)));
    const limit = given === undefined ? undefined : reasoning.maxTokens ?? given;
    const caching = options.promptCaching ? aiSdkCaching(this.providerId, this.modelId) : undefined;
    const extra = caching ? { ...reasoning.providerOptions, anthropic: { ...reasoning.providerOptions?.anthropic, ...caching.anthropic } } : reasoning.providerOptions;
    const call: Part = {
      prompt: this.formatMessages(ask ? withInstruction(options.messages, ask) : options.messages),
      temperature: reasoning.thinks ? undefined : options.temperature,
      topP: reasoning.thinks ? undefined : options.topP,
      frequencyPenalty: options.frequencyPenalty,
      presencePenalty: options.presencePenalty,
      stopSequences: options.stop,
      seed: options.seed,
      abortSignal: options.signal,
      headers: this.settings.headers?.(),
      ...(extra ? { [this.v1 ? 'providerMetadata' : 'providerOptions']: extra } : {}),
    };
    const toolChoice = toToolChoice(ask ? 'auto' : options.toolChoice);
    const tools = options.tools?.length && !(this.v1 && toolChoice?.type === 'none') ? this.formatTools(options.tools) : undefined;
    const choice = tools ? { tools, toolChoice } : {};
    if (this.v1) {
      Object.assign(call, { inputFormat: 'messages', mode: { type: 'regular', ...choice }, maxTokens: limit });
    } else {
      Object.assign(call, { ...choice, maxOutputTokens: limit });
    }
    return call;
  }

  /** Leaves out thinking that Claude would refuse in this request, and returns the mark for the next. */
  private checkThinking(call: Part): string | undefined {
    if (!/claude/i.test(this.modelId) || !claudeChecksThinking(this.modelId)) return undefined;
    const { tools, toolChoice } = this.v1 ? call.mode : call;
    // The package leaves out the tools when none may be called.
    return dropStaleThinking(toolChoice?.type === 'none' ? undefined : tools, call.prompt as Part[], (message) => this.marks.get(message));
  }

  protected formatTools(tools: ToolDefinition[]): Part[] {
    return tools.map((tool) => ({
      type: 'function',
      name: tool.name,
      description: tool.description,
      [this.v1 ? 'parameters' : 'inputSchema']: toToolParameters(tool.parameters, `Tool '${tool.name}'`),
    }));
  }

  protected formatMessages(messages: Message[]): Part[] {
    const prompt: Part[] = [];
    toAISDKPrompt(messages).forEach((message, index) => {
      const last = prompt[prompt.length - 1];
      if (message.role === 'tool' && last?.role === 'tool') {
        // The results of parallel calls go together.
        last.content.push(...message.content.map((part) => this.toSpecPart(part)));
      } else if (message.role === 'system') {
        prompt.push(message);
      } else {
        const said = this.saidBefore(messages[index]);
        prompt.push({ role: message.role, content: (said ?? message.content).map((part) => this.toSpecPart(part)) });
        const mark = said && this.marks.get(messages[index].tool_calls![0]);
        if (mark) this.marks.set(prompt[prompt.length - 1], mark);
      }
    });
    return prompt;
  }

  private toSpecPart({ providerOptions, ...part }: Part): Part {
    const { v1 } = this;
    const marks = providerOptions ? { [v1 ? 'providerMetadata' : 'providerOptions']: providerOptions } : {};
    switch (part.type) {
      case 'image': {
        const image = readImage(part.image);
        const source = 'url' in image ? new URL(image.url) : image.data;
        if (v1) {
          return { type: 'image', image: typeof source === 'string' ? base64Bytes(source) : source, mimeType: image.mediaType, ...marks };
        }
        const data = this.model.specificationVersion !== 'v4' ? source
          : 'url' in image ? { type: 'url', url: source } : { type: 'data', data: source };
        return { type: 'file', mediaType: image.mediaType, data, ...marks };
      }
      case 'tool-call': {
        const { toolCallId, toolName, input } = part;
        const args = input && typeof input === 'object' ? input : {};
        return { type: 'tool-call', toolCallId, toolName, [v1 ? 'args' : 'input']: args, ...marks };
      }
      case 'tool-result': {
        const { toolCallId, toolName, result, output } = part;
        return { type: 'tool-result', toolCallId, toolName, ...(v1 ? { result } : { output }), ...marks };
      }
      default:
        return { ...part, ...marks };
    }
  }

  /** The tool calls among `parts`; each keeps what the model said up to it, for the next request of this turn. */
  private toolCallsOf(parts: Part[], mark: string | undefined): ToolCall[] | undefined {
    const calls: ToolCall[] = [];
    let since: Part[] = [];
    for (const part of parts) {
      since.push(part);
      if (part.type !== 'tool-call') continue;
      const call: ToolCall = {
        id: part.toolCallId,
        type: 'function',
        function: { name: part.toolName, arguments: part.arguments },
      };
      this.said.set(call, since);
      calls.push(call);
      since = [];
    }
    if (mark && calls.length) this.marks.set(calls[0], mark);
    return calls.length ? calls : undefined;
  }

  /**
   * The reply as the model gave it. OpenAI, Claude and Gemini ask for their
   * reasoning back next to a tool call. Undefined when the message was changed
   * or comes from another model; then its text and calls are sent plainly.
   */
  private saidBefore(message: Message): Part[] | undefined {
    if (!message.tool_calls?.length) return undefined;
    const said: Part[] = [];
    for (const call of message.tool_calls) {
      const parts = this.said.get(call);
      if (!parts) return undefined;
      said.push(...parts);
    }
    return textOf(said) === (message.content || '') ? said : undefined;
  }
}

const textOf = (parts: Part[]): string => parts.map((part) => (part.type === 'text' ? part.text : '')).join('');

const parseJson = (text: string): unknown => {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
};

/** A tool call of any version. ai 4 names its arguments `args`. */
function toolCallPart({ toolCallId, toolName, args, input, providerMetadata }: Part): Part {
  const given = input ?? args;
  // A tool without parameters may come with no text at all.
  const json = typeof given === 'string' ? given || '{}' : JSON.stringify(given ?? {});
  return { type: 'tool-call', toolCallId, toolName, arguments: json, input: parseJson(json), providerOptions: providerMetadata };
}

/** A part of a reply as it goes back in the next prompt. */
function toPromptPart(part: Part): Part {
  if (part.type === 'tool-call') return toolCallPart(part);
  const { providerMetadata, ...rest } = part;
  return { ...rest, providerOptions: providerMetadata };
}

/** An ai 4 reply as a list of parts. */
function contentOfV1({ reasoning, text, toolCalls }: Part): Part[] {
  const thoughts: Part[] = typeof reasoning === 'string' ? [{ type: 'text', text: reasoning }] : reasoning ?? [];
  return [
    ...thoughts.map((part) => ({ ...part, type: part.type === 'redacted' ? 'redacted-reasoning' : 'reasoning' })),
    ...(text ? [{ type: 'text', text }] : []),
    ...(toolCalls ?? []).map(toolCallPart),
  ];
}

/** Puts the parts of a streamed reply together, in the order in which they began. */
class StreamedReply {
  readonly parts: Part[] = [];
  private readonly open = new Map<string, Part>();

  /** Add one stream part. Returns the answer text it brought, if any. */
  add(part: Part): string | undefined {
    switch (part.type) {
      case 'text-delta': {
        const text = part.delta ?? part.textDelta;
        this.grow('text', part, text);
        return text;
      }
      case 'reasoning-delta':
      case 'reasoning':
        this.grow('reasoning', part, part.delta ?? part.textDelta);
        return undefined;
      case 'text-start':
      case 'text-end':
        this.grow('text', part);
        return undefined;
      case 'reasoning-start':
      case 'reasoning-end':
        this.grow('reasoning', part);
        return undefined;
      case 'reasoning-signature':
        this.grow('reasoning', part).signature = part.signature;
        this.open.clear();
        return undefined;
      case 'redacted-reasoning':
        this.parts.push({ type: part.type, data: part.data });
        return undefined;
      case 'tool-call':
        // ai 4 parts have no id, so whatever follows a call is a new part.
        this.open.clear();
        this.parts.push(toolCallPart(part));
        return undefined;
      default:
        return undefined;
    }
  }

  private grow(type: 'text' | 'reasoning', { id = '', providerMetadata }: Part, delta = ''): Part {
    const key = `${type}:${id}`;
    let part = this.open.get(key);
    if (!part) {
      part = { type, text: '' };
      this.open.set(key, part);
      this.parts.push(part);
    }
    part.text += delta;
    if (providerMetadata) part.providerOptions = providerMetadata;
    return part;
  }
}

/** ai 6 and 7 give a finish reason as `{ unified, raw }`. */
const finishReasonOf = (reason: any): string | undefined => (typeof reason === 'object' ? reason?.unified : reason);

/** The provider gave no reason, as when the connection closed early. */
function neverFinished(reason: any): boolean {
  const unified = finishReasonOf(reason);
  return !unified || unified === 'unknown' || unified === 'interrupted'
    || (unified === 'other' && typeof reason === 'object' && reason.raw === undefined);
}

/** Read a stream, and cancel it when the reader leaves early. */
async function* readAll(stream: any, asked: AskedModel): AsyncGenerator<Part> {
  const reader = stream?.getReader?.();
  try {
    if (!reader) return yield* stream;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return;
      yield value;
    }
  } catch (error) {
    throw toModelError(error, asked);
  } finally {
    reader?.cancel().catch(() => undefined);
  }
}

function toToolChoice(choice: any): { type: string; toolName?: string } | undefined {
  if (!choice || typeof choice === 'string') return choice && { type: choice };
  return { type: 'tool', toolName: choice.toolName ?? choice.function?.name };
}

function schemaInstruction(messages: Message[], schema: object): string {
  const system = messages.filter((m) => m.role === 'system').map((m) => m.content);
  return [...system, `Respond only with JSON that matches this schema:\n${JSON.stringify(schema)}`].join('\n\n');
}
