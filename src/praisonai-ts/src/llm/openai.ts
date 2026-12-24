import OpenAI from 'openai';
import { buildOpenAIClientOptions, resolveOpenAIApiKey, getEnv } from './openaiClientOptions';
import { Logger } from '../utils/logger';
import { logErrorOnce } from '../utils/log-once';
import { checkModelRequest } from '../model-harness/guard';
import { cancelledOr, tokenLimitError, untilFinished } from './answer-outcome';
import type { ChatCompletionTool, ChatCompletionToolChoiceOption, ChatCompletionMessageParam, ChatCompletionReasoningEffort } from 'openai/resources/chat/completions';

// The API-key check lives in getOpenAIClient(), where the client is actually
// created — importing the package must not throw for users of non-OpenAI
// providers (anthropic/..., google/...) who never touch the OpenAI path.

export interface LLMResponse {
    content: string;
    role: string;
    tool_calls?: Array<{
        id: string;
        type: string;
        function: {
            name: string;
            arguments: string;
        };
    }>;
    /** The provider's finish reason. `length` means `content` was cut at the token limit. */
    finishReason?: string;
}

// Using OpenAI's types for compatibility
type ChatRole = 'system' | 'user' | 'assistant' | 'tool';

// Our internal message format, compatible with OpenAI's API
interface ChatMessage {
    role: ChatRole;
    content: string | null;
    tool_call_id?: string;
    tool_calls?: Array<{
        id: string;
        type: string;
        function: {
            name: string;
            arguments: string;
        };
    }>;
}

// Convert our ChatMessage to OpenAI's ChatCompletionMessageParam
function convertToOpenAIMessage(message: ChatMessage): ChatCompletionMessageParam {
    // Basic conversion for common message types
    if (message.role === 'system' || message.role === 'user' || message.role === 'assistant') {
        return {
            role: message.role,
            content: message.content || '',
            ...(message.tool_calls ? { tool_calls: message.tool_calls } : {})
        } as ChatCompletionMessageParam;
    }
    
    // Handle tool messages
    if (message.role === 'tool') {
        return {
            role: 'tool',
            content: message.content || '',
            tool_call_id: message.tool_call_id || ''
        } as ChatCompletionMessageParam;
    }
    
    // Default fallback
    return {
        role: 'user',
        content: message.content || ''
    };
}

// Convert custom tool format to OpenAI's ChatCompletionTool format
function convertToOpenAITool(tool: any): ChatCompletionTool {
    // If it's already in the correct format, return it
    if (tool.type === 'function' && typeof tool.type === 'string') {
        // Ensure the function name is valid
        if (!tool.function?.name || tool.function.name.trim() === '') {
            tool.function.name = `function_${Math.random().toString(36).substring(2, 9)}`;
        }
        return tool as ChatCompletionTool;
    }
    
    // Generate a valid function name if none is provided
    const functionName = tool.function?.name && tool.function.name.trim() !== '' 
        ? tool.function.name 
        : `function_${Math.random().toString(36).substring(2, 9)}`;
    
    // Otherwise, try to convert it
    return {
        type: 'function',
        function: {
            name: functionName,
            description: tool.function?.description || `Function ${functionName}`,
            parameters: tool.function?.parameters || {}
        }
    };
}

// Cached OpenAI client for the env-only fallback path, keyed on the
// credentials that determine client identity (API key + base URL). Keying on
// existence alone would reuse a client built from a stale key even after the
// environment changed — a real defect for long-lived processes (e.g. a mobile
// app whose settings screen updates the key without restarting).
let cachedClient: OpenAI | null = null;
let cachedIdentity: string | null = null;

// Get cached OpenAI client instance. Rebuilds when the API key or base URL
// changes so a rotated/updated credential is picked up without a restart.
export async function getOpenAIClient(): Promise<OpenAI> {
    const apiKey = resolveOpenAIApiKey();
    if (!apiKey) {
        throw new Error('OPENAI_API_KEY not found in environment variables');
    }
    const baseURL = getEnv('OPENAI_BASE_URL') ?? '';
    // Never log `identity`: it contains the secret API key.
    const identity = `${apiKey}\u0000${baseURL}`;
    if (cachedClient !== null && cachedIdentity === identity) {
        return cachedClient;
    }
    // Build synchronously and capture in a local before any await. Returning
    // the local (not the shared field) makes the result immune to a concurrent
    // credential change or resetOpenAIClient() that runs during the await —
    // each caller keeps the client it actually built for its own identity.
    const client = new OpenAI(buildOpenAIClientOptions({
        apiKey,
        ...(baseURL ? { baseURL } : {})
    }));
    cachedClient = client;
    cachedIdentity = identity;
    await Logger.debug('OpenAI client initialized');
    return client;
}

/**
 * Reset the cached env-only OpenAI client so the next call rebuilds it.
 *
 * Useful for tests and for a settings screen that wants to force a rebuild
 * after updating credentials without depending on the cache-invalidation rule.
 *
 * @example
 * resetOpenAIClient();
 */
export function resetOpenAIClient(): void {
    cachedClient = null;
    cachedIdentity = null;
}

/** response_format payload for Chat Completions (json_schema / json_object). */
export type ResponseFormat =
    | { type: 'json_object' }
    | { type: 'json_schema'; json_schema: { name: string; schema: Record<string, any>; strict?: boolean } };

/**
 * Per-service credential/transport options. Mirrors Python's per-agent
 * `api_key` / `base_url` so callers can pass credentials without relying on
 * process env, and can inject a custom `fetch` for browser-like runtimes.
 */
export interface OpenAIServiceOptions {
    apiKey?: string;
    baseURL?: string;
    fetch?: typeof fetch;
    dangerouslyAllowBrowser?: boolean;
    /**
     * Receives each call's provider `usage`. When set, streamed requests also
     * ask for usage (`stream_options.include_usage`).
     */
    onUsage?: (usage: unknown) => void;
    /**
     * Receives each call's finish reason (`stop`, `length`, `tool_calls`,
     * `content_filter`, ...), for the calls that return only text.
     */
    onFinish?: (finishReason: string) => void;
}

export const DEFAULT_OPENAI_SERVICE_MODEL = 'gpt-6-luna';

const LUNA_MODEL_RE = /^gpt-6-luna(?:$|-)/i;
const REASONING_FAMILY_RE = /^(gpt-5|gpt-6|o1|o3|o4)(?:$|[.-])/i;

function bareOpenAIModel(model: string): string {
    return model.split('/').pop() ?? model;
}

/**
 * How current OpenAI models accept function tools on Chat Completions.
 *
 * - `effort-none`: only with `reasoning_effort: "none"`.
 * - `responses-only`: not at all; the model needs the Responses API.
 *
 * Checked 24 December 2026 against:
 * - https://developers.openai.com/api/docs/guides/migrate-to-responses
 *   ("Starting with GPT-5.4, Chat Completions does not support tool calling
 *   with `reasoning_effort` values other than `none`.")
 * - https://developers.openai.com/api/docs/guides/latest-model/gpt-6-astra
 *   (the GPT-6 rules), and https://developers.openai.com/api/docs/models/<id>
 *   for the efforts each model takes.
 *
 * gpt-6.2-sol, gpt-6.2-astra and gpt-6.3-astra are `responses-only` because
 * they do not take `none`, the one effort the first rule allows. GPT-5.4 is
 * left out: `none` is already its default.
 */
const OPENAI_CHAT_TOOL_RULES: Readonly<Record<string, 'effort-none' | 'responses-only'>> = {
    'gpt-5.5': 'effort-none',
    'gpt-5.6': 'effort-none',
    'gpt-5.6-sol': 'effort-none',
    'gpt-5.6-terra': 'effort-none',
    'gpt-5.6-luna': 'effort-none',
    'gpt-6-sol': 'effort-none',
    'gpt-6-luna': 'effort-none',
    'gpt-6-astra': 'responses-only',
    'gpt-6.1-sol': 'responses-only',
    'gpt-6.1-terra': 'responses-only',
    'gpt-6.2-sol': 'responses-only',
    'gpt-6.2-astra': 'responses-only',
    'gpt-6.3-astra': 'responses-only',
};

function chatToolRule(model: string): 'effort-none' | 'responses-only' | undefined {
    const name = bareOpenAIModel(model).toLowerCase().replace(/-\d{4}-\d{2}-\d{2}$/, '');
    return Object.prototype.hasOwnProperty.call(OPENAI_CHAT_TOOL_RULES, name) ? OPENAI_CHAT_TOOL_RULES[name] : undefined;
}

const OPENAI_HOST_RE = /^https?:\/\/(?:[\w-]+\.)?api\.openai\.com(?:[:/]|$)/i;

/**
 * Reject a tool request that OpenAI's Chat Completions API cannot serve, with
 * a message that says what to do. Other base URLs are left alone: a gateway
 * may translate the request to the Responses API itself.
 */
export function assertChatToolsSupported(model: string, baseURL: string | undefined): void {
    if (chatToolRule(model) !== 'responses-only' || !OPENAI_HOST_RE.test(baseURL ?? '')) return;
    throw new Error(
        `OpenAI model '${model}' supports tools only through the Responses API, which this SDK does not use yet. ` +
        `Use a model that supports tools on Chat Completions, such as gpt-6-luna or gpt-6-sol, or remove the tools.`
    );
}

export function openaiSamplingParams(
    model: string,
    temperature: number,
    hasTools = false,
    hasCustomSampling = false
): {
    temperature?: number;
    reasoning_effort?: ChatCompletionReasoningEffort;
} {
    const bare = bareOpenAIModel(model);
    const customTemperature = temperature !== 0.7;
    // Chat Completions only supports tools and custom sampling on Luna
    // at reasoning effort "none". The installed SDK predates that value.
    if (LUNA_MODEL_RE.test(bare)) {
        if (hasTools || customTemperature || hasCustomSampling) {
            return {
                reasoning_effort: 'none' as ChatCompletionReasoningEffort,
                ...(customTemperature ? { temperature } : {}),
            };
        }
        return {};
    }
    if (REASONING_FAMILY_RE.test(bare)) {
        return hasTools && chatToolRule(bare) === 'effort-none'
            ? { reasoning_effort: 'none' as ChatCompletionReasoningEffort }
            : {};
    }
    return { temperature };
}

export function openaiTokenLimitParam(
    model: string,
    maxTokens?: number
): { max_tokens?: number; max_completion_tokens?: number } {
    if (maxTokens === undefined) return {};
    return REASONING_FAMILY_RE.test(bareOpenAIModel(model))
        ? { max_completion_tokens: maxTokens }
        : { max_tokens: maxTokens };
}

export function isUnverifiedStreamError(err: unknown): boolean {
    const seen = new Set<unknown>();
    let cur: unknown = err;
    while (cur != null && !seen.has(cur)) {
        seen.add(cur);
        const rec = typeof cur === 'object' ? (cur as Record<string, unknown>) : null;
        const nested = rec && typeof rec.error === 'object' && rec.error !== null
            ? (rec.error as Record<string, unknown>).message
            : undefined;
        const msg = `${cur instanceof Error ? cur.message : rec && 'message' in rec ? String(rec.message) : String(cur)} ${nested ? String(nested) : ''}`.toLowerCase();
        if (
            msg.includes('must be verified to stream') ||
            (msg.includes('organization') && msg.includes('verified') && msg.includes('stream'))
        ) {
            return true;
        }
        cur = rec && 'cause' in rec ? rec.cause : undefined;
    }
    return false;
}

export async function warnUnverifiedStreamFallback(model: string, warned: Set<string>): Promise<void> {
    if (warned.has(model)) return;
    warned.add(model);
    await Logger.warn(
        `OpenAI organization is not verified for streaming on ${model}; falling back to non-streaming response. ` +
        `To enable streaming, verify at https://platform.openai.com/settings/organization/general`
    );
}

export class OpenAIService {
    private model: string;
    private client: OpenAI | null = null;
    private options: OpenAIServiceOptions;
    private unverifiedStreamWarned = new Set<string>();

    constructor(model: string = DEFAULT_OPENAI_SERVICE_MODEL, options: OpenAIServiceOptions = {}) {
        this.model = model;
        this.options = options;
        Logger.debug(`OpenAIService initialized with model: ${model}`);
    }

    // Lazy initialization of client
    private async getClient(hasTools = false): Promise<OpenAI> {
        checkModelRequest(this.model);
        if (!this.client) {
            // When explicit credentials/transport are supplied, build a
            // dedicated client so they are honoured instead of the shared
            // env-only singleton.
            const { apiKey, baseURL, fetch, dangerouslyAllowBrowser } = this.options;
            if (apiKey != null || baseURL || fetch) {
                this.client = new OpenAI(buildOpenAIClientOptions(
                    {
                        apiKey: resolveOpenAIApiKey(apiKey, baseURL || undefined),
                        ...(baseURL ? { baseURL } : {}),
                    },
                    { fetch, dangerouslyAllowBrowser }
                ));
            } else {
                this.client = await getOpenAIClient();
            }
        }
        if (hasTools) assertChatToolsSupported(this.model, this.client.baseURL);
        return this.client;
    }

    private reportUsage(usage: unknown): void {
        if (usage && this.options.onUsage) this.options.onUsage(usage);
    }

    private reportFinish(finishReason: string | null | undefined, onFinish = this.options.onFinish): void {
        if (!finishReason) return;
        if (onFinish) onFinish(finishReason);
        else if (finishReason === 'length') void Logger.warn(`${this.model}: the answer was cut at the token limit`);
    }

    /** The chunks of a chat stream; rejects if the stream stops before the answer is finished. */
    private readStream(
        stream: AsyncIterable<any>,
        signal?: AbortSignal,
        onFinish?: (finishReason: string) => void
    ): AsyncIterable<any> {
        return untilFinished(stream, (chunk) => {
            const choice = chunk.choices?.[0];
            if (choice?.finish_reason) this.reportFinish(choice.finish_reason, onFinish);
            // The usage-only chunk is sent after the answer, so it marks the end too.
            return { text: choice?.delta?.content, finished: choice?.finish_reason || (!choice && chunk.usage) };
        }, signal);
    }

    /** Ask a stream for its usage only when someone is listening. */
    private streamUsageParams(): { stream_options?: { include_usage: true } } {
        return this.options.onUsage ? { stream_options: { include_usage: true } } : {};
    }

    /** Set once the server has rejected `stream_options`; later streams skip it. */
    private streamUsageRejected = false;

    /**
     * Open a chat stream, asking for usage when metered. Some OpenAI-compatible
     * servers reject `stream_options`; then stream without it (unmetered) for
     * the rest of this service's life, and warn once.
     */
    private async createChatStream(client: OpenAI, params: any, signal?: AbortSignal): Promise<any> {
        const usage = this.streamUsageRejected ? {} : this.streamUsageParams();
        try {
            return await client.chat.completions.create({ ...params, ...usage, stream: true }, { signal });
        } catch (err) {
            const status = (err as { status?: number } | null)?.status;
            const message = String((err as { message?: unknown } | null)?.message ?? '');
            if (!usage.stream_options || (status !== 400 && status !== 422) || !/stream_options|include_usage/i.test(message)) {
                throw err;
            }
            this.streamUsageRejected = true;
            void Logger.warn(`[budget] ${this.model}: the server rejected stream_options; streamed calls are not counted toward maxBudget`);
            return await client.chat.completions.create({ ...params, stream: true }, { signal });
        }
    }

    private samplingParams(temperature: number, hasTools = false): {
        temperature?: number;
        reasoning_effort?: ChatCompletionReasoningEffort;
    } {
        return openaiSamplingParams(this.model, temperature, hasTools);
    }

    async generateText(
        prompt: string,
        systemPrompt: string = '',
        temperature: number = 0.7,
        tools?: ChatCompletionTool[],
        tool_choice?: ChatCompletionToolChoiceOption,
        responseFormat?: ResponseFormat,
        signal?: AbortSignal,
        onFinish?: (finishReason: string) => void
    ): Promise<string> {
        await Logger.startSpinner('Generating text with OpenAI...');
        
        const messages: ChatMessage[] = [];
        if (systemPrompt) {
            messages.push({ role: 'system', content: systemPrompt });
        }
        messages.push({ role: 'user', content: prompt });

        try {
            // Convert messages to OpenAI format
            const openAIMessages = messages.map(convertToOpenAIMessage);
            
            // Convert tools to OpenAI format if provided
            const openAITools = tools ? tools.map(convertToOpenAITool) : undefined;
            
            const completion = await this.getClient(Boolean(openAITools?.length)).then(client =>
                client.chat.completions.create({
                    model: this.model,
                    ...this.samplingParams(temperature, Boolean(openAITools?.length)),
                    messages: openAIMessages,
                    tools: openAITools,
                    tool_choice,
                    ...(responseFormat ? { response_format: responseFormat } : {})
                }, { signal })
            );

            this.reportUsage(completion.usage);
            const finishReason = completion.choices[0]?.finish_reason;
            this.reportFinish(finishReason, onFinish);
            const message = completion.choices[0]?.message;
            if (!message) {
                throw new Error('No response from OpenAI');
            }

            // Check for tool calls
            if (message.tool_calls && message.tool_calls.length > 0) {
                await Logger.debug('Tool calls detected in generateText', { tool_calls: message.tool_calls });
                // For backward compatibility, we return a message about tool calls
                return 'The model wants to use tools. Please use generateChat or chatCompletion instead.';
            }
            
            const response = message.content;
            if (!response) {
                if (finishReason === 'length') throw tokenLimitError();
                throw new Error('No content in response from OpenAI');
            }

            await Logger.stopSpinner(true);
            await Logger.section('Generated Response', response);
            return response;
        } catch (error) {
            await Logger.stopSpinner(false);
            const failure = cancelledOr(error, signal);
            await logErrorOnce('Error generating text', failure);
            throw failure;
        }
    }

    async generateChat(
        messages: ChatMessage[],
        temperature: number = 0.7,
        tools?: ChatCompletionTool[],
        tool_choice?: ChatCompletionToolChoiceOption,
        responseFormat?: ResponseFormat,
        signal?: AbortSignal
    ): Promise<LLMResponse> {
        await Logger.startSpinner('Generating chat response...');

        try {
            // Convert messages to OpenAI format
            const openAIMessages = messages.map(convertToOpenAIMessage);
            
            // Convert tools to OpenAI format if provided
            const openAITools = tools ? tools.map(convertToOpenAITool) : undefined;
            
            const completion = await this.getClient(Boolean(openAITools?.length)).then(client =>
                client.chat.completions.create({
                    model: this.model,
                    ...this.samplingParams(temperature, Boolean(openAITools?.length)),
                    messages: openAIMessages,
                    tools: openAITools,
                    tool_choice,
                    ...(responseFormat ? { response_format: responseFormat } : {})
                }, { signal })
            );

            this.reportUsage(completion.usage);
            const finishReason = completion.choices[0]?.finish_reason;
            this.reportFinish(finishReason);
            const response = completion.choices[0]?.message;
            if (!response) {
                throw new Error('No response from OpenAI');
            }

            await Logger.stopSpinner(true);
            const result: LLMResponse = {
                content: response.content || '',
                role: response.role,
                ...(finishReason ? { finishReason } : {})
            };
            
            // Add tool calls if they exist
            if (response.tool_calls && response.tool_calls.length > 0) {
                result.tool_calls = response.tool_calls;
                await Logger.debug('Tool calls detected', { tool_calls: result.tool_calls });
            }
            await Logger.section('Chat Response', result.content);
            return result;
        } catch (error) {
            await Logger.stopSpinner(false);
            const failure = cancelledOr(error, signal);
            await logErrorOnce('Error generating chat response', failure);
            throw failure;
        }
    }

    async streamText(
        prompt: string,
        systemPrompt: string = '',
        temperature: number = 0.7,
        onToken: (token: string) => void,
        tools?: ChatCompletionTool[],
        tool_choice?: ChatCompletionToolChoiceOption,
        onToolCall?: (toolCall: any) => void,
        signal?: AbortSignal
    ): Promise<void> {
        await Logger.debug('Starting text stream...', {
            model: this.model,
            temperature
        });

        const messages: ChatMessage[] = [];
        if (systemPrompt) {
            messages.push({ role: 'system', content: systemPrompt });
        }
        messages.push({ role: 'user', content: prompt });

        try {
            // Convert messages to OpenAI format
            const openAIMessages = messages.map(convertToOpenAIMessage);
            
            // Convert tools to OpenAI format if provided
            const openAITools = tools ? tools.map(convertToOpenAITool) : undefined;
            
            const client = await this.getClient(Boolean(openAITools?.length));
            const requestParams = {
                model: this.model,
                ...this.samplingParams(temperature, Boolean(openAITools?.length)),
                messages: openAIMessages,
                tools: openAITools,
                tool_choice
            };
            let stream;
            try {
                stream = await client.chat.completions.create({ ...requestParams, stream: true }, { signal });
            } catch (streamError) {
                if (!isUnverifiedStreamError(streamError)) throw streamError;
                await warnUnverifiedStreamFallback(this.model, this.unverifiedStreamWarned);
                const completion = await client.chat.completions.create({ ...requestParams, stream: false }, { signal });
                this.reportFinish(completion.choices[0]?.finish_reason);
                const msg = completion.choices[0]?.message;
                if (msg?.content) onToken(msg.content);
                if (msg?.tool_calls && onToolCall) {
                    for (const tc of msg.tool_calls) onToolCall(tc);
                }
                return;
            }

            let fullResponse = '';
            const toolCalls: Record<number, any> = {};
            
            for await (const chunk of this.readStream(stream, signal)) {
                const delta = chunk.choices?.[0]?.delta;
                
                // Handle content tokens
                if (delta?.content) {
                    const token = delta.content;
                    fullResponse += token;
                    onToken(token);
                }
                
                // Handle tool calls
                if (delta?.tool_calls && delta.tool_calls.length > 0) {
                    for (const toolCall of delta.tool_calls) {
                        const { index } = toolCall;
                        
                        if (!toolCalls[index]) {
                            toolCalls[index] = {
                                id: toolCall.id,
                                type: toolCall.type,
                                function: {
                                    name: toolCall.function?.name || '',
                                    arguments: ''
                                }
                            };
                        }
                        
                        // Accumulate function arguments
                        if (toolCall.function?.arguments) {
                            toolCalls[index].function.arguments += toolCall.function.arguments;
                        }
                        
                        // Call the onToolCall callback if provided
                        if (onToolCall) {
                            onToolCall(toolCalls[index]);
                        }
                    }
                }
            }

            await Logger.debug('Stream completed successfully');
        } catch (error) {
            const failure = cancelledOr(error, signal);
            await logErrorOnce('Error in text stream', failure);
            throw failure;
        }
    }

    async streamChat(
        messages: ChatMessage[],
        temperature: number = 0.7,
        onToken: (token: string) => void,
        signal?: AbortSignal,
        onFinish?: (finishReason: string) => void
    ): Promise<string> {
        await Logger.debug('Starting chat stream with messages...', {
            model: this.model,
            messageCount: messages.length
        });

        try {
            const openAIMessages = messages.map(convertToOpenAIMessage);
            
            const client = await this.getClient();
            const requestParams = {
                model: this.model,
                ...this.samplingParams(temperature),
                messages: openAIMessages
            };
            let stream;
            try {
                stream = await this.createChatStream(client, requestParams, signal);
            } catch (streamError) {
                if (!isUnverifiedStreamError(streamError)) throw streamError;
                await warnUnverifiedStreamFallback(this.model, this.unverifiedStreamWarned);
                const completion = await client.chat.completions.create({ ...requestParams, stream: false }, { signal });
                this.reportUsage(completion.usage);
                const finishReason = completion.choices[0]?.finish_reason;
                this.reportFinish(finishReason, onFinish);
                const content = completion.choices[0]?.message?.content || '';
                if (content) onToken(content);
                else if (finishReason === 'length') throw tokenLimitError();
                return content;
            }

            let fullResponse = '';
            let finishReason: string | undefined;

            for await (const chunk of this.readStream(stream, signal, onFinish)) {
                this.reportUsage(chunk.usage);
                const delta = chunk.choices?.[0]?.delta;
                finishReason = chunk.choices?.[0]?.finish_reason ?? finishReason;
                if (delta?.content) {
                    const token = delta.content;
                    fullResponse += token;
                    onToken(token);
                }
            }

            if (!fullResponse && finishReason === 'length') throw tokenLimitError();

            await Logger.debug('Chat stream completed');
            return fullResponse;
        } catch (error) {
            const failure = cancelledOr(error, signal);
            await logErrorOnce('Error in chat stream', failure);
            throw failure;
        }
    }

    /**
     * Streaming chat that also surfaces tool calls. Text deltas are emitted
     * through `onToken` as they arrive; tool-call fragments are accumulated
     * across chunks and returned once the stream ends. This is the building
     * block that lets a streaming agent interleave reasoning text with tool
     * use in a single request (instead of streaming XOR tools).
     *
     * @returns The full streamed text plus any accumulated tool calls.
     */
    async streamChatWithTools(
        messages: ChatMessage[],
        temperature: number = 0.7,
        tools?: ChatCompletionTool[],
        onToken?: (token: string) => void,
        tool_choice?: ChatCompletionToolChoiceOption,
        responseFormat?: ResponseFormat,
        signal?: AbortSignal
    ): Promise<LLMResponse> {
        await Logger.debug('Starting chat stream with tools...', {
            model: this.model,
            messageCount: messages.length
        });

        try {
            const openAIMessages = messages.map(convertToOpenAIMessage);
            const openAITools = tools ? tools.map(convertToOpenAITool) : undefined;

            const client = await this.getClient(Boolean(openAITools?.length));
            const requestParams = {
                model: this.model,
                ...this.samplingParams(temperature, Boolean(openAITools?.length)),
                messages: openAIMessages,
                tools: openAITools,
                tool_choice,
                ...(responseFormat ? { response_format: responseFormat } : {})
            };
            let stream;
            try {
                stream = await this.createChatStream(client, requestParams, signal);
            } catch (streamError) {
                if (!isUnverifiedStreamError(streamError)) throw streamError;
                await warnUnverifiedStreamFallback(this.model, this.unverifiedStreamWarned);
                const completion = await client.chat.completions.create({ ...requestParams, stream: false }, { signal });
                this.reportUsage(completion.usage);
                const finishReason = completion.choices[0]?.finish_reason;
                this.reportFinish(finishReason);
                const msg = completion.choices[0]?.message;
                const content = msg?.content || '';
                if (content && onToken) onToken(content);
                return {
                    content,
                    role: msg?.role || 'assistant',
                    ...(finishReason ? { finishReason } : {}),
                    ...(msg?.tool_calls && msg.tool_calls.length > 0 ? { tool_calls: msg.tool_calls } : {})
                };
            }

            let fullResponse = '';
            let finishReason: string | undefined;
            const toolCalls: Record<number, any> = {};

            for await (const chunk of this.readStream(stream, signal)) {
                this.reportUsage(chunk.usage);
                const delta = chunk.choices?.[0]?.delta;
                finishReason = chunk.choices?.[0]?.finish_reason ?? finishReason;
                if (!delta) continue;

                // Stream text deltas as they arrive.
                if (delta.content) {
                    const token = delta.content;
                    fullResponse += token;
                    if (onToken) onToken(token);
                }

                // Accumulate tool-call fragments across chunks. The id/name
                // arrive on the first fragment; arguments stream in pieces.
                if (delta.tool_calls && delta.tool_calls.length > 0) {
                    for (const toolCall of delta.tool_calls) {
                        const index = toolCall.index ?? 0;
                        if (!toolCalls[index]) {
                            toolCalls[index] = {
                                id: toolCall.id || '',
                                type: toolCall.type || 'function',
                                function: {
                                    name: toolCall.function?.name || '',
                                    arguments: ''
                                }
                            };
                        }
                        if (toolCall.id) toolCalls[index].id = toolCall.id;
                        if (toolCall.function?.name) {
                            toolCalls[index].function.name = toolCall.function.name;
                        }
                        if (toolCall.function?.arguments) {
                            toolCalls[index].function.arguments += toolCall.function.arguments;
                        }
                    }
                }
            }

            const result: LLMResponse = {
                content: fullResponse,
                role: 'assistant',
                ...(finishReason ? { finishReason } : {})
            };
            const collected = Object.keys(toolCalls)
                .map(k => Number(k))
                .sort((a, b) => a - b)
                .map(i => toolCalls[i]);
            if (collected.length > 0) {
                result.tool_calls = collected;
                await Logger.debug('Tool calls detected in stream', { tool_calls: collected });
            }

            await Logger.debug('Chat stream with tools completed');
            return result;
        } catch (error) {
            const failure = cancelledOr(error, signal);
            await logErrorOnce('Error in chat stream with tools', failure);
            throw failure;
        }
    }

    async chatCompletion(
        messages: ChatMessage[],
        temperature: number = 0.7,
        tools?: ChatCompletionTool[],
        tool_choice?: ChatCompletionToolChoiceOption
    ): Promise<LLMResponse> {
        await Logger.startSpinner('Chat completion with OpenAI...');

        try {
            // Convert messages to OpenAI format
            const openAIMessages = messages.map(convertToOpenAIMessage);
            
            // Convert tools to OpenAI format if provided
            const openAITools = tools ? tools.map(convertToOpenAITool) : undefined;
            
            const completion = await this.getClient(Boolean(openAITools?.length)).then(client =>
                client.chat.completions.create({
                    model: this.model,
                    ...this.samplingParams(temperature, Boolean(openAITools?.length)),
                    messages: openAIMessages,
                    tools: openAITools,
                    tool_choice
                })
            );

            // Safely access the message
            if (!completion.choices || completion.choices.length === 0 || !completion.choices[0].message) {
                throw new Error('No response from OpenAI');
            }
            
            const finishReason = completion.choices[0].finish_reason;
            this.reportFinish(finishReason);
            const message = completion.choices[0].message;
            const response: LLMResponse = {
                content: message.content || '',
                role: message.role,
                ...(finishReason ? { finishReason } : {})
            };
            
            // Add tool calls if they exist
            if (message.tool_calls && message.tool_calls.length > 0) {
                response.tool_calls = message.tool_calls;
                await Logger.debug('Tool calls detected', { tool_calls: response.tool_calls });
            }

            await Logger.stopSpinner(true);
            await Logger.section('Chat Completion Response', response.content);
            return response;
        } catch (error) {
            await Logger.stopSpinner(false);
            await logErrorOnce('Error in chat completion', error);
            throw error;
        }
    }
}
