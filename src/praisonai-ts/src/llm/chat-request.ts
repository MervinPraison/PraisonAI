/** Sending Chat Completions requests to OpenAI and to servers that speak its protocol. */

import type { ChatCompletion } from 'openai/resources/chat/completions';
import { ChatStream, type ChatClient } from './openai-fetch';
import { watchForDone } from './sse';
import { withRetries } from './retry';
import { activeTracer } from '../trace/active';
import { isOpenAIHost } from './openaiClientOptions';

interface ChatRequestOptions {
  signal?: AbortSignal;
  /** Tries after the first one (default 2). */
  maxRetries?: number;
  /** Milliseconds. */
  timeout?: number;
  headers?: Record<string, string>;
}

type Choice = ChatCompletion['choices'][number];

/** An answer. We offer function tools only, so a model calls no other kind; openai 6 has types for more. */
type ChatAnswer = Omit<ChatCompletion, 'choices'> & {
  choices: Array<Omit<Choice, 'message'> & {
    message: Omit<Choice['message'], 'tool_calls'> & {
      tool_calls?: Array<{ id: string; type: 'function'; function: { name: string; arguments: string } }>;
    };
  }>;
};

/** `<base URL> <model>` pairs that take tools only without reasoning. */
const toolsNeedNoReasoning = new Set<string>();

/**
 * `client.chat.completions.create(params, options)`, except that
 *
 * - a failed request is sent again as {@link withRetries} describes, not by the client;
 * - a stream always says how it finished (see {@link withFinishReason});
 * - when the server refuses tools together with the model's default reasoning,
 *   the request is sent again with `reasoning_effort: "none"`, and later ones
 *   start with it. The refusal is a 400 with "Function tools with
 *   reasoning_effort are not supported ...".
 */
export function createChat(client: ChatClient, params: Record<string, any> & { stream: true }, options?: ChatRequestOptions): Promise<AsyncIterable<any>>;
export function createChat(client: ChatClient, params: Record<string, any> & { stream?: false }, options?: ChatRequestOptions): Promise<ChatAnswer>;
export function createChat(client: ChatClient, params: any, options?: ChatRequestOptions): Promise<any> {
  const tracer = activeTracer();
  if (!tracer) return request(client, params, options);
  const provider = isOpenAIHost(client.baseURL) ? 'openai' : 'openai-compatible';
  return tracer.chat(provider, params, options?.signal, () => request(client, params, options));
}

async function request(client: ChatClient, params: any, options?: ChatRequestOptions): Promise<any> {
  if (!(params.tools?.length > 0) || params.reasoning_effort !== undefined) return send(client, params, options);
  const key = `${client.baseURL} ${params.model}`;
  const sendWithoutReasoning = () => send(client, { ...params, reasoning_effort: 'none' }, options);
  if (toolsNeedNoReasoning.has(key)) return sendWithoutReasoning();
  try {
    return await send(client, params, options);
  } catch (error: any) {
    if (error?.status !== 400 || !/function tools with reasoning_effort/i.test(String(error.message))) {
      throw error;
    }
    const answer = await sendWithoutReasoning().catch((second: any) => {
      // A model without the "none" effort refuses this too; the first message is the useful one.
      throw /reasoning.effort/i.test(`${second?.param} ${second?.message}`) ? error : second;
    });
    toolsNeedNoReasoning.add(key);
    return answer;
  }
}

function send(client: ChatClient, params: any, options?: ChatRequestOptions): Promise<any> {
  return withRetries(() => sendOnce(client, params, options), options);
}

async function sendOnce(client: ChatClient, params: any, options?: ChatRequestOptions): Promise<any> {
  const request: any = client.chat.completions.create(params, { ...options, maxRetries: 0 });
  if (!params.stream) return request;
  if (typeof request?.withResponse !== 'function') {
    const stream = await request;
    // A stand-in client has no response to watch; trust that its stream is whole.
    const endedWithDone = () => !(stream instanceof ChatStream) || stream.endedWithDone;
    return withFinishReason(stream, endedWithDone, options?.signal);
  }
  const { data, response } = await request.withResponse();
  return withFinishReason(data, watchForDone(response), options?.signal);
}

/**
 * The chunks of `stream`, plus a final one with a finish reason when the server
 * closed its answer properly but gave none. Groq has done so with some models,
 * and small OpenAI-compatible servers do. A stream that just stops gets none.
 */
async function* withFinishReason(
  stream: AsyncIterable<any>,
  endedWithDone: () => boolean,
  signal?: AbortSignal
): AsyncGenerator<any, void, undefined> {
  let finished = false;
  let calledTools = false;
  let endedWithUsage = false;
  for await (const chunk of stream) {
    const choice = chunk?.choices?.[0];
    if (choice?.finish_reason) finished = true;
    if (choice?.delta?.tool_calls?.length) calledTools = true;
    // The usage-only chunk is sent after the answer, so it marks the end too.
    endedWithUsage = !choice && Boolean(chunk?.usage);
    yield chunk;
  }
  if (finished || signal?.aborted || !(endedWithUsage || endedWithDone())) return;
  yield { choices: [{ index: 0, delta: {}, finish_reason: calledTools ? 'tool_calls' : 'stop' }] };
}
