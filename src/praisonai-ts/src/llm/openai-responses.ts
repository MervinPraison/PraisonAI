/**
 * Chat requests over OpenAI's Responses API, for the models that take tools
 * nowhere else. `createChat` loads this file with the first request that needs
 * it: a Chat Completions request goes in and Chat Completions answers come out,
 * so nothing above it knows the difference.
 *
 * OpenAI is asked to store nothing. What the model thought before a tool call
 * comes back encrypted, and goes back with the results of that call.
 *
 * Checked 25 December 2026 against https://developers.openai.com/api/docs/guides/
 * migrate-to-responses, reasoning, function-calling and streaming-responses.
 */

import { APIError } from 'openai/core/error';
import { toModelError, type AskedModel } from './model-error';
import { askedFor, askedOf, notAnAnswer, type ChatClient } from './openai-fetch';
import type { LLMError } from '../errors-base';
import { withOpenAISettings } from './openai-settings';
import { notYetHonoured } from '../utils/parity-notice';

type Fields = Record<string, any>;

/** Chat Completions fields that the Responses API does not have. */
const NOT_THERE = ['seed', 'stop', 'n', 'frequency_penalty', 'presence_penalty', 'logit_bias', 'logprobs', 'top_logprobs'];

/** The answer to a chat request, or its chunks when `params.stream` is set. */
export async function createResponse(client: ChatClient, params: Fields, options?: object): Promise<any> {
  const { messages, ...fields } = params;
  let kept = outputOf.get(client);
  if (!kept) outputOf.set(client, kept = new KeptOutput());
  const body = { ...toResponsesFields(fields), input: toInput(messages, kept), store: false };
  const answer = await client.responses!.create(body, options);
  const asked = askedFor.get(answer) ?? askedOf(client.baseURL, params.model);
  if (params.stream) return toChunks(await started(answer, asked), kept, asked);
  if (!answer?.output && !answer?.status) throw notAnAnswer(answer, client, params.model);
  if (answer.error || answer.status === 'failed') throw failure(answer.error, asked);
  kept.keep(answer);
  return Object.defineProperty(toCompletion(answer), '_request_id', { value: answer._request_id, enumerable: false });
}

/** `body`, a request to the Responses API, with fields named as in Chat Completions. */
export function withChatFields(body: Fields, fields: Fields, isOpenAI: boolean): Fields {
  const { model, tools, text } = body;
  const { model: _model, tools: _tools, ...added } = withOpenAISettings({ model, tools, response_format: text?.format }, fields, isOpenAI);
  if (text) delete added.response_format;
  return { ...body, ...toResponsesFields(added) };
}

// ---------------------------------------------------------------- request

function toResponsesFields(chat: Fields): Fields {
  const {
    tools, tool_choice: choice, response_format: format, verbosity, reasoning_effort: effort,
    max_tokens, max_completion_tokens = max_tokens, stream_options: _always, ...rest
  } = chat;
  for (const name of NOT_THERE) {
    if (rest[name] != null) notYetHonoured('Agent', `llm.${name}`, "OpenAI's Responses API has no such setting, so it is not sent.");
    delete rest[name];
  }
  const fields: Fields = {
    ...rest,
    max_output_tokens: max_completion_tokens,
    reasoning: effort && { effort },
    text: (format || verbosity) && { format: format && { type: format.type, ...format.json_schema }, verbosity },
  };
  if (tools?.length) {
    // Chat Completions is not strict unless asked; here it would be, where the schema allows it.
    fields.tools = tools.map((tool: any) => (tool.function ? { type: 'function', strict: false, ...tool.function } : tool));
    fields.tool_choice = choice?.function ? { type: 'function', name: choice.function.name } : choice;
  }
  return Object.fromEntries(Object.entries(fields).filter(([, value]) => value !== undefined));
}

function toInput(messages: Fields[], kept: KeptOutput): Fields[] {
  return messages.flatMap((message): Fields[] => {
    const { role, content, tool_call_id: id, tool_calls: calls } = message;
    if (role === 'tool') return [{ type: 'function_call_output', call_id: id, output: toContent(content) }];
    if (role !== 'assistant') return [{ role, content: toContent(content) }];
    const text = textOf(content);
    if (!calls?.length) return [{ role, content: text }];
    return kept.of(text, calls) ?? [
      ...(text ? [{ role, content: text }] : []),
      ...calls.map((call: any) => ({ type: 'function_call', call_id: call.id, name: call.function.name, arguments: call.function.arguments })),
    ];
  });
}

const textOf = (content: any): string =>
  (Array.isArray(content) ? content.map((part) => part.text ?? part.refusal ?? '').join('') : content ?? '');

function toContent(content: any): any {
  if (!Array.isArray(content)) return content ?? '';
  return content.map((part) => {
    if (part.type === 'text') return { type: 'input_text', text: part.text };
    if (part.type === 'image_url') return { type: 'input_image', image_url: part.image_url.url, detail: part.image_url.detail ?? 'auto' };
    if (part.type === 'file') return { type: 'input_file', ...part.file };
    return part;
  });
}

// -------------------------------------------------------- kept for the turn

const outputOf = new WeakMap<ChatClient, KeptOutput>();

/** Answers with tool calls that are remembered for one client; the oldest go first. */
const LIMIT = 200;

/** The output of each answer that called tools, by the id of its first call. */
class KeptOutput {
  private readonly answers = new Map<string, { said: string; output: Fields[] }>();

  keep(response: Fields): void {
    const { content, tool_calls: calls } = toMessage(response.output);
    if (!calls || response.status === 'incomplete') return;
    // Nothing is stored, so OpenAI could not find reasoning by its id alone.
    const output = response.output.filter((item: any) => item.type !== 'reasoning' || item.encrypted_content || item.content?.length);
    this.answers.set(calls[0].id, { said: fingerprint(content ?? '', calls), output });
    if (this.answers.size > LIMIT) this.answers.delete(this.answers.keys().next().value!);
  }

  /** Nothing when the message was changed since: then the change counts, not what the model said. */
  of(text: string, calls: any[]): Fields[] | undefined {
    const answer = this.answers.get(calls[0].id);
    return answer?.said === fingerprint(text, calls) ? answer.output : undefined;
  }
}

const fingerprint = (text: string, calls: any[]): string =>
  JSON.stringify([text, calls.map(({ id, function: { name, arguments: args } }) => [id, name, args])]);

// ----------------------------------------------------------------- answer

/** Between two messages of one answer, such as a remark and then the result. */
const GAP = '\n\n';

function toMessage(output: Fields[] = []) {
  const parts = (type: string, field: string) => output.filter((item) => item.type === 'message')
    .map((item) => item.content.filter((part: any) => part.type === type).map((part: any) => part[field]).join(''))
    .filter(Boolean).join(GAP) || null;
  const calls = output.filter((item) => item.type === 'function_call').map((item) => ({
    id: item.call_id as string, type: 'function' as const, function: { name: item.name as string, arguments: item.arguments as string },
  }));
  return { role: 'assistant', content: parts('output_text', 'text'), refusal: parts('refusal', 'refusal'), ...(calls.length ? { tool_calls: calls } : {}) };
}

function toCompletion(response: Fields) {
  const message = toMessage(response.output);
  const { id, created_at: created, model } = response;
  return {
    id, object: 'chat.completion', created, model, usage: toUsage(response.usage),
    choices: [{ index: 0, message, finish_reason: finishReason(response, Boolean(message.tool_calls)), logprobs: null }],
  };
}

function finishReason({ status, incomplete_details: details }: Fields, calledTools: boolean): string {
  if (status === 'incomplete') return details?.reason === 'content_filter' ? 'content_filter' : 'length';
  return calledTools ? 'tool_calls' : 'stop';
}

const toUsage = (usage?: Fields) => usage && {
  prompt_tokens: usage.input_tokens,
  completion_tokens: usage.output_tokens,
  total_tokens: usage.total_tokens,
  prompt_tokens_details: usage.input_tokens_details,
  completion_tokens_details: usage.output_tokens_details,
};

/**
 * `events` from the first one that says something. OpenAI also reports an
 * overload in a stream that it has opened; nothing was said yet, so that is
 * thrown here, where the request can be sent again.
 */
async function started(events: AsyncIterable<any>, asked: AskedModel): Promise<AsyncIterable<any>> {
  const iterator = events[Symbol.asyncIterator]();
  let first = await iterator.next();
  while (/^response\.(created|queued|in_progress)$/.test(first.value?.type)) first = await iterator.next();
  const error = errorIn(first.value);
  if (error) {
    await iterator.return?.();
    throw failure(error, asked);
  }
  return (async function* () {
    try {
      for (; !first.done; first = await iterator.next()) yield first.value;
    } finally {
      await iterator.return?.();
    }
  })();
}

/** The events as chunks of a chat answer. Without one that ends the answer there is no finish reason. */
async function* toChunks(events: AsyncIterable<any>, kept: KeptOutput, asked: AskedModel): AsyncGenerator<any, void, undefined> {
  /** Each tool call by its place in the output: its number among the calls, and whether its arguments have come. */
  const calls = new Map<number, { index: number; filled: boolean }>();
  const output: Fields[] = [];
  let speaking: number | undefined;
  const chunk = (delta: object, finish: string | null = null, more = {}) =>
    ({ object: 'chat.completion.chunk', choices: [{ index: 0, delta, finish_reason: finish }], ...more });

  for await (const event of events) {
    const { type, output_index: place, item, delta, response } = event;
    if (type === 'response.output_text.delta' || type === 'response.refusal.delta') {
      const said = speaking !== undefined && speaking !== place ? GAP + delta : delta;
      speaking = place;
      yield chunk(type === 'response.refusal.delta' ? { refusal: said } : { content: said });
    } else if (type === 'response.function_call_arguments.delta') {
      const call = calls.get(place);
      if (!call || !delta) continue;
      call.filled = true;
      yield chunk({ tool_calls: [{ index: call.index, function: { arguments: delta } }] });
    } else if (type === 'response.output_item.added' || type === 'response.output_item.done') {
      const done = type === 'response.output_item.done';
      if (done) output[place] = item;
      if (item.type !== 'function_call') continue;
      let call = calls.get(place);
      if (!call) {
        calls.set(place, call = { index: calls.size, filled: false });
        yield chunk({ tool_calls: [{ index: call.index, id: item.call_id, type: 'function', function: { name: item.name, arguments: '' } }] });
      }
      if (done && !call.filled) yield chunk({ tool_calls: [{ index: call.index, function: { arguments: item.arguments } }] });
    } else if (type === 'response.completed' || type === 'response.incomplete') {
      const answer = { ...response, output: output.filter(Boolean) };
      kept.keep(answer);
      yield chunk({}, finishReason(answer, calls.size > 0), { id: response.id, model: response.model, usage: toUsage(response.usage) });
    } else {
      const error = errorIn(event);
      // No status: what has begun to arrive is not asked for again.
      if (error) throw toModelError(new APIError(undefined, error, undefined, undefined), asked);
    }
  }
}

const errorIn = (event?: Fields): Fields | undefined =>
  (event?.type === 'error' ? event : event?.type === 'response.failed' ? event.response.error ?? {} : undefined);

/** The error of an answer that came with status 200, with the status that says whether to try again. */
function failure(error: Fields | null | undefined, asked: AskedModel): LLMError {
  const { code, message = 'The model failed to answer.' } = error ?? {};
  const status = code === 'rate_limit_exceeded' ? 429 : !code || code === 'server_error' || /overloaded/.test(code) ? 500 : 400;
  return toModelError(APIError.generate(status, { error: { ...error, message } }, undefined, new Headers()), asked);
}
