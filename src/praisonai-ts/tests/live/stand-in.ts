/**
 * Local servers in the place of OpenAI, Claude and Gemini, to try the live tests
 * without a key and without money: `npm run test:live:stand-in`.
 *
 * They answer the questions of `cases.ts` as a good model would, and refuse what
 * the real servers are known to refuse. They show that the tests work, and
 * nothing about the real services.
 */
import { startModelServer, type RecordedRequest, type ScriptedReply } from '../helpers/http-model-server';
import { NO_SUCH_MODEL, PROVIDERS, type ProviderId } from './spending';

export const STAND_IN_KEY = 'stand-in-key-that-opens-nothing';

const providerOf = (request: RecordedRequest): ProviderId =>
  (request.protocol === 'gemini' ? 'google' : request.protocol === 'anthropic' ? 'anthropic' : 'openai');

const refuse = (status: number, type: string, message: string, code?: string): ScriptedReply => ({ status, error: { type, message, code } });

/** What the real servers refuse. */
function refused(request: RecordedRequest): ScriptedReply | undefined {
  const { body, headers, path, protocol } = request;
  const google = protocol === 'gemini';
  const key = google ? headers['x-goog-api-key'] : protocol === 'anthropic' ? headers['x-api-key'] : headers.authorization?.replace('Bearer ', '');
  if (key !== STAND_IN_KEY) {
    return google ? refuse(400, 'INVALID_ARGUMENT', 'API key not valid. Please pass a valid API key.')
      : protocol === 'anthropic' ? refuse(401, 'authentication_error', 'invalid x-api-key')
        : refuse(401, 'invalid_request_error', 'Incorrect API key provided: sk-wron**********test.', 'invalid_api_key');
  }
  if ((google ? path : body.model).includes(NO_SUCH_MODEL)) {
    return google ? refuse(404, 'NOT_FOUND', `models/${NO_SUCH_MODEL} is not found for API version v1beta.`)
      : protocol === 'anthropic' ? refuse(404, 'not_found_error', `model: ${NO_SUCH_MODEL}`)
        // The Responses API is said to answer 400, and Chat Completions 404.
        : refuse(protocol === 'responses' ? 400 : 404, 'invalid_request_error', `The model \`${NO_SUCH_MODEL}\` does not exist or you do not have access to it.`, 'model_not_found');
  }
  const samples = body.temperature !== undefined || body.top_p !== undefined;
  if (protocol === 'anthropic' && (samples || body.top_k !== undefined || body.thinking?.type === 'enabled')) {
    return refuse(400, 'invalid_request_error', 'This model takes no sampling parameters and no budget_tokens.');
  }
  const usedTools = request.messages.some(({ content }) => Array.isArray(content) && content.some(({ type }) => type === 'tool_use' || type === 'tool_result'));
  if (protocol === 'anthropic' && usedTools && !body.tools?.length) {
    return refuse(400, 'invalid_request_error', 'Requests which have `tool_use` or `tool_result` blocks must define tools');
  }
  if (protocol === 'openai') {
    if (body.max_tokens !== undefined) return refuse(400, 'invalid_request_error', "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead.");
    if (body.reasoning_effort !== 'none' && (samples || body.tools?.length)) {
      return refuse(400, 'invalid_request_error', 'Function tools with reasoning_effort are not supported for this model in /v1/chat/completions.');
    }
  }
  return undefined;
}

/** The words of a message part, in each protocol. */
const textOf = (part: any): string => (typeof part === 'string' ? part
  : Array.isArray(part) ? part.map(textOf).join('')
    : part?.type === 'tool_result' || part?.functionResponse ? '' : textOf(part?.text ?? part?.content ?? part?.parts ?? ''));

/** The results of tools that this message brings. */
function resultsOf(message: any): string[] {
  if (message.role === 'tool') return [textOf(message.content)];
  if (message.type === 'function_call_output') return [textOf(message.output)];
  return [message.content ?? [], message.parts ?? []].flat()
    .flatMap((part: any) => (part?.type === 'tool_result' ? [textOf(part.content)]
      : part?.functionResponse ? [JSON.stringify(part.functionResponse.response)] : []));
}

/** The question, what was said before it, and what tools have answered since. */
function readTalk({ body, messages }: RecordedRequest) {
  const isQuestion = (message: any) => message.role === 'user' && textOf(message) !== '';
  const at = messages.map(isQuestion).lastIndexOf(true);
  const system = [body.system, body.instructions, body.systemInstruction, ...messages.filter((m) => /system|developer/.test(m.role))].map(textOf).join('\n');
  return { system, question: textOf(messages[at]), before: messages.slice(0, at).map(textOf).join('\n'), results: messages.slice(at + 1).flatMap(resultsOf) };
}

const numbers = (from: number, to: number) => Array.from({ length: to - from + 1 }, (_, i) => from + i).join(' ');

/** What a good model says to the questions of `cases.ts`. */
function reply(request: RecordedRequest): ScriptedReply {
  const { system, question, before, results } = readTalk(request);
  const { body } = request;
  const wantsObject = Boolean(body.response_format ?? body.text?.format?.schema ?? body.output_config?.format ?? body.generationConfig?.responseJsonSchema
    ?? body.generationConfig?.responseSchema) || /JSON matching this schema/i.test(system);
  const offers = (name: string) => request.toolNames.find((tool) => tool.includes(name));
  const cities = ['Paris', 'Oslo'].filter((city) => question.includes(city));

  if (offers('get_temperature') && !results.length) return { tools: cities.map((city) => ({ name: 'get_temperature', args: { city } })) };
  if (offers('list_orders') && !results.length) return { tools: [{ name: 'list_orders', args: {} }] };
  if (offers('transfer_to_booking') && !results.length) return { tools: [{ name: offers('transfer_to_booking')!, args: {} }] };
  if (results.length) {
    const all = results.join('\n');
    const degrees = [...all.matchAll(/(\d+) degrees/g)].map(([, value]) => Number(value));
    if (wantsObject) return { text: JSON.stringify({ city: cities[0], degrees: degrees[0] }) };
    if (/warmer/.test(question)) return { text: `${degrees[0] - degrees[1]} degrees` };
    if (degrees.length) return { text: `It is ${degrees.join(' and ')} degrees.` };
    return { text: /order 150[^\n]*?([A-Z]+-\d+)/i.exec(all)?.[1] ?? /[A-Z]{2}-\d{3}/.exec(all)?.[0] ?? 'I do not know.' };
  }
  if (wantsObject) return { text: '{"name":"Ada Lovelace","age":36}' };
  if (/picture/.test(question)) {
    return { text: /iVBORw0KGgo/.test(request.rawBody) ? 'Red.' : 'I see no picture.' };
  }
  const last = /numbers from 1 to (\d+)/.exec(question)?.[1];
  if (last) return { text: numbers(1, Number(last)), gapMs: Number(last) > 100 ? 5 : 0 };
  const exactly = /exactly this line[^\n]*\n(.+)/.exec(question)?.[1];
  if (exactly) return { chunks: [...exactly] };
  if (/my name\?/.test(question)) return { text: /My name is (\w+)/.exec(before)?.[1] ?? 'I do not know.' };
  if (/2\s?\+\s?2/.test(question)) return { text: '4' };
  if (/days .* week/.test(question)) return { text: '7' };
  if (/Multiply/.test(question)) return { text: String(Number(/\b7\b/.exec(question)?.[0]) * 6) };
  if (/office dog/.test(question)) return { text: /called (\w+)/.exec(`${system}${question}`)?.[1] ?? 'I do not know.' };
  if (/booking code/.test(question)) return { text: /[A-Z]{2}-\d{3}/.exec(system)?.[0] ?? 'I do not know.' };
  return { text: 'OK' };
}

const limitOf = ({ body }: RecordedRequest): number =>
  body.max_completion_tokens ?? body.max_output_tokens ?? body.max_tokens ?? body.generationConfig?.maxOutputTokens;

/** The servers, and a `fetch` that sends what is meant for a provider to them. */
export async function startStandIn(send: typeof fetch) {
  let bill = 0;
  const server = await startModelServer((request) => {
    const no = refused(request);
    if (no) return no;
    let answer = reply(request);
    // Four letters to a token, and some thoughts.
    const thoughts = limitOf(request) > 100 ? 50 : 0;
    const tokens = (text = '') => Math.ceil(text.length / 4) + thoughts;
    if (answer.text && tokens(answer.text) > limitOf(request)) {
      answer = { ...answer, text: answer.text.slice(0, (limitOf(request) - thoughts) * 4), finish: 'length' };
    }
    const said = answer.text ?? (answer.tools ? JSON.stringify(answer.tools) : [...(answer.chunks as string[])].join(''));
    const usage = { prompt: Math.ceil(request.rawBody.length / 4), completion: Math.min(tokens(said), limitOf(request)) };
    const { price } = PROVIDERS[providerOf(request)];
    // A cancelled answer is billed too.
    bill += (usage.prompt * price.input + usage.completion * price.output) / 1e6;
    return { ...answer, usage };
  });
  const toServer: typeof fetch = (input, init) => {
    const { pathname, search } = new URL(String(input));
    return send(`${server.origin}${pathname}${search}`, init);
  };
  return { fetch: toServer, bill: () => bill, server, close: () => server.close() };
}
