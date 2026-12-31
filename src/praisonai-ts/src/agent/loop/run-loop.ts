/**
 * The loop of a run: ask the model, run the tools it asks for, ask again, until
 * it answers. It knows neither the provider (`ModelPort`) nor the agent (it gets
 * functions), and what it leaves behind is what it returns, and `messages`.
 */
import { cancelledOr } from '../../llm/answer-outcome';
import { argumentText } from '../../llm/tool-call-collector';
import { jsonIn } from '../../schema/json-in-text';
import { randomUUID } from '../../utils/uuid';
import { answerAtLimit, roundToolChoice, wrapUpMessage, type RepeatGuard } from '../features/step-limit';
import { stopReasonFor } from '../finish-reason';
import type { StopReason } from '../simple';
import type { LoopMessage, LoopToolCall, ModelPort, ModelReply, ModelRequest } from './types';

export interface LoopInput extends Pick<ModelRequest, 'tools' | 'toolChoice' | 'schema' | 'temperature' | 'signal' | 'onToken' | 'watchObject'> {
  port: ModelPort;
  /** The model has to say something in its own words before it answers in `schema`. */
  ownWords?: boolean;
  /** What the model is asked with. In a run with tools, each reply and each tool result is added to it. */
  messages: LoopMessage[];
  /** Model calls of an earlier attempt at the same run. They count toward `maxRounds`. */
  roundsDone?: number;
  /** After this many calls with tools the model has to answer without them. */
  maxRounds: number;
  repeats: Pick<RepeatGuard, 'stopped'>;
  /** Runs the calls of one round; resolves to one tool message for each. */
  runTools(calls: LoopToolCall[]): Promise<LoopMessage[]>;
  /** Puts the results of a round into `messages`, when more goes with them than the results themselves. */
  addResults?(results: LoopMessage[]): void;
  /** Before the model is asked again: make `messages` fit. */
  afterRound?(): unknown;
  /** Gets the rest of a reply that the output token limit cut off, and puts them together. */
  rest?(cut: ModelReply, request: ModelRequest, ask: (request: ModelRequest) => Promise<ModelReply>): Promise<ModelReply>;
  /** Given when somebody wants to know every reply, not only the last one. Added to as they arrive. */
  replies?: ModelReply[];
  /** Calls at the end of `messages` that have no result yet. They run before the model is asked. */
  unanswered?: LoopToolCall[];
}

/** The answer, and how the run came to it. */
export interface LoopEnd extends Omit<ModelReply, 'toolCalls'> {
  stopReason: StopReason;
  /** The model was made to answer because it may not call more tools. `text` is '' when it had nothing to say. */
  atLimit: boolean;
}

export async function runLoop(run: LoopInput): Promise<LoopEnd> {
  const { port, messages, tools, schema, temperature, signal, onToken, watchObject } = run;

  const ask = async (request: ModelRequest): Promise<ModelReply> => {
    if (signal?.aborted) throw cancelledOr(undefined, signal);
    request.temperature = temperature;
    request.signal = signal;
    let reply: ModelReply;
    try {
      reply = await port.ask(request);
    } catch (error) {
      // The model did answer, and the run ends with it: over the budget, cut, refused or cancelled.
      const { code, partialText } = (error ?? {}) as { code?: unknown; partialText?: string };
      if (partialText || code === 'TOKEN_LIMIT' || code === 'REFUSED') run.replies?.push({ text: partialText ?? '' });
      throw error;
    }
    if (reply.toolCalls) reply.toolCalls = withOwnIds(reply.toolCalls);
    run.replies?.push(reply);
    // A model that does not look at the signal answers too late.
    if (signal?.aborted) throw cancelledOr(undefined, signal, reply.text);
    return reply;
  };

  const addResults = run.addResults ?? ((results: LoopMessage[]) => { messages.push(...results); });

  if (run.unanswered) {
    addResults(await run.runTools(run.unanswered).catch((error) => { throw cancelledOr(error, signal); }));
    await run.afterRound?.();
  }

  for (let round = (run.roundsDone ?? 0) + 1; ; round++) {
    // Set when no tool may run any more: this request asks for the answer.
    const wrapUp = tools && wrapUpMessage(round, run.maxRounds, run.repeats);
    const together = tools && schema && !run.ownWords && port.schemaWithTools?.();
    const request: ModelRequest = tools ? {
      messages: wrapUp ? [...messages, wrapUp] : messages,
      tools,
      ...(together && { schema, watchObject }),
      toolChoice: roundToolChoice(run.toolChoice, round, wrapUp),
      onToken,
      wrapUp: Boolean(wrapUp),
    } : { messages, schema, onToken, watchObject };
    let reply = await ask(request);
    // Two parts of a structured answer are seldom JSON.
    if (run.rest && reply.finishReason === 'length' && !schema) reply = await run.rest(reply, request, ask);

    const calls = tools && !wrapUp && reply.toolCalls?.length ? reply.toolCalls : undefined;
    if (tools) messages.push({ role: 'assistant', content: reply.text, tool_calls: calls });
    if (calls) {
      addResults(await run.runTools(calls).catch((error) => { throw cancelledOr(error, signal, reply.text); }));
      await run.afterRound?.();
      continue;
    }

    // Many providers refuse or ignore a schema beside tools, so it gets a request of its own. So does an answer
    // without any JSON; one that was cut or filtered would only be so again.
    const answered = !schema || !tools || (together && (/^(length|content_filter)$/.test(reply.finishReason ?? '') || jsonIn(reply.text)));
    const answer = answered ? reply : await ask({ messages, schema, watchObject });
    const { text, finishReason, fits, decoded } = answer;
    return wrapUp
      ? { ...answerAtLimit(answer, messages), atLimit: true, finishReason, fits, decoded }
      : { text, stopReason: stopReasonFor(finishReason, text), atLimit: false, finishReason, fits, decoded };
  }
}

/**
 * Some servers send calls without an id, or all with the same one: neither the model nor a listener could tell their
 * results apart. Others send the arguments as an object, where the next request has to hold text.
 */
export function withOwnIds(calls: LoopToolCall[], seen = new Set<string>()): LoopToolCall[] {
  return calls.map((call) => {
    // At most 40 characters: OpenAI refuses a longer id. A call that has its own stays the same object, which providers remember it by.
    let own = call.id && !seen.has(call.id) ? call : { ...call, id: `call_${randomUUID().replace(/-/g, '')}` };
    const { arguments: given } = own.function;
    if (typeof given !== 'string') own = { ...own, function: { ...own.function, arguments: argumentText(given) } };
    seen.add(own.id);
    return own;
  });
}
