/**
 * One turn of an agent, a team or any object with `chat()`, as the servers of
 * this package (AgentOS, A2A, AG-UI) report it.
 */
import type { AgentEvent, AgentStreamOptions } from './simple';
import type { TeamEvent } from './team-run';

/** Something that answers a message. */
export interface Answerer {
  name?: string;
  chat?(message: string, ...rest: any[]): Promise<unknown>;
  start?(message: string, ...rest: any[]): Promise<unknown>;
  stream?(message: string, options?: AgentStreamOptions): AsyncIterable<string>;
  streamEvents?(message: string, options?: AgentStreamOptions): AsyncIterable<AgentEvent | TeamEvent>;
}

export type ServedEvent =
  /** A piece of the answer that is not taken back. */
  | { type: 'text'; delta: string }
  | Extract<AgentEvent, { type: 'tool_call' | 'tool_result' }>
  /** A team starts or ends a task. */
  | Extract<TeamEvent, { type: 'task_start' | 'task_finish' }>
  /** The answer is complete. `rest` is what of `text` was not sent as `text` events: all of it, or nothing. */
  | { type: 'finish'; text: string; rest: string };

const textOf = (answer: unknown): string => {
  if (Array.isArray(answer)) return textOf(answer[answer.length - 1]);
  return typeof answer === 'string' ? answer : (answer as { text?: string } | null)?.text ?? JSON.stringify(answer) ?? '';
};

/** Throws what the turn failed with. Text that a guardrail or reflection may still withdraw waits for the end. */
export async function* servedEvents(
  answerer: Answerer,
  message: string,
  options: AgentStreamOptions = {},
): AsyncGenerator<ServedEvent, void> {
  if (!answerer.streamEvents && !answerer.stream) {
    // `chat(message)` or `start(message)` is all that is known about it.
    const text = textOf(await (answerer.chat ? answerer.chat(message) : answerer.start!(message)));
    yield { type: 'finish', text, rest: text };
    return;
  }
  if (!answerer.streamEvents) {
    let text = '';
    for await (const delta of answerer.stream!(message, options)) {
      text += delta;
      yield { type: 'text', delta };
    }
    yield { type: 'finish', text, rest: '' };
    return;
  }

  let held = '';
  /** Text was sent since the last tool result, so the final answer is out. */
  let said = false;
  for await (const event of answerer.streamEvents(message, options)) {
    switch (event.type) {
      case 'text':
        // What each member of a team writes is not the answer: that comes with `finish`.
        if ('taskId' in event) break;
        if (event.provisional) held += event.delta;
        else {
          said = true;
          yield { type: 'text', delta: event.delta };
        }
        break;
      case 'retry':
        held = '';
        break;
      case 'tool_call':
        if (held) yield { type: 'text', delta: held };
        held = '';
        yield event;
        break;
      case 'tool_result':
        said = false;
        yield event;
        break;
      case 'task_start':
      case 'task_finish':
        yield event;
        break;
      case 'finish': {
        const problem = 'result' in event && !event.text ? event.result.error : undefined;
        if (problem) throw new Error(problem);
        yield { type: 'finish', text: event.text, rest: said ? '' : event.text };
        break;
      }
      case 'error':
        throw event.error;
    }
  }
}
