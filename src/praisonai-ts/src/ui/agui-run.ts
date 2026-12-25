/** One AG-UI run: from the frontend's messages to a turn of the agent, reported as AG-UI events. */
import { randomUUID } from 'crypto';
import { completeToolRounds } from '../agent/features/conversation-window';
import { isSdkAgent } from '../agent/fork';
import type { Answerer } from '../agent/served-events';
import { redactError } from '../observability/redact';
import { AgentSessions } from '../os/agent-sessions';
import { errorText, publicText } from '../utils/web-server';
import { a2uiMessagesOf, A2UI_MIME_TYPE } from './a2ui';
import { promptOf, type Part } from './parts';

/** What the frontend asks for. */
interface Turn {
  threadId: string;
  runId: string;
  text: string;
  attachments: string[];
  /** The conversation before that */
  history: any[];
}

type Event = { type: string } & Record<string, unknown>;

export class AGUIRuns {
  private readonly sessions = new AgentSessions(0);

  constructor(private readonly target: Answerer) {}

  /** Throws when the input does not say what to ask. */
  read(input: any): Turn {
    const { threadId, runId, messages } = input ?? {};
    // Reasoning, activity and system messages are the frontend's; the agent has its own instructions.
    const said = (Array.isArray(messages) ? messages : []).filter((message) => ['user', 'assistant', 'tool'].includes(message?.role));
    const last = said.pop();
    if (last?.role !== 'user') throw new Error('Send `messages` that end with a user message.');
    const prompt = promptOf(readParts(last.content), isSdkAgent(this.target));
    if (!prompt.text && prompt.attachments.length === 0) throw new Error('The last user message is empty.');
    return {
      threadId: String(threadId || randomUUID()),
      runId: String(runId || randomUUID()),
      ...prompt,
      history: completeToolRounds(said.map(historyMessage)),
    };
  }

  async *run({ threadId, runId, text, attachments, history }: Turn, signal: AbortSignal): AsyncGenerator<Event, void> {
    yield { type: 'RUN_STARTED', threadId, runId };
    /** The text message being written */
    let open: string | undefined;
    /** The assistant message that tool calls belong to, so that the frontend keeps those of one round together */
    let parent: string | undefined;
    const steps = new Map<number, string>();

    const write = function* (delta: string): Generator<Event> {
      if (!delta) return;
      if (!open) {
        parent = open = randomUUID();
        yield { type: 'TEXT_MESSAGE_START', messageId: open, role: 'assistant' };
      }
      yield { type: 'TEXT_MESSAGE_CONTENT', messageId: open, delta };
    };
    const close = function* (): Generator<Event> {
      if (open) yield { type: 'TEXT_MESSAGE_END', messageId: open };
      open = undefined;
    };

    try {
      const options = { signal, history, ...(attachments.length > 0 && { attachments }) };
      for await (const event of this.sessions.stream(this.target, text, options)) {
        switch (event.type) {
          case 'text':
            yield* write(event.delta);
            break;
          case 'tool_call': {
            yield* close();
            parent ??= randomUUID();
            const toolCallId = event.callId;
            yield { type: 'TOOL_CALL_START', toolCallId, toolCallName: event.name, parentMessageId: parent };
            yield { type: 'TOOL_CALL_ARGS', toolCallId, delta: JSON.stringify(event.args) };
            yield { type: 'TOOL_CALL_END', toolCallId };
            break;
          }
          case 'tool_result': {
            const content = event.ok ? event.output : publicText(event.output);
            yield { type: 'TOOL_CALL_RESULT', messageId: randomUUID(), toolCallId: event.callId, content, role: 'tool' };
            const messages = a2uiMessagesOf(event.output);
            if (messages) {
              const { surfaceId } = messages.find((message) => message.createSurface)?.createSurface ?? {};
              yield { type: 'CUSTOM', name: 'a2ui', value: { mime_type: A2UI_MIME_TYPE, messages, surface_id: surfaceId ?? 'main' } };
            }
            break;
          }
          case 'task_start': {
            // Two tasks may have the same name, but the names of open steps must differ.
            const stepName = [...steps.values()].includes(event.task) ? `${event.task} (${event.taskId})` : event.task;
            steps.set(event.taskId, stepName);
            yield { type: 'STEP_STARTED', stepName };
            break;
          }
          case 'task_finish':
            if (steps.has(event.taskId)) yield { type: 'STEP_FINISHED', stepName: steps.get(event.taskId) };
            steps.delete(event.taskId);
            break;
          case 'finish':
            yield* write(event.rest);
            break;
        }
      }
      yield* close();
      yield { type: 'RUN_FINISHED', threadId, runId, outcome: { type: 'success' } };
    } catch (error: any) {
      if (signal.aborted) return;
      console.error('AG-UI run failed:', redactError(error));
      yield { type: 'RUN_ERROR', message: errorText(error, 'The agent failed') };
    }
  }
}

function readParts(content: unknown): Part[] {
  if (typeof content === 'string') return [{ text: content }];
  return (Array.isArray(content) ? content : []).map((part): Part => {
    if (part?.type === 'text') return { text: String(part.text ?? '') };
    // `binary` is the form of AG-UI before 0.1.
    const { source = {}, filename } = part ?? {};
    const mediaType = source.mimeType ?? part?.mimeType ?? (part?.type === 'image' ? 'image/png' : undefined);
    const url = source.type === 'url' ? source.value : part?.url;
    const raw = source.type === 'data' ? source.value : part?.data;
    return url ? { url: String(url), mediaType, filename } : { raw: String(raw ?? ''), mediaType, filename };
  });
}

function historyMessage(message: any): object {
  const { role, content, toolCalls, toolCallId } = message;
  if (role === 'tool') return { role, content: typeof content === 'string' ? content : JSON.stringify(content ?? ''), tool_call_id: toolCallId };
  const text = typeof content === 'string' ? content : readParts(content)
    .map((part) => part.text ?? `[file${part.url ? `: ${part.url}` : ''}]`).join('\n');
  return {
    role,
    content: text,
    ...(role === 'assistant' && Array.isArray(toolCalls) && toolCalls.length > 0 && {
      tool_calls: toolCalls.map(({ id, function: call }: any) => ({
        id, type: 'function', function: { name: call?.name, arguments: call?.arguments ?? '{}' },
      })),
    }),
  };
}
