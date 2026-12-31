/**
 * UIMessage - AI SDK v6 Compatible UI Message Types
 * 
 * Provides types and utilities for working with UI messages in chat applications.
 * Compatible with AI SDK v6's UIMessage format for seamless integration.
 */

import { redactError } from '../observability/redact';
import { randomUUID } from '../utils/uuid';
import { publicText, toolErrorText } from '../utils/web-server';
import { calledBy, TaskParts } from './task-parts';

export type { StepDataPart, TaskDataPart } from './task-parts';

// ============================================================================
// Core Types
// ============================================================================

/**
 * UI Message - The main message type for chat UIs.
 * Compatible with AI SDK v6's UIMessage format.
 */
export interface UIMessage<
  METADATA = unknown,
  DATA_PARTS extends UIDataTypes = UIDataTypes,
  TOOLS extends UITools = UITools,
> {
  /** Unique identifier for the message */
  id: string;
  /** Role of the message sender */
  role: 'system' | 'user' | 'assistant';
  /** Optional metadata */
  metadata?: METADATA;
  /** Message parts for rendering */
  parts: Array<UIMessagePart<DATA_PARTS, TOOLS>>;
}

/** Data types that can be used in UI message data parts */
export type UIDataTypes = Record<string, unknown>;

/** UI Tool definition */
export type UITool = {
  input: unknown;
  output: unknown | undefined;
};

/** UI Tools map */
export type UITools = Record<string, UITool>;

/** All possible UI message part types */
export type UIMessagePart<
  DATA_TYPES extends UIDataTypes = UIDataTypes,
  TOOLS extends UITools = UITools,
> =
  | TextUIPart
  | ReasoningUIPart
  | ToolUIPart<TOOLS>
  | SourceUrlUIPart
  | SourceDocumentUIPart
  | FileUIPart
  | DataUIPart<DATA_TYPES>
  | StepStartUIPart;

// ============================================================================
// Part Types
// ============================================================================

/** Text part of a message */
export interface TextUIPart {
  type: 'text';
  text: string;
  state?: 'streaming' | 'done';
  providerMetadata?: Record<string, unknown>;
}

/** Reasoning part of a message */
export interface ReasoningUIPart {
  type: 'reasoning';
  text: string;
  state?: 'streaming' | 'done';
  providerMetadata?: Record<string, unknown>;
}

/** Tool invocation part */
export interface ToolUIPart<TOOLS extends UITools = UITools> {
  type: 'tool';
  toolInvocationId: string;
  toolName: keyof TOOLS & string;
  state: 'input-streaming' | 'input-available' | 'output-streaming' | 'output-available' | 'error';
  input?: TOOLS[keyof TOOLS]['input'];
  output?: TOOLS[keyof TOOLS]['output'];
  error?: string;
  /** Whether this tool needs approval before execution */
  needsApproval?: boolean;
  /** Approval status */
  approvalStatus?: 'pending' | 'approved' | 'denied';
}

/** Source URL part */
export interface SourceUrlUIPart {
  type: 'source-url';
  sourceId: string;
  url: string;
  title?: string;
  providerMetadata?: Record<string, unknown>;
}

/** Source document part */
export interface SourceDocumentUIPart {
  type: 'source-document';
  sourceId: string;
  mediaType: string;
  title?: string;
  providerMetadata?: Record<string, unknown>;
}

/** File part */
export interface FileUIPart {
  type: 'file';
  mediaType: string;
  url?: string;
  data?: string;
  filename?: string;
}

/** Data part for custom data */
export interface DataUIPart<DATA_TYPES extends UIDataTypes = UIDataTypes> {
  type: 'data';
  dataType: keyof DATA_TYPES & string;
  data: DATA_TYPES[keyof DATA_TYPES];
}

/** Step start marker */
export interface StepStartUIPart {
  type: 'step-start';
  stepNumber: number;
}

// ============================================================================
// Model Message Types (for conversion)
// ============================================================================

export interface ModelMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string | ModelMessageContent[];
  name?: string;
  toolCallId?: string;
  toolCalls?: ToolCall[];
}

export type ModelMessageContent =
  | { type: 'text'; text: string }
  | { type: 'image'; image: string | Uint8Array; mimeType?: string }
  | { type: 'file'; data: string | Uint8Array; mimeType: string }
  | { type: 'tool-call'; toolCallId: string; toolName: string; args: unknown }
  | { type: 'tool-result'; toolCallId: string; toolName: string; result: unknown; isError?: boolean };

export interface ToolCall {
  id: string;
  type: 'function';
  function: {
    name: string;
    arguments: string;
  };
}

// ============================================================================
// Conversion Functions
// ============================================================================

/**
 * Convert UI messages to model messages for AI SDK functions.
 * 
 * @example
 * ```typescript
 * const modelMessages = await convertToModelMessages(uiMessages);
 * const result = await generateText({ model, messages: modelMessages });
 * ```
 */
export async function convertToModelMessages(
  messages: Array<Omit<UIMessage, 'id'>>,
  options?: {
    tools?: Record<string, unknown>;
    ignoreIncompleteToolCalls?: boolean;
  }
): Promise<ModelMessage[]> {
  const modelMessages: ModelMessage[] = [];

  for (const message of messages) {
    switch (message.role) {
      case 'system': {
        const textParts = message.parts.filter(
          (part): part is TextUIPart => part.type === 'text'
        );
        if (textParts.length > 0) {
          modelMessages.push({
            role: 'system',
            content: textParts.map(p => p.text).join(''),
          });
        }
        break;
      }

      case 'user': {
        const content: ModelMessageContent[] = [];
        for (const part of message.parts) {
          if (part.type === 'text') {
            content.push({ type: 'text', text: part.text });
          } else if (part.type === 'file') {
            content.push({
              type: 'file',
              data: part.data || '',
              mimeType: part.mediaType,
            });
          }
        }
        if (content.length > 0) {
          modelMessages.push({
            role: 'user',
            content: content.length === 1 && content[0].type === 'text'
              ? content[0].text
              : content,
          });
        }
        break;
      }

      case 'assistant': {
        const content: ModelMessageContent[] = [];
        const toolCalls: ToolCall[] = [];
        
        for (const part of message.parts) {
          if (part.type === 'text') {
            content.push({ type: 'text', text: part.text });
          } else if (part.type === 'tool') {
            // Skip incomplete tool calls if requested
            if (options?.ignoreIncompleteToolCalls &&
                (part.state === 'input-streaming' || part.state === 'input-available')) {
              continue;
            }
            
            toolCalls.push({
              id: part.toolInvocationId,
              type: 'function',
              function: {
                name: part.toolName,
                arguments: JSON.stringify(part.input || {}),
              },
            });
          }
        }

        if (content.length > 0 || toolCalls.length > 0) {
          modelMessages.push({
            role: 'assistant',
            content: content.length === 1 && content[0].type === 'text'
              ? content[0].text
              : content.length > 0 ? content : '',
            ...(toolCalls.length > 0 ? { toolCalls } : {}),
          });
        }

        // Add tool results as separate messages
        for (const part of message.parts) {
          if (part.type === 'tool' && part.state === 'output-available' && part.output !== undefined) {
            modelMessages.push({
              role: 'tool',
              content: typeof part.output === 'string' ? part.output : JSON.stringify(part.output),
              toolCallId: part.toolInvocationId,
            });
          }
        }
        break;
      }
    }
  }

  return modelMessages;
}

/**
 * Convert model messages to UI messages.
 */
export function convertToUIMessages(
  messages: ModelMessage[],
  generateId: () => string = () => randomUUID()
): UIMessage[] {
  const uiMessages: UIMessage[] = [];

  for (const message of messages) {
    const parts: UIMessagePart[] = [];

    if (typeof message.content === 'string') {
      parts.push({ type: 'text', text: message.content, state: 'done' });
    } else if (Array.isArray(message.content)) {
      for (const content of message.content) {
        if (content.type === 'text') {
          parts.push({ type: 'text', text: content.text, state: 'done' });
        }
      }
    }

    if (message.toolCalls) {
      for (const toolCall of message.toolCalls) {
        parts.push({
          type: 'tool',
          toolInvocationId: toolCall.id,
          toolName: toolCall.function.name,
          state: 'input-available',
          input: JSON.parse(toolCall.function.arguments || '{}'),
        });
      }
    }

    if (message.role !== 'tool') {
      uiMessages.push({
        id: generateId(),
        role: message.role as 'system' | 'user' | 'assistant',
        parts,
      });
    }
  }

  return uiMessages;
}

// ============================================================================
// Validation
// ============================================================================

/**
 * Validate UI messages array.
 */
export function validateUIMessages(messages: unknown[]): messages is UIMessage[] {
  if (!Array.isArray(messages)) return false;
  
  for (const msg of messages) {
    if (!msg || typeof msg !== 'object') return false;
    const m = msg as Record<string, unknown>;
    if (typeof m.id !== 'string') return false;
    if (!['system', 'user', 'assistant'].includes(m.role as string)) return false;
    if (!Array.isArray(m.parts)) return false;
  }
  
  return true;
}

/**
 * Safe validation that returns result object.
 */
export function safeValidateUIMessages(messages: unknown[]): {
  success: boolean;
  value?: UIMessage[];
  error?: string;
} {
  try {
    if (validateUIMessages(messages)) {
      return { success: true, value: messages };
    }
    return { success: false, error: 'Invalid UI messages format' };
  } catch (error) {
    return { success: false, error: String(error) };
  }
}

// ============================================================================
// Helper Functions
// ============================================================================

/**
 * Create a text UI message.
 */
export function createTextMessage(
  role: 'user' | 'assistant',
  text: string,
  id?: string
): UIMessage {
  return {
    id: id || randomUUID(),
    role,
    parts: [{ type: 'text', text, state: 'done' }],
  };
}

/**
 * Create a system message.
 */
export function createSystemMessage(text: string, id?: string): UIMessage {
  return {
    id: id || randomUUID(),
    role: 'system',
    parts: [{ type: 'text', text, state: 'done' }],
  };
}

/**
 * Check if a message has pending tool approvals.
 */
export function hasPendingApprovals(message: UIMessage): boolean {
  return message.parts.some(
    part => part.type === 'tool' && part.needsApproval && part.approvalStatus === 'pending'
  );
}

/**
 * Get tool parts that need approval.
 */
export function getToolsNeedingApproval(message: UIMessage): ToolUIPart[] {
  return message.parts.filter(
    (part): part is ToolUIPart => 
      part.type === 'tool' && part.needsApproval === true && part.approvalStatus === 'pending'
  );
}

/**
 * Create an approval response for a tool.
 */
export function createApprovalResponse(
  toolInvocationId: string,
  approved: boolean
): { toolInvocationId: string; approved: boolean } {
  return { toolInvocationId, approved };
}

// ============================================================================
// Stream Response Helpers
// ============================================================================

export interface UIMessageStreamOptions {
  /** Called when a message is created */
  onMessage?: (message: UIMessage) => void;
  /** Called when a part is added */
  onPart?: (part: UIMessagePart) => void;
  /** Called on error */
  onError?: (error: Error) => void;
  /** Called when stream completes */
  onFinish?: (messages: UIMessage[]) => void;
}

/** What the stream helpers below take. */
export type UIMessageStreamSource =
  /** `agent.stream()`, `agent.streamEvents()`, `team.streamEvents()`, `flow.streamEvents()`, or chunks already in the `useChat` format. */
  | AsyncIterable<any>
  /** The result of `streamText()`. */
  | StreamTextLike;

interface StreamTextLike {
  textStream: AsyncIterable<string>;
  toUIMessageStreamResponse?: (options?: any) => Response;
  toDataStreamResponse?: (options?: any) => Response;
  pipeUIMessageStreamToResponse?: (response: any, options?: any) => void;
  pipeDataStreamToResponse?: (response: any, options?: any) => void;
}

export interface UIMessageStreamErrorOptions {
  /**
   * The text the visitor sees when the answer fails. The default is
   * "An error occurred.", because an error message can hold private details;
   * the error itself then goes to the server's console.
   */
  onError?: (error: unknown) => string;
}

export interface UIMessageStreamTaskOptions {
  /**
   * Show which task of a team, or step of a flow, is at work, and which agent made a tool
   * call. A page gets a `data-task` part for each task, with {@link TaskDataPart} as its
   * data, or a `data-step` part with {@link StepDataPart}. They hold names and a status,
   * never what a task says. Default: false, because names of agents and tasks are often
   * internal, and every visitor can read them.
   */
  showTasks?: boolean;
}

export function defaultErrorText(error: unknown): string {
  const { code, name } = (error ?? {}) as { code?: unknown; name?: unknown };
  if (code !== 'CANCELLED' && name !== 'AbortError') console.error('Chat stream error:', redactError(error));
  return 'An error occurred.';
}

/** Turns text and `AgentEvent`s into the chunks that `useChat` of ai 5 and later reads. */
class UIMessageChunks {
  private began = false;
  private textId = 0;
  private textOpen = false;
  /** The current step has said something. */
  private answered = false;
  /** The current step has tool results, so more text belongs to the next one. */
  private toolsDone = false;
  /** Text that the agent may still withdraw: `useChat` cannot take text back. */
  private held = '';
  /** The source brings its own chunks. */
  private foreign = false;

  constructor(private readonly errorText: (error: unknown) => string, private readonly tasks?: TaskParts, private readonly messageId?: string, private readonly keepId = false) {}

  /** The chunks for one piece of the source. Anything that is not from an agent passes unchanged. */
  next(piece: any): object[] {
    const event = typeof piece === 'string' ? { type: 'text', delta: piece } : piece;
    // From a team or a flow: what each task or step writes is not the answer. That comes with `finish`.
    if ((typeof event?.taskId === 'number' || typeof event?.stepId === 'number') && !/^tool_/.test(event.type)) {
      return [...this.begin(), ...this.tasks?.next(event) ?? []];
    }
    switch (event?.type) {
      case 'text':
        if (typeof event.delta !== 'string') break;
        if (event.provisional) {
          this.held += event.delta;
          return this.begin();
        }
        return [...this.begin(), ...this.say(event.delta)];
      case 'retry':
        if (typeof event.text !== 'string') break;
        this.held = '';
        return this.begin();
      case 'partial':
        if (!('partial' in event)) break;
        // Not checked yet: the answer comes with `finish`.
        return this.begin();
      case 'tool_call':
        return [
          ...this.begin(), ...this.release(), ...this.nextStep(), ...this.closeText(),
          { type: 'tool-input-available', toolCallId: event.callId, toolName: event.name, input: event.args, ...(this.tasks && calledBy(event)) },
        ];
      case 'tool_result':
        this.toolsDone = true;
        return [event.ok
          ? { type: 'tool-output-available', toolCallId: event.callId, output: event.output }
          : { type: 'tool-output-error', toolCallId: event.callId, errorText: toolErrorText(event) }];
      case 'finish': {
        if (typeof event.text !== 'string') break;
        // A team that stopped before it had an answer.
        if (!event.text && event.result?.error) throw new Error(event.result.error);
        // The final answer takes the place of the draft that was held.
        if (event.text) this.held = '';
        const said = [...this.begin(), ...this.release()];
        // An answer that was not streamed arrives here.
        return this.answered && !this.toolsDone ? said : [...said, ...this.say(event.text)];
      }
      case 'paused':
        // A flow that waits: what it asks takes the place of the answer.
        if (typeof event.message !== 'string') break;
        return [...this.begin(), ...this.release(), ...this.say(event.message)];
      case 'error':
        if (typeof event.error !== 'object') break;
        throw event.error;
    }
    this.foreign = true;
    return [event?.type === 'start' && this.messageId && !(this.keepId && event.messageId) ? { ...event, messageId: this.messageId } : piece];
  }

  /** The closing chunks. None when the source brought its own chunks. */
  end(): object[] {
    if (!this.began) return [];
    return [...this.tasks?.end() ?? [], ...this.release(), ...this.closeText(), { type: 'finish-step' }, { type: 'finish' }];
  }

  /** The last chunks of a failed answer, or `undefined` when the source brought its own chunks. */
  fail(error: unknown): object[] | undefined {
    if (!this.began && this.foreign) return undefined;
    return [...this.tasks?.end() ?? [], { type: 'error', errorText: this.errorText(error) }];
  }

  private begin(): object[] {
    if (this.began) return [];
    this.began = true;
    return [{ type: 'start', messageId: this.messageId }, { type: 'start-step' }];
  }

  private say(delta: string): object[] {
    if (!delta) return [];
    const chunks = this.nextStep();
    if (!this.textOpen) chunks.push({ type: 'text-start', id: `text-${++this.textId}` });
    this.textOpen = this.answered = true;
    chunks.push({ type: 'text-delta', id: `text-${this.textId}`, delta });
    return chunks;
  }

  private release(): object[] {
    const text = this.held;
    this.held = '';
    return this.say(text);
  }

  private closeText(): object[] {
    if (!this.textOpen) return [];
    this.textOpen = false;
    return [{ type: 'text-end', id: `text-${this.textId}` }];
  }

  /** `useChat` looks at the last step to tell whether tool results still need an answer. */
  private nextStep(): object[] {
    if (!this.toolsDone) return [];
    this.toolsDone = this.answered = false;
    return [...this.closeText(), { type: 'finish-step' }, { type: 'start-step' }];
  }
}

const isIterable = (source: UIMessageStreamSource): source is AsyncIterable<any> => Symbol.asyncIterator in source;

/** With an id of the caller's own the answer may continue a message, whose parts stay. */
export const tasksFor = (messageId?: string): TaskParts => new TaskParts(messageId && `${randomUUID().slice(0, 8)}-`);

/** The server-sent events for `source`, and a way to stop it at once. */
function uiMessageEvents(source: UIMessageStreamSource, options?: UIMessageStreamErrorOptions & UIMessageStreamTaskOptions & { messageId?: string; keepId?: boolean }) {
  const pieces = (isIterable(source) ? source : source.textStream)[Symbol.asyncIterator]();
  let stopped = false;
  const { showTasks, messageId } = options ?? {};
  const tasks = (showTasks as unknown) instanceof TaskParts ? showTasks as unknown as TaskParts : showTasks ? tasksFor(messageId) : undefined;
  const chunks = new UIMessageChunks(options?.onError ?? defaultErrorText, tasks, messageId, options?.keepId);
  const event = (chunk: unknown) => `data: ${JSON.stringify(chunk)}\n\n`;
  async function* events(): AsyncGenerator<string, void> {
    try {
      for await (const piece of { [Symbol.asyncIterator]: () => pieces }) {
        const ready = chunks.next(piece);
        if (ready.length > 0) yield ready.map(event).join('');
      }
      yield chunks.end().map(event).join('') + 'data: [DONE]\n\n';
    } catch (error) {
      if (stopped) return;
      const failure = chunks.fail(error);
      if (!failure) throw error;
      yield `${failure.map(event).join('')}data: [DONE]\n\n`;
    }
  }
  return {
    events: events(),
    /** Asks the source itself: `return()` of `events` would wait for the next piece. */
    stop: async () => {
      stopped = true;
      await pieces.return?.();
    },
  };
}

export const UI_MESSAGE_STREAM_HEADERS = {
  'Content-Type': 'text/event-stream',
  // `no-transform` and `X-Accel-Buffering`: compression or a proxy would hold the answer back.
  'Cache-Control': 'no-cache, no-transform',
  'Connection': 'keep-alive',
  'X-Accel-Buffering': 'no',
  'x-vercel-ai-ui-message-stream': 'v1',
};

/**
 * Create a response that `useChat` (ai 5 and later) reads, from an agent's
 * stream or from the result of `streamText()`.
 *
 * `agent.streamEvents()` also shows tool calls and their results;
 * `agent.stream()` only text. `team.streamEvents()` shows the tool calls of every
 * member, then the answer of the team, and with `showTasks: true` which task is at work.
 * Chunks that are already in the `useChat` format are sent as they are.
 * 
 * @example
 * ```typescript
 * // In app/api/chat/route.ts
 * export async function POST(req: Request) {
 *   const { prompt } = await req.json();
 *   const agent = new Agent({ instructions: 'You are helpful' });
 *   return toUIMessageStreamResponse(agent.streamEvents(prompt, { signal: req.signal }));
 * }
 * ```
 */
export function toUIMessageStreamResponse(
  stream: UIMessageStreamSource,
  options?: UIMessageStreamErrorOptions & UIMessageStreamTaskOptions & {
    /** Id of the message that the page gets. Without it the page makes one up. */
    messageId?: string;
    headers?: Record<string, string>;
    status?: number;
  }
): Response {
  if (!isIterable(stream)) {
    // ai knows its own stream best. With ai 4 this is what the `useChat` of ai 4 reads.
    const respond = stream.toUIMessageStreamResponse ?? stream.toDataStreamResponse;
    const { messageId } = options ?? {};
    // How ai is told the id.
    const named = messageId && { originalMessages: [], generateMessageId: () => messageId };
    if (respond) return respond.call(stream, { ...named, ...options, headers: { ...options?.headers } });
  }
  const encoder = new TextEncoder();
  const { events, stop } = uiMessageEvents(stream, options);

  const readable = new ReadableStream({
    async pull(controller) {
      try {
        const { done, value } = await events.next();
        if (done) controller.close();
        else controller.enqueue(encoder.encode(value));
      } catch (error) {
        controller.error(error);
      }
    },
    cancel: stop,
  });

  return new Response(readable, {
    status: options?.status || 200,
    headers: { ...UI_MESSAGE_STREAM_HEADERS, ...options?.headers },
  });
}

/**
 * Send the same stream as {@link toUIMessageStreamResponse} to a Node.js response
 * (Express, Fastify, Next.js pages).
 */
export function pipeUIMessageStreamToResponse(
  stream: UIMessageStreamSource,
  response: { write: (chunk: string) => void; end: () => void },
  options?: UIMessageStreamErrorOptions & UIMessageStreamTaskOptions
): void {
  if (!isIterable(stream)) {
    const pipe = stream.pipeUIMessageStreamToResponse ?? stream.pipeDataStreamToResponse;
    if (pipe) return pipe.call(stream, response, { ...options });
  }
  const { events, stop } = uiMessageEvents(stream, options);
  const res = response as Partial<import('http').ServerResponse>;
  let gone = false;
  res.on?.('close', () => {
    gone = true;
    stop().catch(() => {});
  });
  if (res.setHeader && !res.headersSent) {
    for (const [name, value] of Object.entries(UI_MESSAGE_STREAM_HEADERS)) {
      if (!res.hasHeader?.(name)) res.setHeader(name, value);
    }
  }
  void (async () => {
    try {
      for await (const event of events) {
        if (gone) return;
        response.write(event);
      }
      response.end();
    } catch (error) {
      if (gone) return;
      try {
        response.write(`data: ${JSON.stringify({ error: publicText(error, String(error)) })}\n\n`);
      } finally {
        response.end();
      }
    }
  })().catch((error) => {
    console.error('The answer could not be sent:', redactError(error));
    // The visitor must not wait for the rest.
    if (!res.writableEnded) res.destroy?.();
  });
}
