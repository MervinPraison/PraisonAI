/**
 * What the parts of an agent run hand to each other. Types only.
 *
 * A run is one loop: ask the model, run the tools it asks for, ask again, until
 * it answers. The loop knows neither the provider (a `ModelPort` does) nor the
 * agent (it gets functions), and keeps nothing once the run is over.
 */

/** A message in the chat-completions shape that every part of the run uses. */
export type LoopMessage = { role: string; content?: unknown; tool_calls?: LoopToolCall[]; [key: string]: unknown };

export interface LoopToolCall {
  id: string;
  type?: string;
  function: { name: string; arguments: string };
  [key: string]: unknown;
}

export type LoopToolChoice = 'auto' | 'none' | 'required' | { type: 'function'; function: { name: string } };

/** One request, in words that no provider owns. */
export interface ModelRequest {
  messages: LoopMessage[];
  /** Tool definitions as the agent keeps them: `{ type: 'function', function: {...} }`. */
  tools?: any[];
  toolChoice?: LoopToolChoice;
  /** The answer has to fit this schema. Together with `tools` only where the port says so. */
  schema?: Record<string, any>;
  temperature?: number;
  signal?: AbortSignal;
  /** Given when the reply is streamed: its text, piece by piece. */
  onToken?: (token: string) => void;
  /**
   * Given when somebody wants to see the answer to a `schema` while it is written. Called once for each
   * request that can be streamed; what it gives takes the text of the answer, piece by piece.
   */
  watchObject?: () => Promise<(piece: string) => void>;
  /** No tool may run any more: the text of the reply counts, also when it asks for one. */
  wrapUp?: boolean;
  /** An empty reply is no error, but an empty text. */
  mayBeEmpty?: boolean;
}

export interface ModelReply {
  text: string;
  toolCalls?: LoopToolCall[];
  /** The provider's own word for why it stopped. */
  finishReason?: string;
  /** The provider has checked the answer against `schema` already. */
  fits?: boolean;
  /** The provider has read the answer as JSON and found a string. */
  decoded?: boolean;
}

/** One way to a model. Every request of a run goes through it. */
export interface ModelPort {
  /** Whether the model takes tools and a schema in one request. Asked before each: a tool may switch the model. */
  schemaWithTools?(): boolean;
  ask(request: ModelRequest): Promise<ModelReply>;
}

/** One model call of a run, with the tools it led to. */
export interface RunStep {
  /** Counted from 1. */
  step: number;
  text: string;
  toolCalls: RunToolCall[];
  finishReason?: string;
}

export interface RunToolCall {
  callId: string;
  name: string;
  args: Record<string, unknown>;
  ok: boolean;
  output: string;
}
