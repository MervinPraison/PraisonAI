/**
 * What a model thought before each of its messages, to send it back with them.
 * DeepSeek and Kimi refuse the next request of a chat with tools without it.
 */

interface Said { role?: string; content?: unknown; tool_calls?: ReadonlyArray<{ id?: string }> | null; reasoning_content?: unknown }

/** Messages of one client that are remembered; the oldest go first. */
const LIMIT = 200;

export class KeptReasoning {
  private readonly thoughts = new Map<string, string>();

  keep(said: Said, reasoning: unknown): void {
    const key = keyOf(said);
    if (!key || typeof reasoning !== 'string' || !reasoning) return;
    this.thoughts.set(key, reasoning);
    if (this.thoughts.size > LIMIT) this.thoughts.delete(this.thoughts.keys().next().value!);
  }

  of(said: Said): string | undefined {
    return this.thoughts.get(keyOf(said));
  }

  /** `messages` with `reasoning_content`; an empty one where it is not known and `always` is set. */
  addTo<M extends Said>(messages: M[], always: boolean): M[] {
    if (!always && this.thoughts.size === 0) return messages;
    return messages.map((message) => message.role === 'assistant' && message.reasoning_content === undefined
      ? { ...message, reasoning_content: this.of(message) ?? '' } : message);
  }
}

function keyOf({ tool_calls: calls, content }: Said): string {
  return calls?.[0]?.id || (typeof content === 'string' ? content : '');
}
