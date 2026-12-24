/**
 * The messages of one turn, kept across attempts.
 *
 * A turn can need another attempt after tools have already run: the provider
 * answered 429, or a guardrail rejected the answer. Starting again from the
 * prompt would make the model ask for those tools again and pay, send or write
 * twice. A new attempt therefore continues the conversation where it stopped,
 * so only the model call is repeated.
 */
type Message = { role: string; content?: unknown; tool_calls?: unknown[]; [key: string]: unknown };

const isFinalAnswer = (m: Message | undefined) => m?.role === 'assistant' && !m.tool_calls?.length;

export class TurnTranscript {
  private messages?: Message[];
  /** Where the current attempt's own model rounds begin. */
  private start = 0;
  /** Length of the conversation whose model call last sent text to the caller. */
  private emittedAt = -1;
  /** True once a rejected answer and its reason are part of the conversation. */
  corrected = false;

  /**
   * Begin an attempt with freshly built request messages. On a later attempt
   * they are replaced, in place, by the conversation so far. Returns how many
   * model rounds are already done, so they still count toward `maxIterations`.
   */
  begin(messages: Message[]): number {
    const earlier = this.messages;
    this.messages = messages;
    if (!earlier) {
      this.start = messages.length;
      return 0;
    }
    messages.length = 0;
    for (const message of earlier) messages.push(message);
    // An answer whose follow-up call (the structured output) failed: ask again.
    if (messages.length > this.start && isFinalAnswer(messages[messages.length - 1])) messages.pop();
    return messages.slice(this.start).filter((m) => m.role === 'assistant').length;
  }

  /** Text of the model call in progress has reached the caller. */
  noteEmitted(): void {
    this.emittedAt = this.messages?.length ?? 0;
  }

  /**
   * Whether the failed model call can be repeated: not when its text already
   * reached the caller, who would see it twice, and not when a tool of the last
   * round has no recorded result, because it may have run.
   */
  canRepeatModelCall(): boolean {
    const messages = this.messages ?? [];
    let end = messages.length;
    if (end > this.start && isFinalAnswer(messages[end - 1])) end--;
    if (this.emittedAt === end) return false;
    let results = 0;
    while (end > 0 && messages[end - 1].role === 'tool') { results++; end--; }
    const asked = messages[end - 1];
    return end <= this.start || asked?.role !== 'assistant' || (asked.tool_calls?.length ?? 0) <= results;
  }

  /** Add a rejected answer and the reason, for the next attempt to correct. */
  reject(answer: string, reason: string): void {
    const messages = (this.messages ??= []);
    if (messages.length > this.start && isFinalAnswer(messages[messages.length - 1])) messages.pop();
    // Some providers refuse an empty assistant message.
    if (answer) messages.push({ role: 'assistant', content: answer });
    messages.push({
      role: 'user',
      content: `Your previous answer was rejected: ${reason}\nCorrect it and answer again.`,
    });
    this.start = messages.length;
    this.corrected = true;
  }
}
