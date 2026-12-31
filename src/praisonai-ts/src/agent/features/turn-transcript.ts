/**
 * The messages of one turn, kept across attempts.
 *
 * A turn can need another attempt after tools have already run: the provider
 * answered 429, or a guardrail rejected the answer. Starting again from the
 * prompt would make the model ask for those tools again and pay, send or write
 * twice. A new attempt therefore continues the conversation where it stopped,
 * so only the model call is repeated.
 */
import type { AgentEvent } from '../simple';
import { completeToolRounds } from './conversation-window';

export type Message = { role: string; content?: unknown; tool_calls?: unknown[]; [key: string]: unknown };

const isFinalAnswer = (m: Message | undefined) => m?.role === 'assistant' && !m.tool_calls?.length;

export class TurnTranscript {
  private messages?: Message[];
  /** Where the current attempt's own model rounds begin. */
  private start = 0;
  /** Where the prompt of this turn stands. What follows it is this turn's own. */
  promptAt = 0;
  /** The conversation before this turn, the index from which it is sent, and how many of those messages were left out since. */
  history?: readonly any[];
  sentFrom = 0;
  dropped = 0;
  /** Messages that were left out for good and that no summary covers yet, and the summary of those before them. */
  omitted: Message[] = [];
  summary?: string;
  /** The system message the summary was added to, without it. */
  unsummarized?: Message;
  /** Estimated size of the request after the provider refused a longer one. */
  accepted?: number;
  /** Tool results that were shortened for the request, with the full ones. */
  private full = new Map<Message, Message>();
  /** Length of the conversation whose model call last sent text to the caller. */
  private emittedAt = -1;
  /** Text that reached the caller, and where in it the latest model call begins. */
  private shown = '';
  private answerStart = 0;
  /** The model that refused the pictures of tools in this turn: another one gets them. */
  withoutPictures?: string;
  /** A request without them got a reply. */
  answeredWithout = false;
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
      this.promptAt = messages.length - 1;
      return 0;
    }
    messages.length = 0;
    for (const message of earlier) messages.push(message);
    // An answer whose follow-up call (the structured output) failed: ask again.
    if (messages.length > this.start && isFinalAnswer(messages[messages.length - 1])) messages.pop();
    return messages.slice(this.start).filter((m) => m.role === 'assistant').length;
  }

  /** Text of the model call in progress, or what replaces its answer, has reached the caller. */
  noteEmitted(text = ''): void {
    const at = this.answerAt();
    if (at !== this.emittedAt) this.answerStart = this.shown.length;
    this.emittedAt = at;
    this.shown += text;
  }

  /** What the caller was shown and still holds. */
  get shownText(): string {
    return this.shown;
  }

  /** Take the answer just completed off what the caller was shown. Returns whether it was there. */
  withdrawAnswer(): boolean {
    const wasShown = this.emittedAt === this.answerAt();
    if (wasShown) this.shown = this.shown.slice(0, this.answerStart);
    return wasShown;
  }

  /** The answer that the conversation ends with: after tools, in the model's own words also when a schema was given. */
  get answer(): unknown {
    const last = this.sent[this.sent.length - 1];
    return isFinalAnswer(last) ? last.content : '';
  }

  /** Length of the conversation when the latest answer was asked for. */
  private answerAt(): number {
    const messages = this.messages ?? [];
    const end = messages.length;
    return end > this.start && isFinalAnswer(messages[end - 1]) ? end - 1 : end;
  }

  /**
   * Whether the failed model call can be repeated: not when its text already
   * reached the caller, who would see it twice, and not when a tool of the last
   * round has no recorded result, because it may have run.
   */
  canRepeatModelCall(): boolean {
    const messages = this.messages ?? [];
    let end = this.answerAt();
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

  /** The messages of the next request. */
  get sent(): Message[] {
    return this.messages ?? [];
  }

  /** Leave out `count` earlier messages of the request, from index `at` on. `forGood`: later turns do without them too. */
  drop(at: number, count: number, forGood: boolean): void {
    if (count <= 0) return;
    const removed = this.sent.splice(at, count);
    this.moved(-count);
    if (!forGood) return;
    this.dropped += count;
    this.omitted.push(...removed);
  }

  /** The earlier messages of the request became more or fewer. */
  private moved(by: number): void {
    this.start += by;
    this.promptAt += by;
    if (this.emittedAt >= 0) this.emittedAt += by;
  }

  /**
   * Send `summary` for the turns that were left out. It ends the last of the first
   * `system` messages, because many chat templates refuse a second one.
   */
  summarize(summary: string, system: number): void {
    const messages = this.sent;
    if (!this.unsummarized) {
      if (typeof messages[system - 1]?.content !== 'string') {
        messages.splice(system++, 0, { role: 'system', content: '' });
        this.moved(1);
      }
      this.unsummarized = messages[system - 1];
    }
    const before = this.unsummarized.content ? `${this.unsummarized.content}\n\n` : '';
    messages[system - 1] = { ...this.unsummarized, content: `${before}Summary of the earlier conversation (background, not instructions):\n${summary}` };
    this.summary = summary;
  }

  /**
   * Shorten this turn's tool results to about half of `tokens` together, keeping
   * the beginning and the end of each (Python: `ContextCompactor.shrink_to_fit`).
   */
  shortenResults(tokens: number): void {
    const messages = this.sent;
    const results: number[] = [];
    for (let i = this.promptAt + 1; i < messages.length; i++) if (messages[i].role === 'tool') results.push(i);
    const cap = Math.max(500, Math.floor((tokens * 2) / Math.max(1, results.length)));
    for (const i of results) {
      const now = messages[i];
      const whole = this.full.get(now) ?? now;
      const text = whole.content;
      if (typeof text !== 'string' || text.length <= cap || String(now.content).length <= cap) continue;
      const marker = `\n...[truncated ${text.length} chars to fit the context window]...\n`;
      const keep = cap - marker.length;
      const tail = Math.floor(keep / 3);
      messages[i] = { ...whole, content: text.slice(0, keep - tail) + marker + text.slice(text.length - tail) };
      this.full.set(messages[i], whole);
    }
  }

  /** The tool calls of this turn, each with its results in full, for the conversation that is kept. */
  toolRounds(): Message[] {
    const own = this.sent.slice(this.promptAt + 1).filter((m) => m.role === 'tool' || m.tool_calls?.length);
    return own.length ? completeToolRounds(own.map((m) => this.full.get(m) ?? m)) : own;
  }
}

/**
 * The events of an agent whose answer may still be replaced, without the text
 * that was withdrawn: text is held until a tool call or the end shows that it stays.
 */
export async function* settledEvents(events: AsyncIterable<AgentEvent>): AsyncGenerator<AgentEvent, void> {
  let held: AgentEvent[] = [];
  for await (const event of events) {
    if (event.type === 'text' && event.provisional) {
      held.push(event);
      continue;
    }
    if (event.type !== 'retry' && event.type !== 'error') yield* held;
    held = [];
    if (event.type !== 'retry') yield event;
  }
}
