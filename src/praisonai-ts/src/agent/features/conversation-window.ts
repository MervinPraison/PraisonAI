/**
 * How much of a conversation goes into a request.
 *
 * The agent keeps every message. What is sent is bounded by the `context` option,
 * and by the size the provider accepted after it refused a request as too long.
 * Whole turns are left out, oldest first, so a tool call and its result are never
 * parted. With the strategy "summarize" the model's summary of them is sent
 * instead (`conversation-summary.ts`). An agent without `context` that never met
 * a limit does none of this.
 */
import type { ContextManager } from '../../context/manager';
import type { DbAdapter, DbMessage } from '../../db/types';
import type { AskForSummary } from './conversation-summary';
import type { Message, TurnTranscript } from './turn-transcript';

// ------------------------------------------------------------- earlier messages

/** An answer without any text is not sent: Anthropic refuses the whole request over one. */
function isSent(msg: any): boolean {
  if (!msg.role) return false;
  if (msg.tool_calls) return true;
  if (msg.content == null) return false;
  if (msg.role !== 'assistant' || typeof msg.content !== 'string') return true;
  // Nearly every answer begins with a visible character, which saves a long conversation the search.
  return msg.content.charCodeAt(0) > 32 && msg.content.charCodeAt(0) < 127 || /\S/.test(msg.content);
}

/** How many system messages a conversation begins with. They are always sent. */
function leadingSystem(messages: readonly { role?: unknown }[]): number {
  let count = 0;
  while (messages[count]?.role === 'system') count++;
  return count;
}

/**
 * Earlier messages as they are sent again, from index `from` on. Tool context is
 * kept: `tool_calls` (their message may have no content), the `tool_call_id` of
 * each result, and its `name`, which the AI SDK path needs.
 */
export function replayedMessages(history: readonly any[], from = 0): any[] {
  const replayed: any[] = [];
  const lead = leadingSystem(history);
  for (let i = 0; i < history.length; i++) {
    if (i === lead && i < from) i = from;
    if (i >= history.length) break;
    const msg = history[i];
    if (!isSent(msg)) continue;
    const replay: any = { role: msg.role, content: msg.content };
    if (msg.tool_calls) replay.tool_calls = msg.tool_calls;
    if (msg.tool_call_id) replay.tool_call_id = msg.tool_call_id;
    if (msg.name) replay.name = msg.name;
    replayed.push(replay);
  }
  return replayed;
}

/**
 * `messages` without tool calls that lack a result right after them, and without
 * results that lack their call. Providers refuse a request that has either.
 */
export function completeToolRounds(messages: readonly any[]): any[] {
  const kept: any[] = [];
  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i];
    if (msg.role === 'tool') continue;
    if (!msg.tool_calls?.length) {
      kept.push(msg);
      continue;
    }
    let end = i + 1;
    while (messages[end]?.role === 'tool') end++;
    const results = messages.slice(i + 1, end);
    const ids = new Set(msg.tool_calls.map((call: any) => call?.function?.name && call.id));
    if ([...ids].every((id) => id && results.some((result) => result.tool_call_id === id))) {
      kept.push(msg, ...results.filter((result) => ids.has(result.tool_call_id)));
    } else if (typeof msg.content === 'string' && msg.content.trim()) {
      kept.push({ role: msg.role, content: msg.content });
    }
    i = end - 1;
  }
  return kept;
}

/**
 * Without the turn of a `durable` run that was cut off while its rows were saved: it is saved
 * whole when the run is resumed. Of rows with one id, which not every store replaces, the last counts.
 */
function wholeRuns(rows: readonly DbMessage[]): readonly DbMessage[] {
  // The ids are those of `DurableRun.rowId`.
  const runOf = ({ id }: DbMessage) => /^(durable:.+):(\d+|answer)$/.exec(String(id))?.[1];
  if (!rows.some(runOf)) return rows;
  const byId = new Map(rows.map((row) => [row.id, row]));
  return rows.filter((row) => {
    const run = runOf(row);
    return !run || (byId.get(row.id) === row && byId.has(`${run}:answer`));
  });
}

/**
 * `metadata` of the rows of a turn that ran in a branch or an item of a workflow.
 * They are kept as a record: the agent's own chat never had them.
 */
export const BRANCH_ROW = { branch: true };

/**
 * The last `limit` rows of the agent's own chat; what 0 means is up to the store. A store counts
 * branch rows as well, so it is asked for more until there are enough, or no more.
 */
export async function readOwnChat(
  db: Pick<DbAdapter, 'getMessages'>, sessionId: string, limit: number,
): Promise<{ rows: DbMessage[]; limited: boolean }> {
  for (let asked = limit; ; asked *= 2) {
    const all = await db.getMessages(sessionId, asked);
    const own = all.filter((row) => row.metadata?.branch !== true);
    if (own.length === all.length || !(limit > 0)) return { rows: own, limited: limit > 0 && all.length >= asked };
    if (own.length >= limit) return { rows: own.slice(own.length - limit), limited: true };
    if (all.length < asked) return { rows: own, limited: false };
  }
}

/**
 * Saved rows as conversation messages. Rows of 1.11.0 and earlier hold text only.
 * A limited read can begin, and a store without tool columns always ends, in half
 * a tool round, which is left out. With `limited`, so is the half turn at the start:
 * Gemini refuses a conversation that begins with a tool call.
 */
export function restoredMessages(rows: readonly DbMessage[], limited = false): any[] {
  const answerFirst = limited && (rows[0]?.role === 'assistant' || rows[0]?.role === 'tool');
  if (answerFirst) rows = rows.slice(Math.max(0, rows.findIndex((row) => row.role === 'user')));
  return completeToolRounds(wholeRuns(rows).map((row) => ({
    role: row.role,
    content: row.content,
    ...(Array.isArray(row.toolCalls) && row.toolCalls.length ? { tool_calls: row.toolCalls } : {}),
    ...(row.toolCallId ? { tool_call_id: row.toolCallId } : {}),
    ...(row.name ? { name: row.name } : {}),
  })));
}

// ----------------------------------------------------------------------- tokens

/** Python `context/tokens.py`: about four characters a token, and 1.3 tokens for a character outside ASCII. */
const DENSE = 1.3;

const NOT_ASCII = /[^\x00-\x7f]/;

export function textTokens(text: string, charsPerToken: number): number {
  if (!NOT_ASCII.test(text)) return text.length / charsPerToken;
  let dense = 0;
  for (let i = 0; i < text.length; i++) if (text.charCodeAt(i) > 127) dense++;
  return (text.length - dense) / charsPerToken + dense * DENSE;
}

/** Adds up `measure` over all text of a message. */
function measureMessage(msg: Message, measure: (text: string) => number): number {
  let total = 4;
  if (typeof msg.content === 'string') total += measure(msg.content);
  else if (Array.isArray(msg.content)) {
    // An image counts as Python counts one of unknown size, not by its encoded length.
    for (const part of msg.content) total += typeof part?.text === 'string' ? measure(part.text) : 85;
  }
  for (const call of (msg.tool_calls ?? []) as any[]) {
    total += measure(String(call?.function?.name ?? '')) + measure(String(call?.function?.arguments ?? ''));
  }
  return total;
}

const sum = (sizes: readonly number[], from = 0, to = sizes.length): number => {
  let total = 0;
  for (let i = from; i < to; i++) total += sizes[i];
  return total;
};

// ----------------------------------------------------------------------- window

/** Loaded with the first summary, and kept. */
let writer: typeof import('./conversation-summary') | undefined;

/** Python `max_summary_tokens`, or less in a small window. */
const summaryTokens = (usable: number): number => Math.min(500, Math.floor(usable / 8));

/** Python `_CONTEXT_OVERFLOW_SHRINK_STEPS`. */
const MAX_SHRINKS = 3;

/** Python `context/budgeter.py` `output_reserve`. */
const OUTPUT_RESERVE = 8000;

/** Whether the provider refused a request because it was too long (Python: `error_classifier.py`). */
export function isContextOverflow(error: any): boolean {
  for (let at = error, depth = 0; at && typeof at === 'object' && depth < 4; at = at.cause, depth++) {
    if (at.name === 'ModelAnswerError' || at.name === 'AbortError') return false;
    const status = at.status ?? at.statusCode;
    if (status === 413 || at.code === 'context_length_exceeded') return true;
    if (status !== undefined && status !== 400) return false;
    if (/context.?length|maximum.?context|context.?window|token.?limit|(input|sequence|prompt)( is)?.?too.?long|input token count/i.test(String(at.message ?? ''))) {
      return true;
    }
  }
  return false;
}

/** Give a manager made without `maxTokens` the context window of the model, or the smallest one of several (Python: `get_model_limit`). */
export async function followModel(manager: ContextManager | undefined, ...models: string[]): Promise<void> {
  if (!manager?.followsModel) return;
  const { getModelLimit } = await import('../../context/policy');
  manager.useModelWindow(Math.min(...models.map(getModelLimit)), OUTPUT_RESERVE);
}

export class ConversationWindow {
  /** Where the sent part of a conversation begins, and the summary of what is before it. A replaced conversation is a new array. */
  private starts = new WeakMap<readonly unknown[], { from: number; summary?: string }>();
  /** Estimated size of the request the provider took after it refused a longer one. */
  private ceiling?: number;
  private toolSizes = new WeakMap<object, number>();

  /** Send the conversation from where earlier turns did, with their summary of what is before it. */
  resume(transcript: TurnTranscript): void {
    const earlier = this.starts.get(transcript.history ?? []);
    transcript.sentFrom = earlier?.from ?? 0;
    transcript.summary = earlier?.summary;
  }

  /**
   * Make the next request of a turn fit, by leaving out old turns and, when that
   * is not enough, the middle of this turn's own tool results. To keep the start
   * of the request the same for as long as possible (providers cache it), more is
   * left out at once than has to be, and then nothing for some turns.
   */
  fit(transcript: TurnTranscript, manager: ContextManager | undefined, tools: readonly any[] | undefined): void {
    if (!manager && this.ceiling === undefined) return;
    const limits = manager?.requestLimits();
    const charsPerToken = limits?.charsPerToken ?? 4;
    const messages = transcript.sent;
    if (transcript.summary && !transcript.unsummarized) transcript.summarize(transcript.summary, leadingSystem(messages));
    const schemas = this.toolTokens(tools, charsPerToken);
    const usable = Math.min(limits?.usable ?? Infinity, (this.ceiling ?? Infinity) + schemas);
    const trigger = Math.min((limits?.trigger ?? 1) * (limits?.usable ?? Infinity), usable);

    // The most the messages can be, then counted one by one for as long as that is too much.
    const most = Math.max(DENSE, 1 / charsPerToken);
    const atMost = (text: string) => text.length * most;
    const counted = (text: string) => textTokens(text, charsPerToken);
    let bound = schemas;
    for (const msg of messages) bound += measureMessage(msg, atMost);
    const sizes: number[] = [];
    for (const msg of messages) {
      if (bound < trigger) return;
      const size = measureMessage(msg, counted);
      bound += size - measureMessage(msg, atMost);
      sizes.push(size);
    }
    if (bound < trigger) return;

    const first = leadingSystem(messages);
    const fixed = schemas + sum(sizes, 0, first);

    const room = Math.max(0, usable - fixed);
    let target = Math.min((limits?.target ?? 0.75) * usable, room * 0.75);
    if (limits?.summarize && !transcript.summary) target = Math.max(0, target - summaryTokens(usable));
    if (limits?.toolsFirst) dropToolRounds(transcript, sizes, first, target, limits.keepRecent);
    dropTurns(transcript, sizes, first, target, limits?.keepRecent ?? 0);
    if (sum(sizes, first) > room) dropTurns(transcript, sizes, first, room, 0);
    if (sum(sizes, first) > room) transcript.shortenResults(room);
  }

  /**
   * With the strategy "summarize": have the model add the turns that were just
   * left out to the summary, and send that. Later turns go on with it, also when
   * this one fails. Without a summary the turns stay left out.
   */
  summarize(transcript: TurnTranscript, manager: ContextManager | undefined, ask: AskForSummary, signal?: AbortSignal): Promise<void> | undefined {
    const limits = transcript.omitted.length ? manager?.requestLimits() : undefined;
    if (!limits?.summarize) return undefined;
    const usable = Math.min(limits.usable, this.ceiling ?? Infinity, transcript.accepted ?? Infinity);
    const { charsPerToken } = limits;
    return (async () => {
      writer ??= await import('./conversation-summary');
      const omitted = transcript.omitted.splice(0);
      const summary = await writer.writeSummary(omitted, transcript.summary, {
        room: usable, length: summaryTokens(usable), tokens: (text) => textTokens(text, charsPerToken),
      }, ask, signal);
      if (summary === undefined) return;
      if (transcript.accepted !== undefined) {
        transcript.accepted += textTokens(summary, charsPerToken) - textTokens(transcript.summary ?? '', charsPerToken);
      }
      transcript.summarize(summary, leadingSystem(transcript.sent));
      this.advance(transcript);
    })();
  }

  /**
   * Run one attempt of a turn. When the provider refuses it as too long, halve the
   * conversation and try again, up to three times. A tool that ran does not run again.
   */
  static async attempt<T>(
    run: () => Promise<T>,
    transcript: TurnTranscript,
    mayRepeat: () => boolean,
    onShrink: (from: number, to: number) => unknown,
  ): Promise<T> {
    for (let step = 0; ; step++) {
      try {
        return await run();
      } catch (error) {
        if (step >= MAX_SHRINKS || !isContextOverflow(error) || !mayRepeat()) throw error;
        const [before, after] = shrink(transcript);
        if (!(after < before)) throw error;
        transcript.accepted = after;
        await onShrink(Math.round(before), Math.round(after));
      }
    }
  }

  /** The turn is kept: later turns start where this one did, and stay under the size that was accepted. */
  commit(transcript: TurnTranscript): void {
    if (transcript.accepted !== undefined) this.ceiling = Math.min(this.ceiling ?? Infinity, transcript.accepted);
    this.advance(transcript);
  }

  private advance(transcript: TurnTranscript): void {
    const history = transcript.history ?? [];
    let start = Math.max(transcript.sentFrom, leadingSystem(history));
    const kept = start;
    for (let left = transcript.dropped; left > 0 && start < history.length; start++) if (isSent(history[start])) left--;
    // Only whole turns are left out, also when tool rounds between them were left out before.
    while (start > kept && start < history.length && history[start].role !== 'user') start--;
    if (start > kept && start > (this.starts.get(history)?.from ?? 0)) this.starts.set(history, { from: start, summary: transcript.summary });
  }

  private toolTokens(tools: readonly any[] | undefined, charsPerToken: number): number {
    if (!tools?.length) return 0;
    let size = this.toolSizes.get(tools);
    if (size === undefined) this.toolSizes.set(tools, size = textTokens(JSON.stringify(tools), charsPerToken));
    return size;
  }
}

/** Leave out the oldest turns until the conversation is at most `target`, but none of the last `keepRecent` messages. */
function dropTurns(transcript: TurnTranscript, sizes: number[], first: number, target: number, keepRecent: number): void {
  const messages = transcript.sent;
  let left = sum(sizes, first);
  let cut = first;
  for (let i = first; i <= transcript.promptAt - keepRecent; i++) {
    if (messages[i].role === 'user') {
      cut = i;
      if (left <= target) break;
    }
    left -= sizes[i];
  }
  transcript.drop(first, cut - first, true);
  sizes.splice(first, cut - first);
}

/** Leave out the oldest tool rounds until the conversation is at most `target`. */
function dropToolRounds(transcript: TurnTranscript, sizes: number[], first: number, target: number, keepRecent: number): void {
  const messages = transcript.sent;
  let left = sum(sizes, first);
  for (let i = first; left > target && i < transcript.promptAt - keepRecent; i++) {
    if (!messages[i].tool_calls?.length) continue;
    let end = i + 1;
    while (messages[end].role === 'tool') end++;
    if (end > transcript.promptAt - keepRecent) break;
    left -= sum(sizes, i, end);
    transcript.drop(i, end - i, false);
    sizes.splice(i, end - i);
    i--;
  }
}

/** Python `ContextCompactor.shrink_to_fit`, at half the size. Returns the size before and after. */
function shrink(transcript: TurnTranscript): [number, number] {
  const measure = () => transcript.sent.map((msg) => measureMessage(msg, (text) => textTokens(text, 4)));
  const sizes = measure();
  const first = leadingSystem(transcript.sent);
  const before = sum(sizes);
  const target = Math.max(0, before / 2 - sum(sizes, 0, first));
  dropTurns(transcript, sizes, first, target, 0);
  if (sum(sizes, first) > target) transcript.shortenResults(target);
  return [before, sum(measure())];
}
