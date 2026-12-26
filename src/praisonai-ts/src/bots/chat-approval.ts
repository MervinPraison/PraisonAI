/**
 * Questions with buttons in a chat, the same for every platform: what the message
 * says, who may press, and what each way to end means. A platform only sends and
 * edits messages, and hands over the presses.
 *
 * A tool runs after one thing only: "Approve", pressed below the message that shows
 * all arguments, by a person who may decide, while the run still waits.
 */
import { randomBytes } from 'crypto';
import { approvalDecision, type ApprovalBackendDecision, type ApprovalBackendRequest } from '../approval/backends';
import { printable } from '../ai/tool-approval';
import { redactError } from '../observability/redact';
import { Logger } from '../utils/logger';
import { timerDelay } from '../utils/timers';
import { APPROVAL_DATA, isApprover, NOT_AUTHORIZED, NOT_OPEN } from './approvals';
import type { ChatAction, ChatBot } from './chat-bot';
import type { PlatformApiError } from './http';
import { pause } from './socket';

/** A piece of a message. Its text comes from a model, so a platform must show it as it is. */
export type Part = string | { bold: string } | { code: string } | { block: string };

export interface ApprovalButton { label: string; approve: boolean; data: string }
export interface SentQuestion { chatId: string; messageId: string }

/** Where a question goes, and who may answer it. */
export interface ApprovalPlace {
  chatId: string;
  threadId?: string;
  /** Whose message led to the question. */
  from?: string;
  mayDecide(userId: string): boolean;
  /** False once the turn that asks is over. */
  live?(): boolean;
}

export interface ApprovalPlatform {
  /** 'telegram', 'slack' or 'discord'. */
  readonly platform: string;
  /** The most characters that {@link render} may give. */
  readonly limit: number;
  render(parts: Part[]): string;
  send(parts: Part[], buttons: ApprovalButton[], place: ApprovalPlace): Promise<SentQuestion>;
  /** Replace the message, and take its buttons away. */
  edit(sent: SentQuestion, parts: Part[]): Promise<unknown>;
  /** Read presses until `signal` fires, on a connection of its own. Rejects when that cannot work. */
  read?(signal: AbortSignal, press: (action: ChatAction) => Promise<string>): Promise<void>;
}

type Ending = 'approved' | 'denied' | 'timeout' | 'cancelled' | 'failed';

interface OpenQuestion {
  request: ApprovalBackendRequest;
  place: ApprovalPlace;
  /** Everything that would run is shown. */
  complete: boolean;
  sent: Promise<SentQuestion>;
  /** Whether the run still waits for the answer. */
  live(): boolean;
  end(how: Ending, by?: ChatAction, reason?: string): void;
}

const WATCH_MS = 500;
const SEND_ATTEMPTS = 3;
const TITLES: Record<Ending, string> = {
  approved: '✅ Tool Approved', denied: '❌ Tool Denied', timeout: '⌛ Tool Timed out — not run',
  cancelled: '🚫 Tool Cancelled — not run', failed: '🚫 Tool not run',
};
const RISKS: Record<string, string> = Object.assign(Object.create(null), { critical: '🔴', high: '🟠', medium: '🟡', low: '🟢' });

export const refused = (reason: string, feedback: string | null = null, metadata: Record<string, unknown> = {}): ApprovalBackendDecision =>
  approvalDecision({ approved: false, reason, feedback, metadata });

/** The open questions of one connection to a platform. */
export class ApprovalDesk {
  private readonly open = new Map<string, OpenQuestion>();
  private reading: AbortController | undefined;
  private reader: Promise<void> = Promise.resolve();

  /** @param timeout Seconds until a question without an answer is refused. */
  constructor(private readonly platform: ApprovalPlatform, private readonly timeout: number) {}

  ask(request: ApprovalBackendRequest, place: ApprovalPlace): Promise<ApprovalBackendDecision> {
    const { platform } = this.platform;
    const id = randomBytes(16).toString('hex');
    const live = () => {
      try {
        return request.liveness?.() !== false && place.live?.() !== false;
      } catch {
        return false;
      }
    };
    if (!live()) return Promise.resolve(refused('The run was cancelled.'));
    const { parts, complete } = compose(this.platform, request, place.from, this.timeout);
    const buttons = [
      ...(complete ? [{ label: '✅ Approve', approve: true, data: `approve:${id}` }] : []),
      { label: '❌ Deny', approve: false, data: `deny:${id}` },
    ];

    return new Promise((resolve) => {
      const end: OpenQuestion['end'] = (how, by, reason) => {
        if (!this.open.delete(id)) return;
        clearTimeout(timer);
        clearInterval(watch);
        if (!this.open.size) this.reading?.abort();
        const who = by && `${by.userName ? `${line(by.userName)} ` : ''}(${line(by.userId)})`;
        const texts: Record<Ending, string> = {
          approved: `Approved via ${platform} by ${who}`, denied: `Denied via ${platform} by ${who}`,
          timeout: 'Nobody answered the request for approval in time.', cancelled: 'The run was cancelled.',
          failed: reason ?? 'The request for approval failed.',
        };
        resolve(approvalDecision({
          approved: how === 'approved', reason: texts[how], approver: by?.userId ?? null,
          // What a person decided needs no more words; the rest tells the model why there was no decision.
          feedback: by ? null : how === 'failed' ? 'The request for approval could not be asked.' : texts[how],
          metadata: { platform, ...(how === 'timeout' && { timeout: true }) },
        }));
        // The answer counts, whether or not the message can still be changed.
        void sent.then((message) => this.platform.edit(message, [
          { bold: TITLES[how] }, '\n\nTool: ', { code: short(line(request.toolName), 200) }, ...(who ? ['\nBy: ', { code: short(who, 200) }] : []),
        ])).catch((error) => Logger.debug(`${platform} approval: the message could not be changed:`, redactError(error)));
      };
      const timer = setTimeout(() => end('timeout'), timerDelay(this.timeout * 1000));
      const watch = setInterval(() => live() || end('cancelled'), WATCH_MS);
      const sent = this.send(parts, buttons, place, () => this.open.has(id));
      this.open.set(id, { request, place, complete, sent, live, end });
      this.startReading();
      sent.catch((error) => {
        if (this.open.has(id)) void Logger.warnAlways(`${platform} approval: the question could not be sent, so the tool does not run:`, redactError(error));
        end('failed', undefined, `The question could not be sent: ${(error as Error)?.message ?? error}`);
      });
    });
  }

  /** Take a pressed button. Gives what to tell the person, or undefined when the button is not of a question here. */
  async press(action: ChatAction): Promise<string | undefined> {
    const [, choice, id] = APPROVAL_DATA.exec(action.data) ?? [];
    const one = id && this.open.get(id);
    if (!one) return undefined;
    const { platform } = this.platform;
    const { authorizedReviewers: reviewers } = one.request;
    if (!one.place.mayDecide(action.userId) || (reviewers?.length && !isApprover(platform, action.userId, reviewers))) return NOT_AUTHORIZED;

    // A press can overtake the answer that says which message it was.
    const sent = await one.sent.catch(() => undefined);
    if (action.chatId !== sent?.chatId || action.messageId !== sent.messageId || this.open.get(id) !== one) return NOT_OPEN;
    if (!one.live()) {
      one.end('cancelled');
      return NOT_OPEN;
    }
    // An app can send a button that the message does not have.
    if (choice === 'approve' && !one.complete) return 'This can only be denied: the message does not show all of it.';
    one.end(choice === 'approve' ? 'approved' : 'denied', action);
    return '';
  }

  /** Send the question. Only a platform that asks to wait is asked again: it did not send anything. */
  private async send(parts: Part[], buttons: ApprovalButton[], place: ApprovalPlace, wanted: () => boolean): Promise<SentQuestion> {
    for (let attempt = 1; ; attempt++) {
      try {
        return await this.platform.send(parts, buttons, place);
      } catch (error) {
        const { status, retryAfter } = error as Partial<PlatformApiError>;
        if (status !== 429 || attempt >= SEND_ATTEMPTS) throw error;
        await pause(Math.min((retryAfter ?? 1) * 1000, this.timeout * 1000), new AbortController().signal);
        if (!wanted()) throw error;
      }
    }
  }

  /** Without a bot that reads anyway: read while a question is open, with one reader at a time. */
  private startReading(): void {
    if (!this.platform.read || (this.reading && !this.reading.signal.aborted)) return;
    const reading = new AbortController();
    this.reading = reading;
    this.reader = this.reader.then(async () => {
      if (reading.signal.aborted) return;
      await this.platform.read!(reading.signal, async (action) => (await this.press(action)) ?? (APPROVAL_DATA.test(action.data) ? NOT_OPEN : ''));
      if (!reading.signal.aborted) throw new Error('The connection ended.');
    }).catch((error) => {
      if (reading.signal.aborted) return;
      void Logger.warnAlways(`${this.platform.platform} approval: the answers cannot be read, so the tool does not run:`, redactError(error));
      for (const one of [...this.open.values()]) one.end('failed', undefined, (error as Error)?.message);
      reading.abort();
    });
  }
}

/**
 * {@link ApprovalPlatform.read} for a bot that nothing else runs: online while a
 * question is open. Messages that people write to it meanwhile are dropped.
 */
export function readWith(bot: ChatBot): NonNullable<ApprovalPlatform['read']> {
  let taken: ((action: ChatAction) => Promise<string>) | undefined;
  bot.onAction((action) => taken?.(action));
  bot.receive = () => undefined;
  return async (signal, press) => {
    taken = press;
    const stop = () => void bot.stop().catch(() => undefined);
    signal.addEventListener('abort', stop, { once: true });
    try {
      await bot.start({ server: false });
      if (!signal.aborted) await bot['finished'];
    } finally {
      signal.removeEventListener('abort', stop);
      await bot.stop();
      // Stopped while it was still connecting, it would go online afterwards.
      await bot.disconnect();
    }
  };
}

// ---- The message ------------------------------------------------------------

/**
 * The message for a platform that reads markdown. Whatever comes from a model is
 * in code, and no two backticks stand together there, so that it cannot end it.
 */
export function toMarkdown(parts: Part[], bold: string, escape: (text: string) => string = (text) => text): string {
  return parts.map((part) => {
    if (typeof part === 'string') return part;
    if ('bold' in part) return `${bold}${part.bold}${bold}`;
    if ('code' in part) return `\`${escape(part.code.replace(/`/g, '\\u0060'))}\``;
    return `\`\`\`\n${escape(part.block.replace(/`(?=`)/g, '\\u0060'))}\n\`\`\``;
  }).join('');
}

/** Characters that a chat hides or shows as a space, or that turn the direction of the text, written out. Python parity: `visible`. */
function visible(text: string): string {
  return printable(text).replace(/(?! )\p{Zs}|[\p{Cf}\p{Cs}\p{Default_Ignorable_Code_Point}\u2800]/gu,
    (hidden) => hidden.split('').map((unit) => `\\u${unit.charCodeAt(0).toString(16).padStart(4, '0')}`).join(''));
}

const line = (text: unknown): string => visible(String(text)).replace(/\n/g, '\\n').replace(/\t/g, '\\t');
/** The beginning, without half of an emoji at its end. */
const start = (text: string, length: number): string => text.slice(0, length).replace(/[\ud800-\udbff]$/, '');
const short = (text: string, length: number): string => (text.length > length ? `${start(text, length)}…` : text);

/** The arguments as JSON, and whether that is all of them: JSON has no word for a function or a `Map`. */
function showArguments(args: unknown): { text: string; complete: boolean } {
  let complete = true;
  const check = function (this: any, key: string, value: unknown): unknown {
    const own = this[key];
    if (own === null || own === undefined || typeof own === 'string' || typeof own === 'boolean' || Number.isFinite(own)) return value;
    if (typeof own === 'object') {
      if (own instanceof Date && !Number.isNaN(own.getTime())) return value;
      const parent = Object.getPrototypeOf(own);
      const plain = Array.isArray(own) || parent === null || Object.getPrototypeOf(parent) === null;
      if (plain && typeof own.toJSON !== 'function') return value;
    }
    complete = false;
    return `(${typeof own} that cannot be shown)`;
  };
  try {
    const json = JSON.stringify(args ?? {}, check, 2);
    return { text: json === '{}' ? '(none)' : visible(json), complete };
  } catch {
    return { text: '(cannot be shown)', complete: false };
  }
}

/** The message, and whether it shows all that would run. Python parity: `format_arguments`. */
function compose(platform: ApprovalPlatform, request: ApprovalBackendRequest, from: string | undefined, timeout: number): { parts: Part[]; complete: boolean } {
  const { text, complete } = showArguments(request.arguments);
  const [tool, agent, risk] = [line(request.toolName), line(request.agentName ?? ''), line(request.riskLevel ?? '')];
  const message = (args: string, note = '', name = tool, asks = agent): Part[] => [
    { bold: '🔒 Tool Approval Required' }, '\n\nTool: ', { code: name },
    '\nRisk: ', ...(risk.toLowerCase() in RISKS ? [`${RISKS[risk.toLowerCase()]} ${risk.toUpperCase()}`] : ['⚪ ', { code: short(risk, 20) || 'unknown' }]),
    ...(asks ? ['\nAgent: ', { code: asks }] : []), ...(from ? ['\nMessage from: ', { code: short(line(from), 200) }] : []),
    '\nArguments:\n', { block: args }, ...(note ? [`\n${note}`] : []), `\n\nTimeout: ${Math.ceil(timeout)}s`,
  ];
  const fits = (parts: Part[]) => platform.render(parts).length <= platform.limit;
  const deny = 'so this can only be denied.';
  const whole = message(text, complete ? '' : `Not all arguments can be shown, ${deny}`);
  if (fits(whole)) return { parts: whole, complete };
  for (let length = Math.min(text.length, 1000); ; length = Math.floor(length / 2)) {
    const shown = start(text, length);
    const hidden = text.length - shown.length;
    const note = `${hidden ? `${hidden} more characters are not shown` : 'Not everything is shown'}, ${deny}`;
    const parts = message(shown, note, short(tool, 200), short(agent, 200));
    if (!length || fits(parts)) return { parts, complete: false };
  }
}
