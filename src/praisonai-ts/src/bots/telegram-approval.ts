/**
 * Approval questions in Telegram (https://core.telegram.org/bots/api#inlinekeyboardmarkup).
 * Formatting goes as entities and not as HTML or Markdown, so no argument can break or change it.
 */
import type { ApprovalButton, ApprovalPlace, ApprovalPlatform, Part, SentQuestion } from './chat-approval';
import type { ChatAction } from './chat-bot';
import type { PlatformApiError } from './http';
import { backoff, pause } from './socket';
import type { TelegramBot } from './telegram';

const POLL_SECONDS = 30;

const textOf = (part: Part): string => (typeof part === 'string' ? part : Object.values(part)[0]);

export class TelegramQuestions implements ApprovalPlatform {
  readonly platform = 'telegram';
  readonly limit = 4096;
  readonly read?: ApprovalPlatform['read'];
  private offset = 0;

  /** @param alone Nothing else reads the token of `bot`, so its presses are read here. */
  constructor(private readonly bot: TelegramBot, alone = false) {
    if (alone) {
      this.bot.onAction((action) => this.taken?.(action));
      this.read = (signal, press) => this.poll(signal, press);
    }
  }

  private taken?: (action: ChatAction) => Promise<string>;

  render(parts: Part[]): string {
    return parts.map(textOf).join('');
  }

  private body(parts: Part[]): Record<string, unknown> {
    const types = { bold: 'bold', code: 'code', block: 'pre' };
    let offset = 0;
    const entities = parts.flatMap((part) => {
      const { length } = textOf(part); // UTF-16 units, which is how Telegram counts too.
      offset += length;
      return typeof part === 'string' || !length ? [] : [{ type: types[Object.keys(part)[0] as keyof typeof types], offset: offset - length, length }];
    });
    return { text: this.render(parts), entities, link_preview_options: { is_disabled: true } };
  }

  async send(parts: Part[], buttons: ApprovalButton[], { chatId, threadId }: ApprovalPlace): Promise<SentQuestion> {
    const sent = await this.bot.call('sendMessage', {
      chat_id: chatId,
      ...(threadId ? { message_thread_id: Number(threadId) } : {}),
      ...this.body(parts),
      reply_markup: { inline_keyboard: [buttons.map(({ label, data }) => ({ text: label, callback_data: data }))] },
    });
    return { chatId: String(sent.chat?.id ?? chatId), messageId: String(sent.message_id) };
  }

  /** Without `reply_markup`, the buttons go. */
  edit({ chatId, messageId }: SentQuestion, parts: Part[]): Promise<unknown> {
    return this.bot.call('editMessageText', { chat_id: chatId, message_id: Number(messageId), ...this.body(parts) });
  }

  private async poll(signal: AbortSignal, press: (action: ChatAction) => Promise<string>): Promise<void> {
    this.taken = press;
    for (let failures = 0; !signal.aborted;) {
      try {
        const updates = await this.bot.call(
          'getUpdates', { offset: this.offset, timeout: POLL_SECONDS, allowed_updates: ['callback_query'] }, (POLL_SECONDS + 15) * 1000, signal,
        );
        failures = 0;
        for (const update of updates) {
          this.offset = update.update_id + 1;
          if (update.callback_query) this.bot.onCallbackQuery(update.callback_query);
        }
      } catch (error) {
        if (signal.aborted) return;
        const { status, retryAfter } = error as Partial<PlatformApiError>;
        if (status === 409) throw new Error('Another program reads the messages of this bot. Pass bot: … instead of token.');
        if (status === 401 || status === 404) throw error;
        await pause(retryAfter ? retryAfter * 1000 : backoff(failures++), signal);
      }
    }
  }
}
