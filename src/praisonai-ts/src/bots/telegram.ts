/**
 * Telegram bot over the Bot API (https://core.telegram.org/bots/api).
 *
 * Messages come by long polling, which works behind any firewall, or by webhook.
 * A webhook request is accepted only with the secret Telegram was given for it.
 */
import { createHmac } from 'crypto';
import { tokenMatches } from '../utils/bind-guard';
import { Logger } from '../utils/logger';
import { SendResult, type ChatId, type MessageContent, type SendOptions } from './base';
import type { ApprovalPlatform } from './chat-approval';
import { ChatBot, type ChatBotOptions } from './chat-bot';
import { callJson, PlatformApiError, type WebhookHandler } from './http';
import { PlatformCapabilities } from './protocols';
import { backoff, pause } from './socket';

export interface TelegramBotOptions extends ChatBotOptions {
  /** Token from @BotFather. Default: `TELEGRAM_BOT_TOKEN`. */
  token?: string;
  /** Checked on every webhook request. Default: made from the token, so it stays the same after a restart. */
  webhookSecret?: string;
  /** Your own Bot API server. Default: https://api.telegram.org */
  apiUrl?: string;
}

const POLL_SECONDS = 30;
/** Messages, and the buttons people press. */
const UPDATES = ['message', 'callback_query'];

const escapeHtml = (text: string) => text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

/** The markdown models write, as the HTML Telegram shows. */
export function markdownToTelegramHtml(text: string): string {
  const code: string[] = [];
  const keep = (html: string) => `\u0000${code.push(html) - 1}\u0000`;
  return escapeHtml(text.replace(/\u0000/g, '')
    .replace(/```[^\S\n]*[\w+#-]*\n?([\s\S]*?)```/g, (_m, body: string) => keep(`<pre>${escapeHtml(body)}</pre>`))
    .replace(/`([^`\n]+)`/g, (_m, body: string) => keep(`<code>${escapeHtml(body)}</code>`)))
    .replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)"]+)\)/g, (_m, label: string, url: string) => keep(`<a href="${url}">${label}</a>`))
    .replace(/^[^\S\n]{0,3}#{1,6}[^\S\n]+(.+)$/gm, (_m, title: string) => `<b>${title.replace(/\*\*/g, '')}</b>`)
    .replace(/\*\*(?=\S)([^\n]+?)(?<=\S)\*\*/g, '<b>$1</b>')
    .replace(/~~(?=\S)([^\n]+?)(?<=\S)~~/g, '<s>$1</s>')
    .replace(/(?<![*\w])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![*\w])/g, '<i>$1</i>')
    .replace(/\u0000(\d+)\u0000/g, (_m, index: string) => code[Number(index)]);
}

export class TelegramBot extends ChatBot {
  readonly platform = 'telegram';
  capabilities = new PlatformCapabilities({
    maxMessageLength: 4096, supportsEdit: true, supportsTyping: true, markdownDialect: 'telegram_html',
    acceptsWebhooks: true, verifiesWebhookSignature: true,
  });
  private polling?: { stop: AbortController; done: Promise<void> };

  constructor(options: TelegramBotOptions = {}) {
    super(options);
  }

  protected get token(): string {
    return this.requireSetting('a bot token from @BotFather', this.config.token, 'TELEGRAM_BOT_TOKEN');
  }

  private get webhookSecret(): string {
    return (this.options as TelegramBotOptions).webhookSecret
      ?? createHmac('sha256', this.token).update('praisonai-telegram-webhook').digest('hex');
  }

  /** Call any method of the Bot API. */
  async call(method: string, params: Record<string, unknown> = {}, timeoutMs?: number, signal?: AbortSignal): Promise<any> {
    const base = ((this.options as TelegramBotOptions).apiUrl ?? 'https://api.telegram.org').replace(/\/+$/, '');
    const { status, body } = await callJson(`${base}/bot${this.token}/${method}`, {
      json: params, timeoutMs: timeoutMs ?? this.config.timeout * 1000, signal,
    });
    if (body.ok) return body.result;
    throw new PlatformApiError(
      `Telegram ${method}: ${body.description ?? `HTTP ${status}`}`, body.error_code ?? status, body.parameters?.retry_after ?? null,
    );
  }

  protected async identify(): Promise<void> {
    const me = await this.call('getMe');
    this.botUserId = String(me.id);
    this.botName = me.username ?? '';
  }

  async connect(): Promise<boolean> {
    await this.ready();
    const menu = this.listCommands().filter((c) => /^[a-z0-9_]{1,32}$/.test(c.name))
      .map((c) => ({ command: c.name, description: (c.description || c.name).slice(0, 256) }));
    await this.call('setMyCommands', { commands: menu }).catch(() => undefined);
    if (this.config.isWebhookMode) {
      await this.serveWebhook(this.webhookSecret);
      if (this.config.webhookUrl) await this.setWebhook(this.config.webhookUrl);
      return true;
    }
    await this.call('deleteWebhook');
    const stop = new AbortController();
    this.polling = { stop, done: this.poll(stop.signal) };
    return true;
  }

  async disconnect(): Promise<void> {
    const { polling } = this;
    this.polling = undefined;
    polling?.stop.abort();
    await polling?.done;
    await this.closeWebhook();
  }

  private async poll(signal: AbortSignal): Promise<void> {
    let offset = 0;
    for (let failures = 0; !signal.aborted;) {
      try {
        const updates = await this.call(
          'getUpdates', { offset, timeout: POLL_SECONDS, allowed_updates: UPDATES }, (POLL_SECONDS + 15) * 1000, signal,
        );
        failures = 0;
        for (const update of updates) {
          offset = update.update_id + 1;
          this.onUpdate(update);
        }
      } catch (error) {
        if (signal.aborted) break;
        const { status, retryAfter } = error as Partial<PlatformApiError>;
        if (status === 401 || status === 404) return this.fail(error);
        if (failures === 0) void Logger.warnAlways('telegram bot: messages could not be read, trying again:', (error as Error).message);
        await pause(retryAfter ? retryAfter * 1000 : backoff(failures++), signal);
      }
    }
    // Tell Telegram what was read, or the next start would answer it again.
    if (offset) await this.call('getUpdates', { offset, timeout: 0, limit: 1 }, 5000).catch(() => undefined);
  }

  /** Tell Telegram where to send messages. `start()` does this when `webhookUrl` is set. */
  async setWebhook(url: string): Promise<void> {
    await this.call('setWebhook', { url, secret_token: this.webhookSecret, allowed_updates: UPDATES });
  }

  /** The webhook as a `Request` to `Response` function, for a route of your own app. */
  readonly webhook: WebhookHandler = async (request, context) => {
    if (request.method !== 'POST') return new Response('method not allowed', { status: 405 });
    if (!tokenMatches(request.headers.get('x-telegram-bot-api-secret-token'), this.webhookSecret)) {
      return new Response('invalid secret', { status: 401 });
    }
    const update = await request.json().catch(() => null);
    await this.ready();
    this.onUpdate(update, context);
    return new Response('ok');
  };

  private onUpdate(update: any, context?: Parameters<WebhookHandler>[1]): void {
    if (update?.callback_query) return this.onCallbackQuery(update.callback_query, context);
    const message = update?.message;
    if (!message?.from || message.from.is_bot) return;
    let text: string = message.text ?? message.caption ?? '';
    const name = new RegExp(`@${this.botName}\\b`, 'gi');
    const isCommand = text.startsWith(this.config.commandPrefix);
    const mentioned = (this.botName !== '' && name.test(text)) || String(message.reply_to_message?.from?.id) === this.botUserId;
    if (this.botName && !isCommand) text = text.replace(name, '').trim();
    this.receive({
      id: String(message.message_id),
      chatId: String(message.chat.id),
      threadId: message.is_topic_message ? String(message.message_thread_id) : undefined,
      userId: String(message.from.id),
      userName: message.from.username ?? message.from.first_name,
      text,
      isGroup: message.chat.type !== 'private',
      mentioned,
      raw: message,
    }, context);
  }

  /** @internal A pressed button. Telegram shows it as busy until it is answered. */
  onCallbackQuery({ id, from, message, data }: any, context?: Parameters<WebhookHandler>[1]): void {
    this.press({
      id: String(id),
      userId: String(from?.id ?? ''),
      userName: from?.username ? `@${from.username}` : from?.first_name,
      // Without a message when the bot is set to get the id of an inline message instead.
      chatId: String(message?.chat?.id ?? ''),
      messageId: String(message?.message_id ?? ''),
      data: String(data ?? ''),
    }, (text) => this.call('answerCallbackQuery', { callback_query_id: id, ...(text && { text: text.slice(0, 200), show_alert: true }) }), context);
  }

  protected get approvalPlatform() {
    return {
      name: 'telegram',
      connect: async (): Promise<ApprovalPlatform> => new (await import('./telegram-approval')).TelegramQuestions(this),
    };
  }

  /** Formatting is done per message in {@link send}, so that a long answer is not cut inside a tag. */
  formatMessage(text: string): string {
    return text;
  }

  async send(chatId: ChatId, content: MessageContent, options: SendOptions = {}): Promise<SendResult> {
    const thread = options.metadata?.threadId;
    const params: Record<string, unknown> = {
      chat_id: chatId,
      ...(thread ? { message_thread_id: Number(thread) } : {}),
      ...(options.replyTo ? { reply_parameters: { message_id: Number(options.replyTo), allow_sending_without_reply: true } } : {}),
    };
    const sent = typeof content === 'string'
      ? await this.formatted('sendMessage', params, content)
      : await this.call('sendMessage', { ...params, ...content });
    return new SendResult({ messageId: String(sent.message_id), chatId });
  }

  /** Send text as HTML, or as it is when Telegram cannot read the HTML. */
  private async formatted(method: string, params: Record<string, unknown>, text: string): Promise<any> {
    try {
      return await this.call(method, { ...params, text: markdownToTelegramHtml(text), parse_mode: 'HTML' });
    } catch (error) {
      if (!/can't parse entities|too long/i.test((error as Error).message)) throw error;
      return this.call(method, { ...params, text });
    }
  }

  async editMessage(chatId: ChatId, messageId: string, content: MessageContent): Promise<SendResult> {
    const params = { chat_id: chatId, message_id: Number(messageId) };
    try {
      if (typeof content === 'string') await this.formatted('editMessageText', params, content);
      else await this.call('editMessageText', { ...params, ...content });
      return new SendResult({ messageId, chatId });
    } catch (error) {
      return this.classifyError(error);
    }
  }

  async deleteMessage(chatId: ChatId, messageId: string): Promise<boolean> {
    return this.call('deleteMessage', { chat_id: chatId, message_id: Number(messageId) }).then(Boolean, () => false);
  }

  async sendTyping(chatId: ChatId): Promise<void> {
    await this.call('sendChatAction', { chat_id: chatId, action: 'typing' });
  }

  async getChatInfo(chatId: ChatId): Promise<Record<string, unknown>> {
    return this.call('getChat', { chat_id: chatId });
  }
}
