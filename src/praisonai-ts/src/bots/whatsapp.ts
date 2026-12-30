/**
 * WhatsApp bot over the Cloud API of Meta
 * (https://developers.facebook.com/documentation/business-messaging/whatsapp).
 *
 * Messages come by webhook. Every request is checked against the signature Meta
 * makes with the app secret. As in Python, everybody may write until
 * `allowedUsers` or `unknownUserPolicy` says otherwise.
 */
import { createHmac } from 'crypto';
import { tokenMatches } from '../utils/bind-guard';
import { markdownToSlack, SendResult, type ChatId, type MessageContent, type SendOptions } from './base';
import { ChatBot, type BotAccess, type ChatBotOptions, type IncomingChatMessage } from './chat-bot';
import { callJson, PlatformApiError, type WebhookHandler } from './http';
import { PlatformCapabilities } from './protocols';

export interface WhatsAppBotOptions extends ChatBotOptions {
  /** Access token. Default: `WHATSAPP_ACCESS_TOKEN`. */
  token?: string;
  /** Id of the business phone number. Default: `WHATSAPP_PHONE_NUMBER_ID`. */
  phoneNumberId?: string;
  /** App secret of the Meta app, which signs the webhook. Default: `WHATSAPP_APP_SECRET`. */
  appSecret?: string;
  /** The text you typed as "verify token" in the webhook settings. Default: `WHATSAPP_VERIFY_TOKEN`. */
  verifyToken?: string;
  /** Default: https://graph.facebook.com/v27.0 */
  apiUrl?: string;
  /**
   * Phone numbers and user ids (`US.13491208655302741918`) that may write. A message has the number of its sender, the
   * user id, or both, and is compared with every id it has. So list both of a user who may hide the number.
   */
  allowedUsers?: string[];
  /**
   * Phone numbers and user ids that never get an answer. Both of a user can be listed, as in `allowedUsers`. With a
   * blocklist, a sender without a visible number is not answered, unless the user id is the owner's, in `allowedUsers`
   * or approved.
   */
  blocklist?: string[];
}

/** Meta's codes for "too many messages", which come with HTTP status 400. */
const RATE_LIMITS = new Set([4, 80007, 130429, 131048, 131056]);

/**
 * A user id as `US.13491208655302741918`. It is all that comes with a message when the user has a username and Meta
 * does not show the phone number.
 */
const USER_ID = /^[a-z]{2}\.(ent\.)?\w+$/i;
/** Notices about a message that was sent before. */
const NOT_A_MESSAGE = new Set(['reaction', 'system', 'edit', 'revoke']);

export class WhatsAppBot extends ChatBot {
  readonly platform = 'whatsapp';
  capabilities = new PlatformCapabilities({
    maxMessageLength: 4096, supportsTyping: true, markdownDialect: 'whatsapp', acceptsWebhooks: true, verifiesWebhookSignature: true,
  });
  protected readonly openByDefault = true;
  /** WhatsApp shows it for 25 seconds. */
  protected readonly typingEveryMs = 20_000;
  /** The typing indicator belongs to a message, not to a chat. */
  private readonly lastMessage = new Map<string, string>();

  constructor(options: WhatsAppBotOptions = {}) {
    super(options);
    if (this.config.mode === 'web') {
      throw new Error("mode: 'web' (WhatsApp Web with a QR code) is not available in JavaScript. Use the Cloud API: leave mode out.");
    }
  }

  protected get token(): string {
    return this.requireSetting('an access token', this.config.token, 'WHATSAPP_ACCESS_TOKEN');
  }

  private get phoneNumberId(): string {
    return this.requireSetting('phoneNumberId', (this.options as WhatsAppBotOptions).phoneNumberId, 'WHATSAPP_PHONE_NUMBER_ID');
  }

  private get appSecret(): string {
    return this.requireSetting('appSecret, which proves that a message comes from Meta', (this.options as WhatsAppBotOptions).appSecret, 'WHATSAPP_APP_SECRET');
  }

  private async call(path: string, json?: unknown): Promise<any> {
    const base = ((this.options as WhatsAppBotOptions).apiUrl ?? 'https://graph.facebook.com/v27.0').replace(/\/+$/, '');
    const { status, body } = await callJson(`${base}/${path}`, {
      json, timeoutMs: this.config.timeout * 1000, headers: { authorization: `Bearer ${this.token}` },
    });
    if (status < 300) return body;
    const { message, code } = body.error ?? {};
    throw new PlatformApiError(`WhatsApp: ${message ?? `HTTP ${status}`}`, RATE_LIMITS.has(code) ? 429 : status, null, String(code ?? ''));
  }

  protected async identify(): Promise<void> {
    const me = await this.call(`${this.phoneNumberId}?fields=display_phone_number,verified_name`);
    this.botUserId = this.userKey(me.display_phone_number ?? '');
    this.botName = me.verified_name ?? '';
  }

  async connect(): Promise<boolean> {
    const secret = this.appSecret;
    await this.ready();
    await this.serveWebhook(secret);
    return true;
  }

  async disconnect(): Promise<void> {
    await this.closeWebhook();
  }

  /** The webhook as a `Request` to `Response` function, for the GET and POST route of your own app. */
  readonly webhook: WebhookHandler = async (request, context) => {
    if (request.method === 'GET') {
      // Meta asks once, when the webhook is saved.
      const query = new URL(request.url).searchParams;
      const expected = (this.options as WhatsAppBotOptions).verifyToken || process.env.WHATSAPP_VERIFY_TOKEN;
      const known = query.get('hub.mode') === 'subscribe' && tokenMatches(query.get('hub.verify_token'), expected);
      return known ? new Response(query.get('hub.challenge') ?? '') : new Response('wrong verify token', { status: 403 });
    }
    if (request.method !== 'POST') return new Response('method not allowed', { status: 405 });
    const body = await request.text();
    const signature = `sha256=${createHmac('sha256', this.appSecret).update(body).digest('hex')}`;
    if (!tokenMatches(request.headers.get('x-hub-signature-256'), signature)) return new Response('invalid signature', { status: 401 });
    let event: any = null;
    try {
      event = JSON.parse(body);
    } catch {
      return new Response('invalid JSON', { status: 400 });
    }
    for (const entry of event?.entry ?? []) {
      for (const { value } of entry.changes ?? []) {
        // One app can serve several numbers; each has its own bot.
        if (value?.metadata?.phone_number_id !== this.phoneNumberId) continue;
        for (const message of value.messages ?? []) this.onWhatsAppMessage(message, value.contacts, context);
      }
    }
    return new Response('ok');
  };

  private onWhatsAppMessage(message: any, contacts: any[] | undefined, context: Parameters<WebhookHandler>[1]): void {
    const [from, ...otherIds] = [message.from, message.from_user_id, message.from_parent_user_id].filter(Boolean) as string[];
    if (!from || NOT_A_MESSAGE.has(message.type)) return;
    const text = message.text?.body ?? message.button?.text ?? message.interactive?.button_reply?.title
      ?? message.interactive?.list_reply?.title ?? message[message.type]?.caption ?? '';
    this.lastMessage.set(from, message.id);
    if (this.lastMessage.size > 1000) this.lastMessage.delete(this.lastMessage.keys().next().value as string);
    this.receive({
      id: message.id,
      chatId: from,
      userId: from,
      otherIds,
      userName: contacts?.find((contact) => contact.wa_id === from || contact.user_id === from)?.profile?.name,
      text,
      isGroup: false,
      mentioned: true,
      raw: message,
    }, context);
  }

  /** `+44 7700 900123`, `whatsapp:447700900123` and `447700900123` are the same person. A user id is no number. */
  protected userKey(id: string): string {
    const key = super.userKey(id);
    return USER_ID.test(key) ? key : key.replace(/@.*$/, '').replace(/\D/g, '');
  }

  /** A direct chat has the id of its user, so a listed user needs no second entry for the chat. */
  protected isChatAllowed(message: IncomingChatMessage, access: BotAccess = this.config): boolean {
    return super.isChatAllowed(message, access) || this.isSenderListed(message, [...access.allowedChannels ?? [], ...access.allowedUsers ?? []]);
  }

  protected notComparable({ userId }: IncomingChatMessage, { blocklist }: BotAccess): string | undefined {
    if (!blocklist?.length || !USER_ID.test(userId)) return undefined;
    return 'has no visible phone number to compare with the blocklist';
  }

  /** WhatsApp has the bold and headings of Slack, but shows a link as its address. */
  formatMessage(text: string): string {
    return markdownToSlack(text.replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, '$1: $2'));
  }

  async send(chatId: ChatId, content: MessageContent, options: SendOptions = {}): Promise<SendResult> {
    const sent = await this.call(`${this.phoneNumberId}/messages`, {
      messaging_product: 'whatsapp', recipient_type: 'individual',
      [USER_ID.test(String(chatId)) ? 'recipient' : 'to']: String(chatId),
      ...(options.replyTo ? { context: { message_id: options.replyTo } } : {}),
      ...(typeof content === 'string' ? { type: 'text', text: { body: content } } : content),
    });
    return new SendResult({ messageId: sent.messages?.[0]?.id ?? null, chatId });
  }

  /** Shows "typing" and marks the message as read. */
  async sendTyping(chatId: ChatId): Promise<void> {
    const id = this.lastMessage.get(String(chatId));
    if (!id) return;
    await this.call(`${this.phoneNumberId}/messages`, {
      messaging_product: 'whatsapp', status: 'read', message_id: id, typing_indicator: { type: 'text' },
    });
  }

  /** The Cloud API tells nothing about a chat beyond its number. */
  async getChatInfo(chatId: ChatId): Promise<Record<string, unknown>> {
    return { id: String(chatId), type: 'private' };
  }
}
