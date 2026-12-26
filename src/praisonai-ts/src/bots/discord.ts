/**
 * Discord bot over the Gateway (WebSocket) for events and the REST API for
 * answers (https://docs.discord.com/developers).
 *
 * In the Developer Portal, turn on the "Message Content" intent of the bot.
 */
import { SendResult, type ChatId, type MessageContent, type SendOptions } from './base';
import type { ApprovalPlatform } from './chat-approval';
import { ChatBot, type ChatBotOptions } from './chat-bot';
import { callJson, PlatformApiError } from './http';
import { PlatformCapabilities } from './protocols';
import { keepConnected, runSocket, type BotSocket, type SocketEnd } from './socket';

export interface DiscordBotOptions extends ChatBotOptions {
  /** Bot token from the Developer Portal. Default: `DISCORD_BOT_TOKEN`. */
  token?: string;
  /** Default: https://discord.com/api/v10 */
  apiUrl?: string;
}

// Messages in servers and direct messages, with their text.
const INTENTS = (1 << 9) | (1 << 12) | (1 << 15);
/** Close codes after which Discord does not want the same connection again. */
const FATAL: Record<number, string> = {
  4004: 'the token is not valid',
  4010: 'invalid shard',
  4011: 'the bot is in too many servers for one connection',
  4012: 'invalid API version',
  4013: 'invalid intents',
  4014: 'the "Message Content" intent is off. Turn it on in the Developer Portal, under Bot',
};
/** Close codes that end the session, so that it cannot be continued. */
const NEW_SESSION = new Set([1000, 1001, 4003, 4007, 4009]);

export class DiscordBot extends ChatBot {
  readonly platform = 'discord';
  capabilities = new PlatformCapabilities({
    maxMessageLength: 2000, supportsEdit: true, supportsTyping: true, markdownDialect: 'discord_markdown', supportsThreads: true,
  });
  private online?: { stop: AbortController; done: Promise<unknown> };
  /** What is needed to continue after a dropped connection without losing messages. */
  private declare session: { id: string; url: string; silent?: boolean } | undefined;
  private sequence: number | null = null;

  constructor(options: DiscordBotOptions = {}) {
    super(options);
    if (this.config.isWebhookMode) throw new Error('Discord sends messages over its Gateway connection only; remove the webhook settings.');
  }

  protected get token(): string {
    return this.requireSetting('a bot token', this.config.token, 'DISCORD_BOT_TOKEN');
  }

  /** Call any endpoint of the REST API: `call('GET', '/users/@me')`. */
  async call(method: string, path: string, json?: unknown): Promise<any> {
    const base = ((this.options as DiscordBotOptions).apiUrl ?? 'https://discord.com/api/v10').replace(/\/+$/, '');
    const { status, headers, body } = await callJson(`${base}${path}`, {
      method, json, timeoutMs: this.config.timeout * 1000,
      headers: { authorization: `Bot ${this.token}`, 'user-agent': 'DiscordBot (https://github.com/MervinPraison/PraisonAI, 1)' },
    });
    if (status < 300) return body;
    const wait = Number(body.retry_after ?? headers.get('retry-after'));
    throw new PlatformApiError(`Discord ${method} ${path}: ${body.message ?? `HTTP ${status}`}`, status, wait > 0 ? wait : null, String(body.code ?? ''));
  }

  protected async identify(): Promise<void> {
    const me = await this.call('GET', '/users/@me');
    this.botUserId = me.id;
    this.botName = me.username ?? '';
  }

  async connect(): Promise<boolean> {
    await this.ready();
    const { url } = await this.call('GET', '/gateway/bot');
    const stop = new AbortController();
    let online = false;
    await new Promise<void>((resolve, reject) => {
      const onReady = () => {
        online = true;
        resolve();
      };
      const done = keepConnected(() => this.gateway(url, stop.signal, onReady), stop.signal).then((fatal) => {
        if (fatal && online) this.fail(fatal);
        else if (fatal) reject(fatal);
        else resolve();
      });
      this.online = { stop, done };
    });
    return true;
  }

  async disconnect(): Promise<void> {
    const { online } = this;
    this.online = undefined;
    this.session = undefined;
    online?.stop.abort();
  }

  /** One Gateway connection, from hello to close. */
  private async gateway(url: string, signal: AbortSignal, onReady: () => void): Promise<SocketEnd> {
    let worked = false;
    let greeted = false;
    let answered = true;
    let heart: ReturnType<typeof setTimeout> | undefined;
    const beat = (socket: BotSocket) => socket.send({ op: 1, d: this.sequence });
    const target = new URL(!this.session || this.session.silent ? url : this.session.url);
    target.search = '?v=10&encoding=json';

    const code = await runSocket('The Discord bot', target.toString(), signal, (event, socket) => {
      if (typeof event.s === 'number') this.sequence = event.s;
      switch (event.op) {
        case 10: { // Hello
          greeted = true;
          const every = event.d.heartbeat_interval;
          const next = (wait: number) => {
            heart = setTimeout(() => {
              if (!answered) return socket.end(); // The other side is gone without saying so.
              answered = false;
              beat(socket);
              next(every);
            }, wait);
          };
          next(every * Math.random());
          if (this.session) {
            socket.send({ op: 6, d: { token: this.token, session_id: this.session.id, seq: this.sequence } });
          } else {
            const properties = { os: process.platform, browser: 'praisonai', device: 'praisonai' };
            socket.send({ op: 2, d: { token: this.token, intents: INTENTS, properties } });
          }
          return;
        }
        case 1: return beat(socket);
        case 11: answered = true; return;
        case 7: return socket.end(); // Reconnect
        case 9: // Invalid session
          if (!event.d) this.session = undefined;
          return socket.end();
        case 0:
          if (event.t === 'READY') this.session = { id: event.d.session_id, url: event.d.resume_gateway_url ?? url };
          if (event.t === 'READY' || event.t === 'RESUMED') {
            worked = true;
            onReady();
          }
          if (event.t === 'MESSAGE_CREATE') this.onMessageCreate(event.d);
          if (event.t === 'INTERACTION_CREATE') this.onInteraction(event.d);
      }
    });
    clearTimeout(heart);
    if (NEW_SESSION.has(code)) this.session = undefined;
    // The address for resuming can be out of reach: until one says hello, it and the general one take turns.
    if (this.session) this.session.silent = !greeted && !this.session.silent;
    if (!this.session) this.sequence = null;
    return { worked, fatal: FATAL[code] ? new Error(`Discord closed the connection: ${FATAL[code]}.`) : undefined };
  }

  /** A pressed button. Discord wants it confirmed within three seconds; slash commands are left alone. */
  private onInteraction({ id, token, type, data, message, channel_id: channel, member, user }: any): void {
    if (type !== 3) return;
    const who = member?.user ?? user;
    this.press({
      id: String(id),
      userId: String(who?.id ?? ''),
      userName: who?.username,
      chatId: String(message?.channel_id ?? channel ?? ''),
      messageId: String(message?.id ?? ''),
      data: String(data?.custom_id ?? ''),
    }, async (text) => {
      // 64: only the person who pressed sees it. Type 6 says nothing.
      const answer = text ? { type: 4, data: { content: text.slice(0, 2000), flags: 64, allowed_mentions: { parse: [] } } } : { type: 6 };
      await this.call('POST', `/interactions/${id}/${token}/callback`, answer).catch((error) => {
        // The full message has the address, which is a secret for some minutes.
        throw new Error(`a pressed button could not be confirmed (${error?.status ?? error?.code ?? 'no connection'})`);
      });
    });
  }

  protected get approvalPlatform() {
    return {
      name: 'discord',
      connect: async (): Promise<ApprovalPlatform> => new (await import('./discord-approval')).DiscordQuestions(this),
    };
  }

  private onMessageCreate(message: any): void {
    // 0 is a normal message and 19 a reply; the others are notices such as "joined the server".
    if (!message.author || message.author.bot || message.webhook_id || ![0, 19].includes(message.type)) return;
    this.receive({
      id: message.id,
      chatId: message.channel_id,
      userId: message.author.id,
      userName: message.member?.nick ?? message.author.global_name ?? message.author.username,
      text: String(message.content ?? '').replace(new RegExp(`<@!?${this.botUserId}>`, 'g'), '').trim(),
      isGroup: Boolean(message.guild_id),
      mentioned: (message.mentions ?? []).some((user: any) => user.id === this.botUserId)
        || message.referenced_message?.author?.id === this.botUserId,
      raw: message,
    });
  }

  async send(chatId: ChatId, content: MessageContent, options: SendOptions = {}): Promise<SendResult> {
    const sent = await this.call('POST', `/channels/${chatId}/messages`, {
      // Text of a model must not notify @everyone.
      allowed_mentions: { parse: [], replied_user: true },
      ...(options.replyTo ? { message_reference: { message_id: options.replyTo, fail_if_not_exists: false } } : {}),
      ...(typeof content === 'string' ? { content } : content),
    });
    return new SendResult({ messageId: sent.id, chatId });
  }

  protected async directChat(userId: string): Promise<string> {
    return (await this.call('POST', '/users/@me/channels', { recipient_id: userId })).id;
  }

  protected async messageUser(userId: string, text: string): Promise<SendResult> {
    try {
      return await super.messageUser(await this.directChat(userId), text);
    } catch (error) {
      return this.classifyError(error);
    }
  }

  async editMessage(chatId: ChatId, messageId: string, content: MessageContent): Promise<SendResult> {
    try {
      const body = typeof content === 'string' ? { content } : content;
      await this.call('PATCH', `/channels/${chatId}/messages/${messageId}`, { allowed_mentions: { parse: [] }, ...body });
      return new SendResult({ messageId, chatId });
    } catch (error) {
      return this.classifyError(error);
    }
  }

  async deleteMessage(chatId: ChatId, messageId: string): Promise<boolean> {
    return this.call('DELETE', `/channels/${chatId}/messages/${messageId}`).then(() => true, () => false);
  }

  async sendTyping(chatId: ChatId): Promise<void> {
    await this.call('POST', `/channels/${chatId}/typing`);
  }

  async getChatInfo(chatId: ChatId): Promise<Record<string, unknown>> {
    return this.call('GET', `/channels/${chatId}`);
  }
}
