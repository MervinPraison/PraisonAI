/**
 * Slack bot over the Web API, with events from Socket Mode or from the Events
 * API webhook (https://docs.slack.dev/apis/events-api).
 *
 * Socket Mode needs an app-level token (`xapp-...`) and no public address. The
 * webhook needs the signing secret, and every request is checked against it. It also
 * takes the presses of buttons: give Slack its address under "Interactivity" too.
 */
import { verifySlackSignature } from '../integrations/slack';
import { SendResult, type ChatId, type MessageContent, type SendOptions } from './base';
import type { ApprovalPlatform } from './chat-approval';
import { ChatBot, type ChatBotOptions } from './chat-bot';
import { callJson, PlatformApiError, type WebhookContext, type WebhookHandler } from './http';
import { PlatformCapabilities } from './protocols';
import { keepConnected, runSocket, type SocketEnd } from './socket';

export interface SlackBotOptions extends ChatBotOptions {
  /** Bot token, `xoxb-...`. Default: `SLACK_BOT_TOKEN`. */
  token?: string;
  /** App-level token, `xapp-...`, for Socket Mode. Default: `SLACK_APP_TOKEN`. */
  appToken?: string;
  /** Signing secret of the app, for the webhook. Default: `SLACK_SIGNING_SECRET`. */
  signingSecret?: string;
  /** Default: https://slack.com/api */
  apiUrl?: string;
}

/** The HTTP status that means the same as an error of Slack, which mostly answers 200. */
const STATUS: Record<string, number> = {
  ratelimited: 429, rate_limited: 429,
  invalid_auth: 401, not_authed: 401, token_revoked: 401, token_expired: 401, account_inactive: 401, not_allowed_token_type: 401,
  not_in_channel: 403, is_archived: 403, missing_scope: 403, restricted_action: 403,
  channel_not_found: 404, user_not_found: 404, message_not_found: 404,
  internal_error: 503, fatal_error: 503, service_unavailable: 503, request_timeout: 503,
};
/** Connect again after this time, because a WebSocket client is not told when Slack is gone. */
const RENEW_MS = 60 * 60 * 1000;

export class SlackChatBot extends ChatBot {
  readonly platform = 'slack';
  capabilities = new PlatformCapabilities({
    maxMessageLength: 4000, supportsEdit: true, supportsTyping: false, markdownDialect: 'slack',
    acceptsWebhooks: true, verifiesWebhookSignature: true, supportsThreads: true,
  });
  private online?: AbortController;
  /** Sees every event of the app first. Resolve true to keep it from the bot. */
  onEvent?: (event: any) => Promise<boolean | void>;

  constructor(options: SlackBotOptions = {}) {
    super(options);
  }

  protected get token(): string {
    return this.requireSetting('a bot token (xoxb-...)', this.config.token, 'SLACK_BOT_TOKEN');
  }

  private get appToken(): string | undefined {
    return (this.options as SlackBotOptions).appToken || process.env.SLACK_APP_TOKEN;
  }

  private get signingSecret(): string {
    return this.requireSetting('signingSecret, or appToken for Socket Mode', (this.options as SlackBotOptions).signingSecret, 'SLACK_SIGNING_SECRET');
  }

  /** Call any method of the Web API: `call('reactions.add', { channel, timestamp, name })`. */
  async call(method: string, params: Record<string, unknown> = {}, token = this.token): Promise<any> {
    const base = ((this.options as SlackBotOptions).apiUrl ?? 'https://slack.com/api').replace(/\/+$/, '');
    const { status, headers, body } = await callJson(`${base}/${method}`, {
      json: params, timeoutMs: this.config.timeout * 1000,
      headers: { authorization: `Bearer ${token}`, 'content-type': 'application/json; charset=utf-8' },
    });
    if (body.ok) return body;
    const reason = body.error ?? `HTTP ${status}`;
    const wait = Number(headers.get('retry-after'));
    throw new PlatformApiError(
      `Slack ${method}: ${reason}${body.needed ? ` (${body.needed})` : ''}`,
      status === 200 ? STATUS[reason] ?? 400 : status, wait > 0 ? wait : null, reason,
    );
  }

  protected async identify(): Promise<void> {
    const me = await this.call('auth.test');
    this.botUserId = me.user_id;
    this.botName = me.user ?? '';
  }

  async connect(): Promise<boolean> {
    await this.ready();
    const appToken = this.config.isWebhookMode ? undefined : this.appToken;
    if (!appToken) {
      await this.serveWebhook(this.signingSecret);
      return true;
    }
    const stop = new AbortController();
    this.online = stop;
    let online = false;
    await new Promise<void>((resolve, reject) => {
      const onReady = () => {
        online = true;
        resolve();
      };
      void keepConnected(() => this.socketMode(appToken, stop.signal, onReady), stop.signal).then((fatal) => {
        if (fatal && online) this.fail(fatal);
        else if (fatal) reject(fatal);
        else resolve();
      });
    });
    return true;
  }

  async disconnect(): Promise<void> {
    this.online?.abort();
    this.online = undefined;
    await this.closeWebhook();
  }

  /** One Socket Mode connection. Slack ends each after a while, and gives a new address for the next. */
  private async socketMode(appToken: string, signal: AbortSignal, onReady: () => void): Promise<SocketEnd> {
    let url: string;
    try {
      ({ url } = await this.call('apps.connections.open', {}, appToken));
    } catch (error) {
      const { status, reason } = error as Partial<PlatformApiError>;
      const refused = status === 401 || status === 403 || reason === 'socket_mode_not_enabled';
      return { worked: false, fatal: refused ? (error as Error) : undefined };
    }
    let worked = false;
    let fatal: Error | undefined;
    let renew: ReturnType<typeof setTimeout> | undefined;
    await runSocket('The Slack bot', url, signal, (message, socket) => {
      // Slack sends an event again when it is not confirmed within three seconds.
      if (message.envelope_id) socket.send({ envelope_id: message.envelope_id });
      if (message.type === 'hello') {
        worked = true;
        renew = setTimeout(() => socket.end(), RENEW_MS);
        onReady();
      } else if (message.type === 'disconnect') {
        if (message.reason === 'link_disabled') fatal = new Error('Socket Mode was turned off in the settings of the Slack app.');
        socket.end();
      } else if (message.type === 'events_api') {
        this.dispatch(message.payload);
      } else if (message.type === 'interactive') {
        this.onInteraction(message.payload);
      }
    });
    clearTimeout(renew);
    return { worked, fatal };
  }

  /** The Events API webhook as a `Request` to `Response` function, for a route of your own app. */
  readonly webhook: WebhookHandler = async (request, context) => {
    if (request.method !== 'POST') return new Response('method not allowed', { status: 405 });
    const body = await request.text();
    const { headers } = request;
    if (!verifySlackSignature(this.signingSecret, headers.get('x-slack-signature') ?? '', headers.get('x-slack-request-timestamp') ?? '', body)) {
      return new Response('invalid signature', { status: 401 });
    }
    let payload: any = null;
    try {
      // Events are JSON; a pressed button is a form with the JSON in one field.
      payload = JSON.parse(body.startsWith('payload=') ? new URLSearchParams(body).get('payload')! : body);
    } catch {
      return new Response('invalid JSON', { status: 400 });
    }
    if (!payload || typeof payload !== 'object') return new Response('invalid JSON', { status: 400 });
    // Slack asks once, when the address is saved.
    if (payload.type === 'url_verification') return new Response(payload.challenge, { headers: { 'content-type': 'text/plain' } });
    await this.ready();
    if (payload.type === 'event_callback') this.dispatch(payload, context);
    else this.onInteraction(payload, context);
    return new Response('ok');
  };

  private dispatch(payload: any, context?: WebhookContext): void {
    const { event, event_id: id } = payload ?? {};
    if (!event || (id && this.isRepeated(`event:${id}`))) return;
    if (!this.onEvent) return this.onSlackEvent(event, context);
    const seen = this.onEvent(event).then((taken) => {
      if (!taken) this.onSlackEvent(event, context);
    });
    void this.track(seen);
    context?.waitUntil?.(seen);
  }

  /** A pressed button, or a choice from a menu. Other interactions, such as dialogs, are left alone. */
  private onInteraction(payload: any, context?: WebhookContext): void {
    const action = payload?.type === 'block_actions' ? payload.actions?.[0] : undefined;
    if (!action) return;
    const channel = String(payload.channel?.id ?? payload.container?.channel_id ?? '');
    const userId = String(payload.user?.id ?? '');
    this.press({
      id: String(payload.trigger_id ?? `${action.action_ts}:${userId}`),
      userId,
      userName: payload.user?.name ?? payload.user?.username,
      chatId: channel,
      messageId: String(payload.message?.ts ?? payload.container?.message_ts ?? ''),
      data: String(action.value ?? action.selected_option?.value ?? action.action_id ?? ''),
    }, async (text) => {
      if (text && channel) await this.call('chat.postEphemeral', { channel, user: userId, text });
    }, context);
  }

  protected get approvalPlatform() {
    return {
      name: 'slack',
      connect: async (): Promise<ApprovalPlatform> => new (await import('./slack-approval')).SlackQuestions(this),
    };
  }

  private onSlackEvent(event: any, context?: WebhookContext): void {
    if (event.type !== 'message' && event.type !== 'app_mention') return;
    // Subtypes are notices ("joined the channel") and edits, except for these two.
    if (event.subtype && !['thread_broadcast', 'file_share'].includes(event.subtype)) return;
    if (!event.user || event.bot_id || event.user === this.botUserId) return;
    const mention = `<@${this.botUserId}>`;
    const text: string = event.text ?? '';
    const isGroup = event.channel_type !== 'im';
    // A mention arrives as 'message' and as 'app_mention', with the same `ts`: it is answered once.
    this.receive({
      id: event.ts,
      chatId: event.channel,
      threadId: event.thread_ts ?? (isGroup && this.config.replyInThread ? event.ts : undefined),
      userId: event.user,
      text: unescapeSlack(text.split(mention).join('')).trim(),
      isGroup,
      mentioned: event.type === 'app_mention' || text.includes(mention),
      raw: event,
    }, context);
  }

  async send(chatId: ChatId, content: MessageContent, options: SendOptions = {}): Promise<SendResult> {
    const thread = options.metadata?.threadId;
    const sent = await this.call('chat.postMessage', {
      channel: chatId,
      ...(thread ? { thread_ts: thread } : {}),
      ...(typeof content === 'string' ? { text: withoutBroadcasts(content) } : content),
    });
    return new SendResult({ messageId: sent.ts, chatId: sent.channel ?? chatId });
  }

  async editMessage(chatId: ChatId, messageId: string, content: MessageContent): Promise<SendResult> {
    try {
      const body = typeof content === 'string' ? { text: withoutBroadcasts(this.formatMessage(content)) } : content;
      await this.call('chat.update', { channel: chatId, ts: messageId, ...body });
      return new SendResult({ messageId, chatId });
    } catch (error) {
      return this.classifyError(error);
    }
  }

  async deleteMessage(chatId: ChatId, messageId: string): Promise<boolean> {
    return this.call('chat.delete', { channel: chatId, ts: messageId }).then(() => true, () => false);
  }

  async getChatInfo(chatId: ChatId): Promise<Record<string, unknown>> {
    return (await this.call('conversations.info', { channel: chatId })).channel;
  }
}

/** Slack sends `&`, `<` and `>` in escaped form. */
function unescapeSlack(text: string): string {
  return text.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');
}

/** Text of a model must not notify a whole channel with `<!channel>` or `<!everyone>`. */
function withoutBroadcasts(text: string): string {
  return text.replace(/<!/g, '&lt;!');
}
