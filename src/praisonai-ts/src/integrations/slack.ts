/**
 * Slack Integration
 * 
 * Provides Slack bot adapters for building AI-powered Slack bots.
 */

import * as crypto from 'crypto';
import type { SlackBotOptions, SlackChatBot } from '../bots/slack';
import { setHidden } from '../utils/hidden';

export interface SlackConfig extends Omit<SlackBotOptions, 'token' | 'appToken' | 'signingSecret' | 'mode'> {
  /** Slack Bot Token (xoxb-...) */
  botToken: string;
  /** Slack App Token for Socket Mode (xapp-...) */
  appToken?: string;
  /** Slack Signing Secret for webhook verification */
  signingSecret?: string;
  /** Enable Socket Mode (default: false, uses webhooks) */
  socketMode?: boolean;
}

export interface SlackMessage {
  /** Channel ID */
  channel: string;
  /** User ID */
  user: string;
  /** Message text */
  text: string;
  /** Thread timestamp (for replies) */
  threadTs?: string;
  /** Message timestamp */
  ts: string;
  /** Bot ID (if from a bot) */
  botId?: string;
}

export interface SlackResponse {
  /** Response text */
  text: string;
  /** Blocks for rich formatting */
  blocks?: any[];
  /** Thread timestamp (to reply in thread) */
  threadTs?: string;
  /** Unfurl links */
  unfurlLinks?: boolean;
  /** Unfurl media */
  unfurlMedia?: boolean;
}

export interface SlackEventHandler {
  /** Handle a message event */
  onMessage: (message: SlackMessage) => Promise<SlackResponse | null>;
  /** Handle an app mention event */
  onAppMention?: (message: SlackMessage) => Promise<SlackResponse | null>;
  /** Handle a reaction added event */
  onReactionAdded?: (event: any) => Promise<void>;
}

/**
 * Create a Slack bot.
 *
 * @example An agent that answers in Slack
 * ```typescript
 * import { Agent, createSlackBot } from 'praisonai';
 *
 * const bot = createSlackBot({
 *   botToken: process.env.SLACK_BOT_TOKEN!,
 *   appToken: process.env.SLACK_APP_TOKEN!,
 *   socketMode: true,
 *   agent: new Agent({ instructions: 'You are a helpful Slack bot' }),
 *   unknownUserPolicy: 'allow', // everyone in the workspace; or list allowedUsers
 * });
 * await bot.start();
 * ```
 *
 * @example Your own handler, with a webhook
 * ```typescript
 * const bot = createSlackBot({
 *   botToken: process.env.SLACK_BOT_TOKEN!,
 *   signingSecret: process.env.SLACK_SIGNING_SECRET!
 * });
 *
 * bot.onMessage(async (message) => ({ text: `You said ${message.text}`, threadTs: message.ts }));
 *
 * // Slack sends events to https://your-host/slack/events
 * await bot.listen(3000);
 * ```
 */
export function createSlackBot(config: SlackConfig): SlackBot {
  return new SlackBot(config);
}

const EVENTS_PATH = '/slack/events';

/**
 * Slack bot with handlers for messages, mentions and reactions, or with an
 * `agent` that answers by itself. `new Bot('slack')` is the same bot with the
 * options every platform shares.
 */
export class SlackBot {
  private config!: SlackConfig;
  private messageHandler?: (message: SlackMessage) => Promise<SlackResponse | null>;
  private mentionHandler?: (message: SlackMessage) => Promise<SlackResponse | null>;
  private reactionHandler?: (event: any) => Promise<void>;
  private declare bot: Promise<SlackChatBot> | undefined;

  constructor(config: SlackConfig) {
    setHidden(this, { config, bot: undefined });
  }

  /**
   * Set the message handler. With an `agent`, a handler that returns null leaves the message to it.
   */
  onMessage(handler: (message: SlackMessage) => Promise<SlackResponse | null>): this {
    this.messageHandler = handler;
    return this;
  }

  /**
   * Set the app mention handler.
   */
  onAppMention(handler: (message: SlackMessage) => Promise<SlackResponse | null>): this {
    this.mentionHandler = handler;
    return this;
  }

  /**
   * Set the reaction handler.
   */
  onReactionAdded(handler: (event: any) => Promise<void>): this {
    this.reactionHandler = handler;
    return this;
  }

  /** The adapter that talks to Slack, made on first use. */
  private adapter(port?: number): Promise<SlackChatBot> {
    this.bot ??= import('../bots/slack').then(({ SlackChatBot }) => {
      const { botToken, socketMode, ...options } = this.config;
      const bot = new SlackChatBot({
        // Every request is signed, so the server may listen on all addresses.
        webhookHost: '0.0.0.0', webhookPath: EVENTS_PATH, webhookPort: port ?? 3000,
        ...options, token: botToken, mode: socketMode ? 'ws' : 'webhook',
      });
      bot.onEvent = (event) => this.handle(bot, event);
      return bot;
    });
    return this.bot;
  }

  /** Give an event to the handler that asked for it. True when the agent should not see it. */
  private async handle(bot: SlackChatBot, event: any): Promise<boolean> {
    if (event.type === 'reaction_added' && this.reactionHandler) {
      await this.reactionHandler(event);
      return true;
    }
    const handler = event.type === 'message' ? this.messageHandler : event.type === 'app_mention' ? this.mentionHandler : undefined;
    // Skip bots, and notices such as "joined the channel" or an edit.
    const written = !event.bot_id && (!event.subtype || ['thread_broadcast', 'file_share'].includes(event.subtype));
    if (!handler || !written) return !this.config.agent;
    const response = await handler({
      channel: event.channel, user: event.user, text: event.text || '', threadTs: event.thread_ts, ts: event.ts,
    });
    if (!response) return !this.config.agent;
    await bot.call('chat.postMessage', postParams(event.channel, response.text, { ...response, threadTs: response.threadTs || event.ts }));
    return true;
  }

  /**
   * Start the bot: with Socket Mode, or as a webhook server on port 3000.
   */
  async start(): Promise<void> {
    if (!this.config.socketMode) return this.listen();
    await (await this.adapter()).start();
    console.log('⚡️ Slack bot is running in Socket Mode');
  }

  /**
   * Start webhook server. Slack sends events to `/slack/events`.
   */
  async listen(port: number = this.config.webhookPort ?? 3000): Promise<void> {
    const bot = await this.adapter(port);
    await bot.start();
    console.log(`⚡️ Slack bot is running on port ${bot.port ?? port}`);
  }

  /** The port of the webhook server, once it runs. */
  async port(): Promise<number | undefined> {
    return (await this.bot)?.port;
  }

  /**
   * Stop the bot.
   */
  async stop(): Promise<void> {
    await (await this.bot)?.stop();
  }

  /**
   * Send a message to a channel.
   */
  async sendMessage(channel: string, text: string, options?: Partial<SlackResponse>): Promise<void> {
    await (await this.adapter()).call('chat.postMessage', postParams(channel, text, options));
  }

  /**
   * Get an Express middleware for webhook handling. It answers `/slack/events`
   * and must come before `express.json()`: Slack signs the body as it was sent.
   */
  getExpressMiddleware(): any {
    return async (req: any, res: any, next: any) => {
      try {
        const path = String(req.originalUrl ?? req.url).split('?')[0];
        if (!path.endsWith(EVENTS_PATH)) return next?.();
        const rawBody = req.rawBody?.toString() ?? (Buffer.isBuffer(req.body) ? req.body.toString() : undefined);
        if (rawBody === undefined && req.body !== undefined && req.readableEnded) {
          throw new Error('The Slack middleware needs the body as it was sent. Add it before express.json().');
        }
        const [bot, { answerNodeRequest }] = await Promise.all([this.adapter(), import('../bots/http')]);
        await answerNodeRequest(bot.webhook, req, res, rawBody);
      } catch (error) {
        if (!next) throw error;
        next(error);
      }
    };
  }
}

function postParams(channel: string, text: string, options: Partial<SlackResponse> = {}): Record<string, unknown> {
  const { blocks, threadTs, unfurlLinks, unfurlMedia } = options;
  return { channel, text, blocks, thread_ts: threadTs, unfurl_links: unfurlLinks, unfurl_media: unfurlMedia };
}

/** Slack asks receivers to ignore requests more than five minutes old. */
const SLACK_MAX_AGE_SECONDS = 60 * 5;

/**
 * Verify Slack request signature. Returns false, and never throws, for a
 * missing or malformed value, a wrong signature, or a timestamp more than five
 * minutes away from this machine's clock.
 */
export function verifySlackSignature(
  signingSecret: string,
  signature: string,
  timestamp: string,
  body: string
): boolean {
  if (!signingSecret || typeof signature !== 'string' || !/^\d+$/.test(String(timestamp))) return false;
  if (Math.abs(Date.now() / 1000 - Number(timestamp)) > SLACK_MAX_AGE_SECONDS) return false;

  const baseString = `v0:${timestamp}:${body}`;
  const hmac = crypto.createHmac('sha256', signingSecret);
  hmac.update(baseString);
  const computedSignature = `v0=${hmac.digest('hex')}`;
  const received = Buffer.from(signature);
  const expected = Buffer.from(computedSignature);
  return received.length === expected.length && crypto.timingSafeEqual(received, expected);
}

/**
 * Parse Slack message text to extract mentions and links.
 */
export function parseSlackMessage(text: string): {
  mentions: string[];
  links: string[];
  cleanText: string;
} {
  const mentions: string[] = [];
  const links: string[] = [];
  
  // Extract user mentions <@U123456>
  const mentionRegex = /<@([A-Z0-9]+)>/g;
  let match;
  while ((match = mentionRegex.exec(text)) !== null) {
    mentions.push(match[1]);
  }
  
  // Extract links <http://...|label>
  const linkRegex = /<(https?:\/\/[^|>]+)(?:\|[^>]+)?>/g;
  while ((match = linkRegex.exec(text)) !== null) {
    links.push(match[1]);
  }
  
  // Clean text (remove mentions and format links)
  const cleanText = text
    .replace(/<@[A-Z0-9]+>/g, '')
    .replace(/<(https?:\/\/[^|>]+)(?:\|([^>]+))?>/g, '$2 ($1)')
    .trim();
  
  return { mentions, links, cleanText };
}
