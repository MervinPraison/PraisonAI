/**
 * Put an agent on a chat platform.
 *
 * ```ts
 * import { Agent, Bot } from 'praisonai';
 *
 * const agent = new Agent({ instructions: 'You are a helpful assistant.' });
 * const bot = new Bot('telegram', { agent, ownerUserId: '123456789' }); // TELEGRAM_BOT_TOKEN is set
 * await bot.start();
 * ```
 *
 * Python parity: praisonai_bot/bots/bot.py and botos.py. The code of a platform
 * is loaded when its bot starts, so a program pays only for what it runs.
 */
import type { SendResult } from './base';
import type { BotAgent, BotStartOptions, BotStopOptions, ChatActionHandler, ChatBot, ChatBotOptions, ChatCommandHandler, ChatMessageHandler } from './chat-bot';
import type { DiscordBotOptions } from './discord';
import type { WebhookHandler } from './http';
import type { BotOSProtocol } from './protocols';
import type { SlackBotOptions } from './slack';
import type { TelegramBotOptions } from './telegram';
import type { WhatsAppBotOptions } from './whatsapp';
import { approversOf } from './approvals';
import { requireToolApproval } from './tool-approval';
import { setHidden } from '../utils/hidden';

export type { BotAgent, BotApprovalOptions, BotStartOptions, BotStopOptions, ChatAction, ChatActionHandler, ChatBotOptions, ChatCommandHandler, ChatMessageHandler, IncomingChatMessage } from './chat-bot';
export type { DiscordBotOptions } from './discord';
export type { WebhookContext, WebhookHandler } from './http';
export type { SlackBotOptions } from './slack';
export type { TelegramBotOptions } from './telegram';
export type { WhatsAppBotOptions } from './whatsapp';

/** The options of each built-in platform. */
export interface BotPlatforms {
  telegram: TelegramBotOptions;
  discord: DiscordBotOptions;
  slack: SlackBotOptions;
  whatsapp: WhatsAppBotOptions;
}

/** Makes the adapter of a platform. */
export type BotAdapterFactory = (options: any) => ChatBot | Promise<ChatBot>;

const adapters = new Map<string, BotAdapterFactory>([
  ['telegram', async (options) => new (await import('./telegram')).TelegramBot(options)],
  ['discord', async (options) => new (await import('./discord')).DiscordBot(options)],
  ['slack', async (options) => new (await import('./slack')).SlackChatBot(options)],
  ['whatsapp', async (options) => new (await import('./whatsapp')).WhatsAppBot(options)],
]);

/** Add a platform of your own, or replace a built-in one. Its adapter extends `ChatBot` from 'praisonai/bots/chat-bot'. */
export function registerBotPlatform(platform: string, factory: BotAdapterFactory): void {
  adapters.set(platform.toLowerCase(), factory);
}

/** Names that `new Bot(name)` accepts. */
export function listBotPlatforms(): string[] {
  return [...adapters.keys()].sort();
}

/** An agent on one chat platform. */
export class Bot<P extends string = string> {
  readonly platform: P;
  private declare options: ChatBotOptions;
  private declare loading: Promise<ChatBot> | undefined;
  private declare loaded: ChatBot | undefined;
  private declare readonly setup: Array<(bot: ChatBot) => void>;
  /** How often `stop()` was called. */
  private declare stops: number;

  constructor(platform: P, options: P extends keyof BotPlatforms ? BotPlatforms[P] : ChatBotOptions & Record<string, unknown> = {} as any) {
    this.platform = platform.toLowerCase() as P;
    if (!adapters.has(this.platform)) {
      throw new Error(`Unknown bot platform '${platform}'. Available: ${listBotPlatforms().join(', ')}. Add one with registerBotPlatform().`);
    }
    const { agent, routes } = options as ChatBotOptions;
    requireToolApproval(options as ChatBotOptions, approversOf(this.platform, options as ChatBotOptions).length > 0, agent, routes?.dm, routes?.group);
    setHidden(this, { options, loading: undefined, loaded: undefined, setup: [], stops: 0 });
  }

  /** The adapter of the platform, for calls that only this platform has. */
  adapter(): Promise<ChatBot> {
    this.loading ??= Promise.resolve(adapters.get(this.platform)!(this.options)).then((bot) => {
      this.setup.forEach((apply) => apply(bot));
      return (this.loaded = bot);
    }).catch((error) => {
      this.loading = undefined; // another agent may do
      throw error;
    });
    return this.loading;
  }

  private configure(apply: (bot: ChatBot) => void): this {
    if (this.loaded) apply(this.loaded);
    else this.setup.push(apply);
    return this;
  }

  get isRunning(): boolean {
    return this.loaded?.isRunning ?? false;
  }

  /** The port of the webhook server, once started. */
  get port(): number | undefined {
    return this.loaded?.port;
  }

  /** Go online. Resolves once the bot receives messages. */
  async start(options?: BotStartOptions): Promise<void> {
    const { stops } = this;
    const bot = await this.adapter();
    if (stops === this.stops) await bot.start(options); // Else it was stopped while its code was loaded.
  }

  /** Start, and wait until the bot is stopped or Ctrl+C is pressed. */
  async run(): Promise<void> {
    const { stops } = this;
    const bot = await this.adapter();
    if (stops === this.stops) await bot.run();
  }

  /** Go offline. Answers being written are cancelled, unless `answers` is `'finish'`. */
  async stop(options?: BotStopOptions): Promise<void> {
    this.stops++;
    await this.loaded?.stop(options);
  }

  /** Whether an agent was given. */
  get hasAgent(): boolean {
    return this.options.agent !== undefined;
  }

  /** Give the bot its agent, or another one. `routes`, when given, replaces the agents for direct messages and groups. */
  setAgent(agent: BotAgent, routes?: ChatBotOptions['routes']): this {
    requireToolApproval(this.options, approversOf(this.platform, this.options).length > 0, agent, ...Object.values(routes ?? {}));
    this.options = { ...this.options, agent, ...(routes && { routes }) };
    return this.configure((bot) => bot.setAgent(this.options.agent!, routes));
  }

  /**
   * Let in only whom `other` lets in as well, until it is called without one.
   * @internal For a bot whose successor cannot start.
   */
  limitTo(other?: Bot): void {
    this.configure((bot) => bot.limitTo(other?.options));
  }

  /** Answer messages yourself, before the agent sees them. */
  onMessage(handler: ChatMessageHandler): this {
    return this.configure((bot) => bot.onMessage(handler));
  }

  /** Be told when somebody presses a button that the bot put below a message. */
  onAction(handler: ChatActionHandler): this {
    return this.configure((bot) => bot.onAction(handler));
  }

  /** Add a command: `bot.registerCommand('ping', () => 'pong', 'Check the bot')`. */
  registerCommand(name: string, handler: ChatCommandHandler, description = '', usage: string | null = null): this {
    return this.configure((bot) => bot.registerCommand(name, handler, description, usage));
  }

  /** Write to a chat without being asked. */
  async sendMessage(chatId: string | number, text: string): Promise<SendResult> {
    return (await this.adapter()).deliver(chatId, text, { typing: false });
  }

  /**
   * The webhook as a `Request` to `Response` function, for a route of your own
   * app instead of `start()`. Telegram, Slack and WhatsApp have one.
   *
   * ```ts
   * import { after } from 'next/server';
   * export const POST = (request: Request) => bot.webhook(request, { waitUntil: after });
   * ```
   */
  readonly webhook: WebhookHandler = async (request, context) => {
    const bot = await this.adapter();
    if (!bot.webhook) throw new Error(`${this.platform} does not send messages by webhook. Use bot.start().`);
    return bot.webhook(request, context);
  };
}

export interface BotOSOptions {
  /** Bots you made. One without an agent gets `agent`. */
  bots?: Bot[];
  agent?: BotAgent;
  /** Shortcut: one bot for each name, with its token from the environment. */
  platforms?: string[];
}

/** Several bots that start and stop together. */
export class BotOS implements BotOSProtocol {
  private readonly bots = new Map<string, Bot>();
  private declare readonly agent: BotAgent | undefined;

  constructor(options: BotOSOptions = {}) {
    setHidden(this, { agent: options.agent });
    for (const bot of options.bots ?? []) this.addBot(bot);
    for (const platform of options.platforms ?? []) {
      if (!this.bots.has(platform.toLowerCase())) this.addBot(new Bot(platform, { agent: options.agent }));
    }
  }

  get isRunning(): boolean {
    return [...this.bots.values()].some((bot) => bot.isRunning);
  }

  /** Start all bots. When one cannot start, the others keep running and the error says which one failed. */
  async start(): Promise<void> {
    const bots = [...this.bots.values()];
    const results = await Promise.allSettled(bots.map((bot) => bot.start()));
    const failed = results.flatMap((result, i) => (result.status === 'rejected' ? [`${bots[i].platform}: ${result.reason?.message ?? result.reason}`] : []));
    if (failed.length) throw new Error(`${failed.length} of ${bots.length} bots did not start. ${failed.join(' ')}`);
  }

  async stop(): Promise<void> {
    await Promise.all([...this.bots.values()].map((bot) => bot.stop()));
  }

  /** One bot for each platform; a second one replaces the first. */
  addBot(bot: Bot): void {
    if (this.agent && !bot.hasAgent) bot.setAgent(this.agent);
    this.bots.set(bot.platform, bot);
  }

  listBots(): string[] {
    return [...this.bots.keys()];
  }

  removeBot(platform: string): boolean {
    return this.bots.delete(platform.toLowerCase());
  }

  getBot(platform: string): Bot | null {
    return this.bots.get(platform.toLowerCase()) ?? null;
  }
}
