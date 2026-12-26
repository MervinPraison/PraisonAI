/**
 * Ask a person in a chat before a tool runs, with the buttons "Approve" and "Deny":
 * in Telegram, Slack or Discord.
 *
 * ```ts
 * import { Agent, TelegramApproval, setApprovalBackend } from 'praisonai';
 *
 * setApprovalBackend(new TelegramApproval({ chatId: '123456789' })); // TELEGRAM_BOT_TOKEN is set
 * const agent = new Agent({ instructions: 'You tidy up.', tools: [deleteFile], approval: true });
 * ```
 *
 * Only a press of "Approve" by a person who may decide runs the tool. No answer in
 * time, a cancelled run and a message that cannot be sent all count as no.
 *
 * Python parity: praisonai_bot/bots/_{telegram,slack,discord}_approval.py. This file is part of the
 * main entry, so it holds only the settings; the rest is loaded with the first question.
 */
import type { ApprovalBackend, ApprovalBackendDecision, ApprovalBackendRequest } from '../approval/backends';
import { setHidden } from '../utils/hidden';
import { Logger } from '../utils/logger';
import type { Bot } from './bot';
import type { ApprovalDesk, ApprovalPlatform } from './chat-approval';
import type { BotApprovalOptions, ChatActionHandler, ChatBot } from './chat-bot';
import type { BotConfigOptions } from './config';
import type { DiscordBot } from './discord';
import type { SlackChatBot } from './slack';
import type { TelegramBot } from './telegram';

/** What a button of a question carries. */
export const APPROVAL_DATA = /^(approve|deny):([0-9a-f]{32})$/;
export const NOT_AUTHORIZED = 'You are not authorized to approve this action.';
export const NOT_OPEN = 'This request is no longer open.';
export const DEFAULT_TIMEOUT = 300;

const approvalHandlers = new WeakSet<ChatActionHandler>();
/** Marks `handler` as the one that answers questions for approval: a press on one reaches it before the handlers of the program. */
export function forApprovals(handler: ChatActionHandler): ChatActionHandler {
  approvalHandlers.add(handler);
  return handler;
}
/** Those that `action` goes to, the first one first. */
export function handlersFor(data: string, handlers: ChatActionHandler[]): ChatActionHandler[] {
  if (!APPROVAL_DATA.test(data)) return handlers;
  return [...handlers.filter((one) => approvalHandlers.has(one)), ...handlers.filter((one) => !approvalHandlers.has(one))];
}

/**
 * The ids of a list or of an environment variable, or undefined when neither is
 * set. One that is set but names nobody is an error: it must not mean "no limit".
 */
export function readApprovers(given: string[] | string | undefined, env: string, who: string): string[] | undefined {
  const from = given ?? process.env[env];
  if (from === undefined || from === null) return undefined;
  const ids = [from].flat().flatMap((one) => String(one ?? '').split(',')).map((id) => id.trim()).filter((id) => id && !id.startsWith('${'));
  if (!ids.length) throw new Error(`${who}: ${given === undefined || given === null ? env : 'allowedApprovers'} is set but names nobody. Is an environment variable not set?`);
  return ids;
}

/** Whether `userId` is in `ids`, which may be written with the platform in front, as in `telegram:123`. */
export function isApprover(platform: string, userId: string, ids: readonly string[]): boolean {
  const key = (id: string) => String(id).trim().replace(new RegExp(`^${platform}:`, 'i'), '').toLowerCase();
  return key(userId) !== '' && ids.some((id) => key(id) === key(userId));
}

/** Platforms whose bots ask in the chat. */
const ASK_IN_CHAT = ['telegram', 'slack', 'discord'];

/** The id of the one person whose private chat with the bot `chatId` is, when it says so. Python parity: `_OWN_CHAT`. */
function ownerOfChat(platform: string, chatId = ''): string[] | undefined {
  const own = platform === 'telegram' ? /^\d+$/ : platform === 'slack' ? /^[UW][A-Z0-9]+$/ : undefined;
  return own?.test(chatId) ? [chatId] : undefined;
}

/**
 * Who may answer when a bot with these settings asks in the chat before a tool runs.
 * Nobody means that it does not or cannot ask.
 */
export function approversOf(platform: string | undefined, { config, approvals, ...own }: {
  config?: BotConfigOptions; approvals?: BotApprovalOptions; autoApproveTools?: boolean; ownerUserId?: string | null;
}): string[] {
  const { autoApproveTools = config?.autoApproveTools ?? true, ownerUserId = config?.ownerUserId } = own;
  if (!platform || !ASK_IN_CHAT.includes(platform) || (!approvals && autoApproveTools === true)) return [];
  return readApprovers(approvals?.allowedApprovers, `${platform.toUpperCase()}_APPROVERS`, `The ${platform} bot`)
    ?? (ownerUserId ? [ownerUserId] : ownerOfChat(platform, approvals?.chatId) ?? []);
}

export function checkTimeout(seconds: number, who: string): number {
  if (!(seconds > 0)) throw new Error(`${who}: timeout must be more than 0 seconds.`);
  return seconds;
}

interface Settings {
  /** The class, for messages. */
  name: string;
  platform: string;
  chatId: string;
  approvers: string[];
  timeout: number;
  bot?: Bot | ChatBot;
}

/** What the approval classes of all platforms share. */
abstract class ChatApproval implements ApprovalBackend {
  private declare readonly settings: Settings;
  private declare desk: Promise<ApprovalDesk> | undefined;

  protected constructor(settings: Settings) {
    const { name, platform, bot, timeout } = settings;
    checkTimeout(timeout, name);
    if (bot && bot.platform !== platform) throw new Error(`${name} needs a ${platform} bot, not ${bot.platform}.`);
    setHidden(this, { settings, desk: undefined });
    bot?.onAction(forApprovals(async (action) => (await this.desk)?.press(action)));
  }

  /** The platform to ask on: over the bot that runs already, or over a connection of its own. */
  protected abstract connect(): Promise<ApprovalPlatform>;

  async requestApproval(request: ApprovalBackendRequest): Promise<ApprovalBackendDecision> {
    const { platform, chatId, approvers, timeout } = this.settings;
    if (!this.desk) {
      this.desk = Promise.all([import('./chat-approval'), this.connect()]).then(([{ ApprovalDesk }, connected]) => new ApprovalDesk(connected, timeout));
      this.desk.catch(() => (this.desk = undefined));
    }
    let desk: ApprovalDesk;
    try {
      desk = await this.desk;
    } catch (error) {
      const why = `${this.settings.name} cannot ask: ${(error as Error)?.message ?? error}`;
      void Logger.warnAlways(`${why} The tool does not run.`);
      return this.refuse(why);
    }
    return desk.ask(request, { chatId, mayDecide: (userId) => isApprover(platform, userId, approvers) });
  }

  /** A chat cannot be asked synchronously: this always refuses. */
  requestApprovalSync(): ApprovalBackendDecision {
    return this.refuse(`${this.settings.name} cannot be asked synchronously; use requestApproval().`);
  }

  private refuse(reason: string): ApprovalBackendDecision {
    return {
      approved: false, reason, modifiedArgs: {}, approver: null, metadata: {}, scope: 'once', scopePattern: null, feedback: null,
    };
  }
}

/** The adapter behind `bot`, which may be a `Bot` or the adapter itself. */
async function adapterOf<T extends ChatBot>(bot: Bot | T): Promise<T> {
  return ('adapter' in bot ? await bot.adapter() : bot) as T;
}

/** A setting from the options or the environment. */
function need(name: string, option: string, value: string | undefined, env: string): string {
  const found = String(value ?? process.env[env] ?? '').trim();
  if (!found) throw new Error(`${name} needs ${option}. Pass it as an option or set ${env}.`);
  return found;
}

export interface TelegramApprovalOptions {
  /**
   * Token of a bot that nothing else runs. Its presses are read while a question is
   * open, which also drops messages that wait for it. Default: `TELEGRAM_BOT_TOKEN`. Not needed with `bot`.
   */
  token?: string;
  /** The bot that runs already. Two readers of one token take each other's messages. */
  bot?: Bot | TelegramBot;
  /** Where to ask. Default: `TELEGRAM_CHAT_ID`. */
  chatId?: string;
  /** Seconds until a question without an answer counts as no. Default: 300. */
  timeout?: number;
  /** User ids that may decide. Default: `TELEGRAM_APPROVERS`, separated by commas; in a private chat its owner. */
  allowedApprovers?: string[];
  /** Your own Bot API server. Default: https://api.telegram.org */
  apiUrl?: string;
}

/** Ask in Telegram: `setApprovalBackend(new TelegramApproval({ bot, chatId: '123456789' }))`. */
export class TelegramApproval extends ChatApproval {
  private declare readonly options: TelegramApprovalOptions;

  constructor(options: TelegramApprovalOptions = {}) {
    const name = 'TelegramApproval';
    const chatId = need(name, 'chatId', options.chatId, 'TELEGRAM_CHAT_ID');
    const token = options.bot ? undefined : need(name, 'token or bot', options.token, 'TELEGRAM_BOT_TOKEN');
    // Groups have a negative id or a name.
    const approvers = readApprovers(options.allowedApprovers, 'TELEGRAM_APPROVERS', name) ?? ownerOfChat('telegram', chatId);
    if (!approvers) throw new Error(`${name} needs allowedApprovers in a group: every member could approve.`);
    super({ name, platform: 'telegram', chatId, approvers, timeout: options.timeout ?? DEFAULT_TIMEOUT, bot: options.bot as Bot | ChatBot | undefined });
    setHidden(this, { options: { ...options, token } });
  }

  protected async connect(): Promise<ApprovalPlatform> {
    const { bot, token, apiUrl } = this.options;
    const { TelegramQuestions } = await import('./telegram-approval');
    if (bot) return new TelegramQuestions(await adapterOf<TelegramBot>(bot));
    const { TelegramBot: Adapter } = await import('./telegram');
    return new TelegramQuestions(new Adapter({ token, apiUrl }), true);
  }
}

export interface SlackApprovalOptions {
  /** Bot token (`xoxb-...`) of an app that nothing else runs. Default: `SLACK_BOT_TOKEN`. Not needed with `bot`. */
  token?: string;
  /** App-level token (`xapp-...`) to read the presses over Socket Mode. Default: `SLACK_APP_TOKEN`. Not needed with `bot`. */
  appToken?: string;
  /** The bot that runs already. Slack sends each press to only one of the programs that listen. */
  bot?: Bot | SlackChatBot;
  /** Where to ask: the id or name of a channel, or a user id for a direct message. Default: `SLACK_CHANNEL`. */
  channel?: string;
  /** Seconds until a question without an answer counts as no. Default: 300. */
  timeout?: number;
  /** User ids that may decide. Default: `SLACK_APPROVERS`, separated by commas; in a direct message its user. */
  allowedApprovers?: string[];
  /** Default: https://slack.com/api */
  apiUrl?: string;
}

/**
 * Ask in Slack: `setApprovalBackend(new SlackApproval({ bot, channel: 'C0123', allowedApprovers: ['U0123'] }))`.
 * Turn on "Interactivity" in the settings of the Slack app, or a press never arrives.
 */
export class SlackApproval extends ChatApproval {
  private declare readonly options: SlackApprovalOptions;

  constructor(options: SlackApprovalOptions = {}) {
    const name = 'SlackApproval';
    const channel = need(name, 'channel', options.channel, 'SLACK_CHANNEL');
    const token = options.bot ? undefined : need(name, 'token or bot', options.token, 'SLACK_BOT_TOKEN');
    const appToken = options.bot ? undefined : need(name, 'appToken or bot', options.appToken, 'SLACK_APP_TOKEN');
    const approvers = readApprovers(options.allowedApprovers, 'SLACK_APPROVERS', name) ?? ownerOfChat('slack', channel);
    if (!approvers) throw new Error(`${name} needs allowedApprovers in a channel: every member could approve.`);
    super({ name, platform: 'slack', chatId: channel, approvers, timeout: options.timeout ?? DEFAULT_TIMEOUT, bot: options.bot as Bot | ChatBot | undefined });
    setHidden(this, { options: { ...options, token, appToken } });
  }

  protected async connect(): Promise<ApprovalPlatform> {
    const { bot, token, appToken, apiUrl } = this.options;
    const { SlackQuestions } = await import('./slack-approval');
    if (bot) return new SlackQuestions(await adapterOf<SlackChatBot>(bot));
    const { SlackChatBot: Adapter } = await import('./slack');
    return new SlackQuestions(new Adapter({ token, appToken, apiUrl, mode: 'polling' }), true);
  }
}

export interface DiscordApprovalOptions {
  /** Token of a bot that nothing else runs. Default: `DISCORD_BOT_TOKEN`. Not needed with `bot`. */
  token?: string;
  /** The bot that runs already. */
  bot?: Bot | DiscordBot;
  /** The channel to ask in. Default: `DISCORD_CHANNEL_ID`. */
  channelId?: string;
  /** Seconds until a question without an answer counts as no. Default: 300. */
  timeout?: number;
  /** User ids that may decide. Default: `DISCORD_APPROVERS`, separated by commas. One of the two is needed. */
  allowedApprovers?: string[];
  /** Default: https://discord.com/api/v10 */
  apiUrl?: string;
}

/**
 * Ask in Discord: `setApprovalBackend(new DiscordApproval({ bot, channelId: '123', allowedApprovers: ['456'] }))`.
 * Leave the "Interactions Endpoint URL" of the app empty, or a press never arrives.
 */
export class DiscordApproval extends ChatApproval {
  private declare readonly options: DiscordApprovalOptions;

  constructor(options: DiscordApprovalOptions = {}) {
    const name = 'DiscordApproval';
    const channelId = need(name, 'channelId', options.channelId, 'DISCORD_CHANNEL_ID');
    const token = options.bot ? undefined : need(name, 'token or bot', options.token, 'DISCORD_BOT_TOKEN');
    const approvers = readApprovers(options.allowedApprovers, 'DISCORD_APPROVERS', name);
    if (!approvers) throw new Error(`${name} needs allowedApprovers: every member of the channel could approve.`);
    super({ name, platform: 'discord', chatId: channelId, approvers, timeout: options.timeout ?? DEFAULT_TIMEOUT, bot: options.bot as Bot | ChatBot | undefined });
    setHidden(this, { options: { ...options, token } });
  }

  protected async connect(): Promise<ApprovalPlatform> {
    const { bot, token, apiUrl } = this.options;
    const { DiscordQuestions } = await import('./discord-approval');
    if (bot) return new DiscordQuestions(await adapterOf<DiscordBot>(bot));
    const { DiscordBot: Adapter } = await import('./discord');
    return new DiscordQuestions(new Adapter({ token, apiUrl }), true);
  }
}
