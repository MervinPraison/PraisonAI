/**
 * Ask a person in a chat before a tool runs, with the buttons "Approve" and "Deny".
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
 * Python parity: praisonai_bot/bots/_telegram_approval.py. This file is part of the
 * main entry, so it holds only the settings; the rest is loaded with the first question.
 */
import type { ApprovalBackend, ApprovalBackendDecision, ApprovalBackendRequest } from '../approval/backends';
import { setHidden } from '../utils/hidden';
import { Logger } from '../utils/logger';
import type { Bot } from './bot';
import type { ApprovalDesk, ApprovalPlatform } from './chat-approval';
import type { BotApprovalOptions, ChatBot } from './chat-bot';
import type { BotConfigOptions } from './config';
import type { TelegramBot } from './telegram';

/** What a button of a question carries. */
export const APPROVAL_DATA = /^(approve|deny):([0-9a-f]{32})$/;
export const NOT_AUTHORIZED = 'You are not authorized to approve this action.';
export const NOT_OPEN = 'This request is no longer open.';
export const DEFAULT_TIMEOUT = 300;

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
const ASK_IN_CHAT = ['telegram'];

/**
 * Who may answer when a bot with these settings asks in the chat before a tool runs.
 * Nobody means that it does not or cannot ask.
 */
export function approversOf(platform: string | undefined, { config, approvals, ...own }: {
  config?: BotConfigOptions; approvals?: BotApprovalOptions; autoApproveTools?: boolean; ownerUserId?: string | null; allowedUsers?: string[];
}): string[] {
  const { autoApproveTools = config?.autoApproveTools ?? true, ownerUserId = config?.ownerUserId, allowedUsers = config?.allowedUsers ?? [] } = own;
  if (!platform || !ASK_IN_CHAT.includes(platform) || (!approvals && autoApproveTools === true)) return [];
  // The id of a private chat in Telegram is that of its owner.
  const inOwnChat = platform === 'telegram' && /^\d+$/.test(approvals?.chatId ?? '') ? [approvals!.chatId!] : undefined;
  return readApprovers(approvals?.allowedApprovers, `${platform.toUpperCase()}_APPROVERS`, `The ${platform} bot`)
    ?? inOwnChat ?? (ownerUserId ? [ownerUserId] : allowedUsers);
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
    bot?.onAction(async (action) => (await this.desk)?.press(action));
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
    // The id of a private chat is that of its owner; groups have a negative one or a name.
    const approvers = readApprovers(options.allowedApprovers, 'TELEGRAM_APPROVERS', name) ?? (/^\d+$/.test(chatId) ? [chatId] : undefined);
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
