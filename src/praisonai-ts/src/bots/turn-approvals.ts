/**
 * The `approvals` and `autoApproveTools: false` of a bot: while one of its turns
 * runs, tools that need an approval are asked about in the chat. That holds for
 * every agent the turn uses, also after a handoff and in a team.
 */
import { AsyncLocalStorage } from 'async_hooks';
import { createDefaultApprovalManager } from '../agent/features/approval-gate';
import { openTurns, type TurnApproval } from '../ai/tool-approval';
import { approvalHandlerFromBackend, type ApprovalBackendDecision, type ApprovalBackendRequest } from '../approval/backends';
import { redactError } from '../observability/redact';
import { Logger } from '../utils/logger';
import { checkTimeout, DEFAULT_TIMEOUT, forApprovals, isApprover } from './approvals';
import { ApprovalDesk, refused, type ApprovalPlace, type ApprovalPlatform } from './chat-approval';
import type { BotApprovalOptions, ChatBot, IncomingChatMessage } from './chat-bot';

export interface BotApprovalSettings {
  approvals?: BotApprovalOptions;
  /** Who may answer; at least one. */
  approvers: string[];
  directChat(userId: string): Promise<string>;
  /** False for somebody whom changed settings no longer name, while this bot runs on because its successor cannot start. */
  mayStill(userId: string): boolean;
}

export class BotApprovals {
  private readonly name: string;
  private readonly desk: ApprovalDesk;
  private readonly gate = createDefaultApprovalManager();

  constructor(bot: ChatBot, platform: ApprovalPlatform, private readonly settings: BotApprovalSettings) {
    this.name = bot.platform;
    const desk = new ApprovalDesk(platform, checkTimeout(settings.approvals?.timeout ?? DEFAULT_TIMEOUT, `The ${this.name} bot`));
    this.desk = desk;
    bot.onAction(forApprovals((action) => desk.press(action)));
  }

  /** Run a turn whose tools ask in the chat of `message`; with `askAll`, every tool does. */
  async during<T>(message: IncomingChatMessage, askAll: boolean, run: () => Promise<T>, signal: AbortSignal): Promise<T> {
    let over = false;
    const live = () => !over && !signal.aborted;
    const ask = approvalHandlerFromBackend({
      requestApproval: (request) => this.ask(request, message, live),
      requestApprovalSync: () => refused('A chat cannot be asked synchronously.'),
    });
    try {
      // Stays on after the turn, unlike `createAsyncStore()`: what a tool left running has to find that its turn is over.
      return await openTurns(() => new AsyncLocalStorage<TurnApproval>()).run({ ask, isDefault: !this.settings.approvals, gate: askAll ? this.gate : undefined }, run);
    } finally {
      over = true;
    }
  }

  private async ask(request: ApprovalBackendRequest, message: IncomingChatMessage, live: () => boolean): Promise<ApprovalBackendDecision> {
    const { approvers } = this.settings;
    const mayDecide = (userId: string) => isApprover(this.name, userId, approvers) && this.settings.mayStill(userId);
    let place: Pick<ApprovalPlace, 'chatId' | 'threadId'>;
    if (this.settings.approvals?.chatId) place = { chatId: String(this.settings.approvals.chatId) };
    else if (message.isGroup || mayDecide(message.userId)) place = { chatId: message.chatId, threadId: message.threadId };
    // Nobody in this private chat may answer, so somebody who may is asked directly.
    else {
      try {
        place = { chatId: await this.settings.directChat(approvers[0].replace(new RegExp(`^${this.name}:`, 'i'), '')) };
      } catch (error) {
        void Logger.warnAlways(`${this.name} bot: the person who may approve cannot be asked, so the tool does not run:`, redactError(error));
        return refused('The person who may approve cannot be asked.', 'The request for approval could not be asked.');
      }
    }
    return this.desk.ask(request, { ...place, from: message.userName ? `${message.userName} (${message.userId})` : message.userId, mayDecide, live });
  }
}
