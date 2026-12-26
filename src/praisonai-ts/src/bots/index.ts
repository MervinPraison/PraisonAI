/**
 * Bots module for the PraisonAI TypeScript SDK.
 *
 * Python parity: praisonaiagents/bots (protocols.py, base.py, config.py).
 *
 * Contracts, capability descriptors and the inheritable
 * {@link BasePlatformAdapter} for messaging-platform adapters. {@link Bot} runs
 * an agent on Telegram, Discord, Slack or WhatsApp; the code of a platform is
 * loaded when its bot starts.
 */

export * from './protocols';
// (RunStatus is re-exported from the package root as BotRunStatus.)
export * from './base';
export * from './config';
export * from './bot';
export {
  DiscordApproval, SlackApproval, TelegramApproval,
  type DiscordApprovalOptions, type SlackApprovalOptions, type TelegramApprovalOptions,
} from './approvals';
