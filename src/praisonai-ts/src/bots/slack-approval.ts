/** Approval questions in Slack, as Block Kit messages (https://docs.slack.dev/block-kit). */
import { readWith, toMarkdown, type ApprovalButton, type ApprovalPlace, type ApprovalPlatform, type Part, type SentQuestion } from './chat-approval';
import type { SlackChatBot } from './slack';

/** Slack reads these three even in a code block. */
const escape = (text: string): string => text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

export class SlackQuestions implements ApprovalPlatform {
  readonly platform = 'slack';
  /** Of one section, counted with what is escaped. */
  readonly limit = 3000;
  readonly read?: ApprovalPlatform['read'];

  /** @param alone Nothing else runs `bot`, so it is online while a question is open. */
  constructor(private readonly bot: SlackChatBot, alone = false) {
    if (alone) this.read = readWith(bot);
  }

  render(parts: Part[]): string {
    return toMarkdown(parts, '*', escape);
  }

  private body(parts: Part[], buttons: ApprovalButton[] = []): Record<string, unknown> {
    return {
      // For notifications and screen readers, which read this in place of the blocks.
      text: this.render(parts),
      blocks: [
        // `expand`, so that the end is not hidden behind "See more".
        { type: 'section', expand: true, text: { type: 'mrkdwn', text: this.render(parts), verbatim: true } },
        ...(buttons.length ? [{
          type: 'actions',
          elements: buttons.map(({ label, approve, data }) => ({
            type: 'button', text: { type: 'plain_text', text: label, emoji: true }, style: approve ? 'primary' : 'danger',
            action_id: approve ? 'approve' : 'deny', value: data,
          })),
        }] : []),
      ],
    };
  }

  async send(parts: Part[], buttons: ApprovalButton[], { chatId, threadId }: ApprovalPlace): Promise<SentQuestion> {
    const sent = await this.bot.call('chat.postMessage', { channel: chatId, ...(threadId ? { thread_ts: threadId } : {}), ...this.body(parts, buttons) });
    // The id, also when a name or a user was given.
    return { chatId: String(sent.channel ?? chatId), messageId: String(sent.ts) };
  }

  edit({ chatId, messageId }: SentQuestion, parts: Part[]): Promise<unknown> {
    return this.bot.call('chat.update', { channel: chatId, ts: messageId, ...this.body(parts) });
  }
}
