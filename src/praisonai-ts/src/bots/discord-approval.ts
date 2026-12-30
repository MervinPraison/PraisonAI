/**
 * Approval questions in Discord, as text and buttons (https://docs.discord.com/developers/components/reference).
 *
 * The text is a component and not an embed: people can turn embeds off, and would
 * then see the buttons without the arguments. A component also holds twice as much
 * as a plain message.
 */
import { readWith, toMarkdown, type ApprovalButton, type ApprovalPlace, type ApprovalPlatform, type Part, type SentQuestion } from './chat-approval';
import type { DiscordBot } from './discord';

const COMPONENTS_V2 = 1 << 15;
const [ROW, BUTTON, TEXT] = [1, 2, 10];
const [GREEN, RED] = [3, 4];

export class DiscordQuestions implements ApprovalPlatform {
  readonly platform = 'discord';
  readonly limit = 4000;
  readonly read?: ApprovalPlatform['read'];

  /** @param alone Nothing else runs `bot`, so it is online while a question is open. */
  constructor(private readonly bot: DiscordBot, alone = false) {
    if (alone) this.read = readWith(bot);
  }

  render(parts: Part[]): string {
    return toMarkdown(parts, '**');
  }

  private body(parts: Part[], buttons: ApprovalButton[] = []): Record<string, unknown> {
    return {
      flags: COMPONENTS_V2,
      allowed_mentions: { parse: [] },
      components: [
        { type: TEXT, content: this.render(parts) },
        ...(buttons.length ? [{
          type: ROW,
          components: buttons.map(({ label, approve, data }) => ({ type: BUTTON, style: approve ? GREEN : RED, label, custom_id: data })),
        }] : []),
      ],
    };
  }

  async send(parts: Part[], buttons: ApprovalButton[], { chatId }: ApprovalPlace): Promise<SentQuestion> {
    const sent = await this.bot.call('POST', `/channels/${chatId}/messages`, this.body(parts, buttons));
    return { chatId: String(sent.channel_id ?? chatId), messageId: String(sent.id) };
  }

  edit({ chatId, messageId }: SentQuestion, parts: Part[]): Promise<unknown> {
    return this.bot.call('PATCH', `/channels/${chatId}/messages/${messageId}`, this.body(parts));
  }
}
