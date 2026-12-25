/** What `providers test` and `llm test` need to know before they ask a provider. */
import { AISDK_PROVIDERS } from '../../llm/providers/ai-sdk/types';

/** Why `provider` cannot answer a chat request; undefined when it can. */
export function whyNoChat(provider: string): string | undefined {
  const { chat, ...others } = AISDK_PROVIDERS[provider]?.modalities ?? { chat: true };
  if (chat) return undefined;
  const offers = Object.entries(others).filter(([, offered]) => offered).map(([name]) => name).join(' and ');
  return `'${provider}' has no chat models, only ${offers}, so there is no chat request to test it with.`;
}

/** For a provider whose models we do not know: a guessed name would only fail there. */
export const nameAModel = (provider: string, usage: string): string =>
  `Which model of '${provider}'? Name one: ${usage}`;
