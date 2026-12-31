/**
 * `praisonai/anthropic`: Claude models by static import. A bundle gets this
 * provider and no other.
 */

import { AnthropicProvider } from './llm/providers/anthropic';
import { toProviderConfig, type ModelOptions } from './llm/providers/model-options';

export { AnthropicProvider };
export type { ModelOptions };
export type { LLMProvider } from './llm/providers/types';

/**
 * A Claude model, for the `llm` of an Agent or to call directly. The key is
 * `ANTHROPIC_API_KEY` unless `options.apiKey` is given.
 *
 * @example
 * ```typescript
 * import { anthropic } from 'praisonai/anthropic';
 *
 * const agent = new Agent({ instructions: 'Be helpful', llm: anthropic('claude-sonnet-5-5') });
 * ```
 */
export function anthropic(modelId: string, options: ModelOptions = {}): AnthropicProvider {
  return new AnthropicProvider(modelId, toProviderConfig(options));
}
