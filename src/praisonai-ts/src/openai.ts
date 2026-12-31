/**
 * `praisonai/openai`: OpenAI models by static import. A bundle gets this
 * provider and no other.
 */

import { OpenAIProvider } from './llm/providers/openai';
import { toProviderConfig, type ModelOptions } from './llm/providers/model-options';

export { OpenAIProvider };
export type { ModelOptions };
export type { LLMProvider } from './llm/providers/types';

/**
 * An OpenAI model, for the `llm` of an Agent or to call directly. The key is
 * `OPENAI_API_KEY` unless `options.apiKey` is given.
 *
 * @example
 * ```typescript
 * import { openai } from 'praisonai/openai';
 *
 * const agent = new Agent({ instructions: 'Be helpful', llm: openai('gpt-6-luna') });
 * ```
 */
export function openai(modelId: string, options: ModelOptions = {}): OpenAIProvider {
  return new OpenAIProvider(modelId, toProviderConfig(options));
}
