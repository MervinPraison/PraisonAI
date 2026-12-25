/**
 * `praisonai/google`: Gemini models by static import. A bundle gets this
 * provider and no other.
 */

import { GoogleProvider } from './llm/providers/google';
import { toProviderConfig, type ModelOptions } from './llm/providers/model-options';

export { GoogleProvider };
export type { ModelOptions };
export type { LLMProvider } from './llm/providers/types';

/**
 * A Gemini model, for the `llm` of an Agent or to call directly. The key is
 * `GOOGLE_API_KEY` or `GEMINI_API_KEY` unless `options.apiKey` is given.
 *
 * @example
 * ```typescript
 * import { google } from 'praisonai/google';
 *
 * const agent = new Agent({ instructions: 'Be helpful', llm: google('gemini-3.8-flash') });
 * ```
 */
export function google(modelId: string, options: ModelOptions = {}): GoogleProvider {
  return new GoogleProvider(modelId, toProviderConfig(options));
}
