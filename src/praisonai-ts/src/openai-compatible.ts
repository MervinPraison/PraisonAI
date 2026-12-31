/**
 * `praisonai/openai-compatible`: models on any server that speaks OpenAI's
 * chat API, by static import.
 */

import { OpenAIProvider } from './llm/providers/openai';
import { getEnv } from './llm/openaiClientOptions';
import { toProviderConfig, type ModelOptions } from './llm/providers/model-options';
import type { LLMProvider } from './llm/providers/types';

export type { LLMProvider, ModelOptions };

export interface CompatibleModelOptions extends ModelOptions {
  /** Address of the server's API, usually ending in `/v1`. */
  baseURL: string;
  /** What to call the provider. Default: `openai-compatible`. */
  name?: string;
}

/**
 * A model on an OpenAI-compatible server, for the `llm` of an Agent or to call
 * directly. The key is `options.apiKey` or `OPENAI_COMPATIBLE_API_KEY`, and may
 * be left out for a server without one. `OPENAI_API_KEY` is never sent.
 *
 * @example
 * ```typescript
 * import { openaiCompatible } from 'praisonai/openai-compatible';
 *
 * const llm = openaiCompatible('my-model', { baseURL: 'http://localhost:8000/v1' });
 * const agent = new Agent({ instructions: 'Be helpful', llm });
 * ```
 */
export function openaiCompatible(modelId: string, { name = 'openai-compatible', ...options }: CompatibleModelOptions): LLMProvider {
  if (!options.baseURL) throw new Error('openaiCompatible() needs the baseURL of the server.');
  const apiKey = options.apiKey ?? getEnv('OPENAI_COMPATIBLE_API_KEY') ?? 'not-needed';
  return Object.assign(new OpenAIProvider(modelId, toProviderConfig({ ...options, apiKey })), { providerId: name });
}
