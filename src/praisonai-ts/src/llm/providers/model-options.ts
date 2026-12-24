/** Settings of the model functions: `anthropic()`, `google()`, `openai()` and `openaiCompatible()`. */

import type { ProviderConfig } from './types';

/** As for an Agent, the address is `baseURL`. */
export interface ModelOptions extends Omit<ProviderConfig, 'baseUrl' | 'defaultModel'> {
  /** Address of the API. Default: the provider's own. */
  baseURL?: string;
}

export function toProviderConfig({ baseURL, ...options }: ModelOptions): ProviderConfig {
  return baseURL ? { ...options, baseUrl: baseURL } : options;
}
