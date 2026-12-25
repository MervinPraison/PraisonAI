import { resolveBackend } from './backend-resolver';
import type { LLMProvider } from './providers/types';

/** Whose key and which server the model calls of an agent use. */
export interface ConnectionOptions {
  /** API key of the model's provider. Default: its environment variable, such as `OPENAI_API_KEY`. */
  apiKey?: string;
  /** Address of the provider, for a server that speaks its protocol. */
  baseURL?: string;
}

/** The client for `model`, on a key and an address of its own when there are any. */
export async function providerFor(
  model: string, { apiKey, baseURL }: ConnectionOptions,
): Promise<LLMProvider> {
  // A server of your own is taken to speak OpenAI's protocol, as in Agent.
  const name = baseURL && !model.includes('/') ? `openai/${model}` : model;
  const { provider } = await resolveBackend(name, {
    config: { ...(apiKey ? { apiKey } : {}), ...(baseURL ? { baseUrl: baseURL } : {}) },
  });
  return provider;
}
