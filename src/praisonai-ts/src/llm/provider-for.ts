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
export async function providerFor(model: string, connection: ConnectionOptions): Promise<LLMProvider> {
  return (await backendFor(model, connection)).provider;
}

/** {@link providerFor}, and whether it is the AI SDK (`source`), which checks answers against a schema object itself. */
export async function backendFor(model: string, { apiKey, baseURL }: ConnectionOptions) {
  // A server of your own is taken to speak OpenAI's protocol, as in Agent.
  const name = baseURL && !model.includes('/') ? `openai/${model}` : model;
  return resolveBackend(name, {
    config: { ...(apiKey ? { apiKey } : {}), ...(baseURL ? { baseUrl: baseURL } : {}) },
  });
}
