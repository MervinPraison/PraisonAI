/** Makes a provider. Apart from `./index.ts`, so that code that only needs this does not bring every export of it into a bundle. */

import type { LLMProvider, ProviderConfig } from './types';
import { getDefaultRegistry, type ProviderRegistry } from './registry';
import { parseModelString } from '../model-string';

/**
 * Input types for createProvider
 */
export type ProviderInput = 
  | string                                              // "provider/model" or "model"
  | LLMProvider                                         // Already instantiated provider
  | { name: string; modelId?: string; config?: ProviderConfig }; // Spec object

/**
 * Options for createProvider
 */
export interface CreateProviderOptions {
  /** Override the default registry */
  registry?: ProviderRegistry;
  /** Provider configuration */
  config?: ProviderConfig;
  /** Model ID (used when input is a constructor or spec without modelId) */
  modelId?: string;
}

/**
 * Create a provider instance from various input types
 * 
 * @example String input (backward compatible)
 * ```typescript
 * const provider = createProvider('openai/gpt-6-luna');
 * const provider = createProvider('anthropic/claude-3-5-sonnet-latest');
 * const provider = createProvider('google/gemini-2.0-flash');
 * const provider = createProvider('gpt-6-luna'); // Defaults to OpenAI
 * ```
 * 
 * @example Custom provider (after registration)
 * ```typescript
 * registerProvider('cloudflare', CloudflareProvider);
 * const provider = createProvider('cloudflare/workers-ai');
 * ```
 * 
 * @example Provider instance (pass-through)
 * ```typescript
 * const myProvider = new CustomProvider('model');
 * const provider = createProvider(myProvider); // Returns same instance
 * ```
 * 
 * @example Spec object
 * ```typescript
 * const provider = createProvider({ name: 'openai', modelId: 'gpt-6-luna', config: { timeout: 5000 } });
 * ```
 */
export function createProvider(
  input: ProviderInput,
  options?: CreateProviderOptions | ProviderConfig
): LLMProvider {
  // Handle legacy signature: createProvider(model, config)
  const opts: CreateProviderOptions = options && 'registry' in options 
    ? options 
    : { config: options as ProviderConfig | undefined };

  const registry = opts.registry || getDefaultRegistry();

  // Case 1: Already a provider instance - pass through
  if (isProviderInstance(input)) {
    return input;
  }

  // Case 2: Spec object
  if (typeof input === 'object' && 'name' in input) {
    const { name, modelId, config } = input;
    return registry.resolve(name, modelId || 'default', config || opts.config);
  }

  // Case 3: String - parse and resolve
  if (typeof input === 'string') {
    const { providerId, modelId } = parseModelString(input, opts.config?.baseUrl);
    return registry.resolve(providerId, modelId, opts.config);
  }

  throw new Error(
    `Invalid provider input. Expected string, provider instance, or spec object. ` +
    `Got: ${typeof input}`
  );
}

/**
 * Type guard to check if value is a provider instance
 */
function isProviderInstance(value: unknown): value is LLMProvider {
  return (
    typeof value === 'object' &&
    value !== null &&
    'providerId' in value &&
    'modelId' in value &&
    'generateText' in value &&
    typeof (value as any).generateText === 'function'
  );
}
