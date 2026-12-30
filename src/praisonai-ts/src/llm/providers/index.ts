/**
 * LLM Providers - Factory and exports for multi-provider support
 * 
 * This module provides an extensible provider registry system that allows
 * users to register custom providers (e.g., Cloudflare, Ollama) alongside
 * the built-in providers (OpenAI, Anthropic, Google).
 * 
 * @example Register a custom provider
 * ```typescript
 * import { registerProvider, Agent } from 'praisonai';
 * import { CloudflareProvider } from './my-cloudflare-provider';
 * 
 * registerProvider('cloudflare', CloudflareProvider);
 * const agent = new Agent({ llm: 'cloudflare/workers-ai' });
 * ```
 */

export * from './types';
export * from './base';
export { OpenAIProvider } from './openai';
export { AnthropicProvider } from './anthropic';
export { GoogleProvider } from './google';

// Export registry types and functions
export {
  ProviderRegistry,
  type ProviderConstructor,
  type ProviderLoader,
  type RegisterOptions,
  type IProviderRegistry,
  getDefaultRegistry,
  createProviderRegistry,
  registerProvider,
  unregisterProvider,
  hasProvider,
  listProviders,
  registerBuiltinProviders,
} from './registry';
export { parseModelString } from '../model-string';
export type { ProviderInput, CreateProviderOptions } from './create';

import type { LLMProvider, ProviderConfig } from './types';
import { createProvider } from './create';
import { getDefaultRegistry } from './registry';
import { googleApiKey } from './google';
import { getEnv } from '../openaiClientOptions';
import { FALLBACK_DEFAULT_MODEL } from '../default-model';

export { createProvider };

/**
 * Get the default provider (OpenAI with gpt-6-luna)
 */
export function getDefaultProvider(config?: ProviderConfig): LLMProvider {
  return createProvider(`openai/${FALLBACK_DEFAULT_MODEL}`, config);
}

/**
 * Check if a provider is available (has required API key)
 */
export function isProviderAvailable(providerId: string): boolean {
  const normalizedId = providerId.toLowerCase();
  
  // Check if provider is registered
  if (!getDefaultRegistry().has(normalizedId)) {
    return false;
  }
  
  // Check for API keys based on known providers
  switch (normalizedId) {
    case 'openai':
    case 'oai':
      return !!getEnv('OPENAI_API_KEY');
    case 'anthropic':
    case 'claude':
      return !!getEnv('ANTHROPIC_API_KEY');
    case 'google':
    case 'gemini':
      return !!googleApiKey();
    default:
      // For custom providers, assume available if registered
      // Users can override this behavior
      return true;
  }
}

/**
 * Get list of available providers (registered and with API keys)
 */
export function getAvailableProviders(): string[] {
  return getDefaultRegistry().list().filter(isProviderAvailable);
}

// ============================================================================
// AI SDK Integration Exports
// ============================================================================

/**
 * AI SDK Backend - Multi-provider LLM support via Vercel's AI SDK
 * 
 * @example
 * ```typescript
 * import { createAISDKBackend } from 'praisonai/llm/providers/ai-sdk';
 * 
 * const backend = createAISDKBackend('anthropic/claude-sonnet-5-5');
 * const result = await backend.generateText({ messages: [...] });
 * ```
 */
export {
  // Backend
  AISDKBackend,
  createAISDKBackend,
  
  // Provider utilities
  isProviderSupported as isAISDKProviderSupported,
  listSupportedProviders as listAISDKProviders,
  registerCustomProvider as registerAISDKCustomProvider,
  validateProviderApiKey as validateAISDKProviderApiKey,
  getMissingApiKeyMessage as getAISDKMissingApiKeyMessage,
  isAISDKAvailable,
  getAISDKVersion,
  
  // Types
  AISDKError,
  SAFE_DEFAULTS as AISDK_SAFE_DEFAULTS,
  AISDK_PROVIDERS,
  PROVIDER_ALIASES as AISDK_PROVIDER_ALIASES,
  
  // Middleware
  createAttributionMiddleware,
  createStandardMiddleware,
  redactSensitiveData,
} from './ai-sdk';

export type {
  AISDKBackendConfig,
  AISDKProviderOptions,
  AttributionContext,
  AISDKTelemetrySettings,
  AISDKErrorCode,
  PraisonStreamChunk,
  AISDKToolDefinition,
  AISDKToolCall,
  AISDKToolResult,
  AISDKMiddleware,
} from './ai-sdk';
