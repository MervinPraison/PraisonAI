/**
 * Shared lazy loader for the Vercel AI SDK (`ai` peer).
 *
 * Peers are optional at install time; calling aiStreamText / aiGenerateObject
 * without them must fail with {@link MissingDependencyError}, not a bare Error.
 */

import { MissingDependencyError } from '../tools/registry/types';

let aiSdk: any = null;
let aiSdkLoaded = false;

const AI_SDK_INSTALL = {
  npm: 'npm install ai @ai-sdk/openai',
  pnpm: 'pnpm add ai @ai-sdk/openai',
  yarn: 'yarn add ai @ai-sdk/openai',
  bun: 'bun add ai @ai-sdk/openai',
};

/** Build the error thrown when the `ai` peer is not installed. */
export function createAISDKMissingError(featureId: string = 'ai-sdk'): MissingDependencyError {
  return new MissingDependencyError(
    featureId,
    'ai',
    AI_SDK_INSTALL,
    ['OPENAI_API_KEY'],
    'ai-sdk'
  );
}

/**
 * Dynamically import `ai`. Returns ``null`` when the peer package is missing.
 */
export async function loadAISDK(): Promise<any | null> {
  if (aiSdkLoaded) return aiSdk;
  try {
    aiSdk = await import('ai');
    aiSdkLoaded = true;
    return aiSdk;
  } catch {
    return null;
  }
}

/**
 * Load `ai` or throw {@link MissingDependencyError} with install hints.
 */
export async function requireAISDK(featureId: string = 'ai-sdk'): Promise<any> {
  const sdk = await loadAISDK();
  if (!sdk) {
    throw createAISDKMissingError(featureId);
  }
  return sdk;
}

/** Test helper: reset the lazy-load cache between unit tests. */
export function _resetAISDKCacheForTests(): void {
  aiSdk = null;
  aiSdkLoaded = false;
}
