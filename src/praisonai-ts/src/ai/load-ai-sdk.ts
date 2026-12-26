/** Shared lazy loader for the optional Vercel AI SDK peer. */

import { getEnv, resolveOpenAIApiKey } from '../llm/openaiClientOptions';
import { MissingDependencyError } from '../tools/registry/types';
import { isMissingPackage } from '../utils/optional-import';

// The optional peer spans AI SDK majors. Public adapters retain their existing
// compatibility types instead of using the installed major's shape here.
let aiSdk: any;

const AI_SDK_INSTALL = {
  npm: 'npm install ai',
  pnpm: 'pnpm add ai',
  yarn: 'yarn add ai',
  bun: 'bun add ai',
};

export async function requireAISDK(featureId: string): Promise<any> {
  try {
    aiSdk ??= await import('ai');
    return aiSdk;
  } catch (error) {
    if (isMissingPackage(error, 'ai')) {
      throw new MissingDependencyError(featureId, 'ai', AI_SDK_INSTALL, [], 'ai-sdk');
    }
    throw error;
  }
}

/**
 * The OpenAI provider. Its releases for ai 4 do not read `OPENAI_BASE_URL`, so
 * the address is passed on; without one this is the package's own instance.
 */
export async function loadOpenAIProvider(): Promise<any> {
  const { openai, createOpenAI } = await import(/* turbopackOptional: true */ '@ai-sdk/openai');
  const baseURL = getEnv('OPENAI_BASE_URL');
  if (!baseURL || !createOpenAI) return openai;
  // `strict` (ai 4 only) is what the package's own instance uses: streams report their token counts.
  const settings = { baseURL, apiKey: resolveOpenAIApiKey(undefined, baseURL), compatibility: 'strict' };
  return createOpenAI(settings);
}

/** Google's key, when it is not under the only name that `@ai-sdk/google` reads by itself. */
export function googleKeyForAISDK(): string | undefined {
  return getEnv('GOOGLE_GENERATIVE_AI_API_KEY') ? undefined : getEnv('GOOGLE_API_KEY') || getEnv('GEMINI_API_KEY');
}

/** The Google provider, with the key names that the rest of the SDK reads. */
export async function loadGoogleProvider(): Promise<any> {
  const { google, createGoogleGenerativeAI, createGoogle = createGoogleGenerativeAI }: any = await import('@ai-sdk/google');
  const apiKey = googleKeyForAISDK();
  return apiKey && createGoogle ? createGoogle({ apiKey }) : google;
}
