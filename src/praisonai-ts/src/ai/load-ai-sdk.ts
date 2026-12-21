/** Shared lazy loader for the optional Vercel AI SDK peer. */

import { MissingDependencyError } from '../tools/registry/types';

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
    const loadError = error as NodeJS.ErrnoException;
    if (
      (loadError?.code === 'MODULE_NOT_FOUND' || loadError?.code === 'ERR_MODULE_NOT_FOUND') &&
      /^Cannot find (?:module|package) ['"]ai['"]/.test(loadError.message)
    ) {
      throw new MissingDependencyError(featureId, 'ai', AI_SDK_INSTALL, [], 'ai-sdk');
    }
    throw error;
  }
}
