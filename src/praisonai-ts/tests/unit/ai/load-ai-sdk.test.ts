/**
 * AI SDK peer missing → MissingDependencyError (not a bare Error).
 */

import { describe, it, expect } from 'vitest';
import { createAISDKMissingError } from '../../../src/ai/load-ai-sdk';
import { MissingDependencyError } from '../../../src/tools/registry/types';

describe('createAISDKMissingError', () => {
  it('is a MissingDependencyError with npm install hints', () => {
    const err = createAISDKMissingError('aiStreamText');
    expect(err).toBeInstanceOf(MissingDependencyError);
    expect(err).toBeInstanceOf(Error);
    expect(err.name).toBe('MissingDependencyError');
    expect(err.toolId).toBe('aiStreamText');
    expect(err.packageName).toBe('ai');
    expect(err.message).toContain('npm install ai @ai-sdk/openai');
    expect(err.message).toContain('pnpm add ai @ai-sdk/openai');
  });
});
