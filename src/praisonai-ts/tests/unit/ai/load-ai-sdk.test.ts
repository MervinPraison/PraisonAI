import { aiGenerateText, aiStreamText, MissingDependencyError } from '../../../src';

const options = { model: 'google/gemini-2.0-flash', prompt: 'Say hello.' };

afterEach(() => {
  jest.dontMock('ai');
});

it.each([
  ['aiGenerateText', aiGenerateText],
  ['aiStreamText', aiStreamText],
] as const)('reports an absent AI SDK peer from %s', async (toolId, call) => {
  jest.doMock('ai', () => {
    throw Object.assign(new Error("Cannot find module 'ai'"), { code: 'MODULE_NOT_FOUND' });
  });

  const result = call(options);
  await expect(result).rejects.toBeInstanceOf(MissingDependencyError);
  await expect(result).rejects.toMatchObject({
    toolId,
    packageName: 'ai',
    requiredEnv: [],
    installHints: { npm: 'npm install ai', pnpm: 'pnpm add ai' },
  });
});

it('preserves AI SDK initialization failures', async () => {
  const failure = Object.assign(new Error("Cannot find module '@ai-sdk/provider'"), {
    code: 'MODULE_NOT_FOUND',
  });
  jest.doMock('ai', () => {
    throw failure;
  });

  await expect(aiGenerateText(options)).rejects.toBe(failure);
});
