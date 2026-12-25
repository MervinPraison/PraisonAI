/** Install commands name only packages we know, never what the caller typed. */
import { getModel } from '../../../src/ai/models';
import { generateImage } from '../../../src/ai/generate-image';
import { generateText } from '../../../src/ai/generate-text';
import { AudioAgent } from '../../../src/agent/audio';
import { execute } from '../../../src/cli/commands/llm';

jest.mock('@ai-sdk/openai', () => { throw new Error("Cannot find module '@ai-sdk/openai'"); });
jest.mock('@ai-sdk/anthropic', () => { throw new Error("Cannot find module '@ai-sdk/anthropic'"); });
jest.mock('@ai-sdk/cohere', () => ({ createCohere: () => () => ({}) }), { virtual: true });

const messageOf = (call: Promise<unknown>) => call.then(() => 'no error', (error: Error) => error.message);

afterEach(() => jest.restoreAllMocks());

describe('install hints', () => {
  it.each([
    ['getModel', (model: string) => getModel(model)],
    ['generateText', (model: string) => generateText({ model, prompt: 'hi' })],
  ])('%s', async (_name, call) => {
    expect(await messageOf(call('anthropic/claude-x'))).toContain('npm install ai @ai-sdk/anthropic');
    const unknown = await messageOf(call('not-a-provider/x'));
    expect(unknown).toContain("Failed to load provider 'not-a-provider'");
    expect(unknown).not.toContain('npm install');
  });

  it('generateImage', async () => {
    const draw = (model: string) => messageOf(generateImage({ model, prompt: 'a fox' }));
    expect(await draw('fal/fal-ai/flux/dev')).toMatch(/'fal'.*npm install .*@ai-sdk\/fal/);
    expect(await draw('not-a-provider/x')).toContain("Provider 'not-a-provider' is not supported");
    expect(await draw('cohere/x')).toContain("'cohere': it offers no image models");
  });

  it('AudioAgent', async () => {
    // OpenAI needs no AI SDK.
    const speak = (provider: string) => messageOf(new AudioAgent({ provider: provider as any }).speak('hi'));
    const transcribe = (provider: string) => messageOf(new AudioAgent({ provider: provider as any }).transcribe(Buffer.from('x')));
    expect(await speak('deepgram')).toContain('Install it with: npm install ai @ai-sdk/deepgram');
    expect(await transcribe('groq')).toContain('Install it with: npm install ai @ai-sdk/groq');
    expect(await transcribe('not-a-provider')).not.toContain('npm install');
  });

  it('llm validate offers no command for a package that is not on npm', async () => {
    const lines: string[] = [];
    jest.spyOn(console, 'log').mockImplementation((...args) => { lines.push(args.join(' ')); });
    jest.spyOn(process, 'exit').mockImplementation((() => undefined) as any);
    await execute(['validate', 'qwen'], { json: true });
    expect(lines.join('\n')).toContain('is not on npm');
    expect(lines.join('\n')).not.toContain('npm install @ai-sdk/qwen');
  });
});
