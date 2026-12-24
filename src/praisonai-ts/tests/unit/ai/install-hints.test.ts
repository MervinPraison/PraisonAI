/** Install commands name only packages we know, never what the caller typed. */
import { getModel } from '../../../src/ai/models';
import { generateText } from '../../../src/ai/generate-text';
import { AudioAgent } from '../../../src/agent/audio';
import { execute } from '../../../src/cli/commands/llm';

jest.mock('@ai-sdk/openai', () => { throw new Error("Cannot find module '@ai-sdk/openai'"); });
jest.mock('@ai-sdk/anthropic', () => { throw new Error("Cannot find module '@ai-sdk/anthropic'"); });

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

  it('AudioAgent', async () => {
    // gpt-audio-1.5, the default, speaks without the AI SDK.
    const speak = (provider: string) => messageOf(new AudioAgent({ provider: provider as any, model: 'tts-1' }).speak('hi'));
    const transcribe = (provider: string) => messageOf(new AudioAgent({ provider: provider as any }).transcribe(Buffer.from('x')));
    expect(await speak('openai')).toBe('AI SDK not installed. Install it with: npm install ai @ai-sdk/openai');
    expect(await transcribe('openai')).toBe('AI SDK not installed. Install it with: npm install ai @ai-sdk/openai');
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
