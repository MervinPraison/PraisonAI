/**
 * AI SDK 7 rejects system-role entries in `messages` ("Use the instructions
 * option instead"). The backend must send agent instructions through the
 * dedicated option on all three backend paths in v7. In older versions,
 * keep positional system messages in the original conversation order.
 */

import type { AISDKMessage } from '../../../../src/llm/providers/ai-sdk/adapter';
import type { Message } from '../../../../src/llm/providers/types';

type Call = { messages: AISDKMessage[]; system?: string; instructions?: string };
const calls: Record<string, Call[]> = { generateText: [], streamText: [], generateObject: [] };
let major = 7;
let reportedVersion: string | null;

jest.mock('../../../../src/llm/providers/ai-sdk/version', () => ({
  getAISDKVersion: async () => reportedVersion,
}));

function checkPrompt(opts: Call) {
  if (major === 7 && opts.messages.some(message => message.role === 'system')) {
    throw new Error(
      'Invalid prompt: System messages are not allowed in the prompt or messages fields. Use the instructions option instead.'
    );
  }
}

jest.mock('ai', () => ({
  ...(major === 7 && { defaultInstructionsMiddleware: jest.fn() }),
  generateText: jest.fn(async (opts: Call) => {
    checkPrompt(opts);
    calls.generateText.push(opts);
    return { text: 'ok', toolCalls: [], usage: {}, finishReason: 'stop' };
  }),
  streamText: jest.fn((opts: Call) => {
    checkPrompt(opts);
    calls.streamText.push(opts);
    return {
      textStream: (async function* () { yield 'ok'; })(),
      toolCalls: Promise.resolve([]),
      usage: undefined,
      finishReason: 'stop',
    };
  }),
  generateObject: jest.fn(async (opts: Call) => {
    checkPrompt(opts);
    calls.generateObject.push(opts);
    return { object: { ok: true }, usage: undefined };
  }),
}));

const messages: Message[] = [
  { role: 'system', content: 'You are a helpful assistant.' },
  { role: 'user', content: 'Hi' },
  { role: 'assistant', content: 'Hello!' },
  { role: 'user', content: 'Say hello.' },
];

function backend() {
  const { AISDKBackend } = jest.requireActual<typeof import(
    '../../../../src/llm/providers/ai-sdk/backend'
  )>('../../../../src/llm/providers/ai-sdk/backend');
  const b = new AISDKBackend('mistral/mistral-large-latest', { maxRetries: 0 });
  // A model already set makes ensureInitialized() return early: no provider, no key.
  Object.assign(b, { model: {} });
  return b;
}

function expectPrompt(opts: Call) {
  expect(opts.system).toBeUndefined();
  expect(opts.instructions).toBe('You are a helpful assistant.');
  expect(opts.messages.map(message => message.role)).toEqual(['user', 'assistant', 'user']);
  expect(opts.messages[2].content).toEqual([{ type: 'text', text: 'Say hello.' }]);
}

describe('AISDKBackend sends system messages through the dedicated option', () => {
  beforeEach(() => {
    jest.resetModules();
    major = 7;
    reportedVersion = '7.0.0';
    for (const captured of Object.values(calls)) captured.length = 0;
  });

  it('generateText', async () => {
    const result = await backend().generateText({ messages });
    expect(result.text).toBe('ok');
    expectPrompt(calls.generateText[0]);
  });

  it('streamText', async () => {
    for await (const _ of await backend().streamText({ messages })) { /* drain */ }
    expectPrompt(calls.streamText[0]);
  });

  it('generateObject', async () => {
    await backend().generateObject({ messages, schema: {} });
    expectPrompt(calls.generateObject[0]);
  });

  it('omits the option when there is no system message', async () => {
    await backend().generateText({ messages: [{ role: 'user', content: 'hi' }] });
    expect(calls.generateText[0].system).toBeUndefined();
    expect(calls.generateText[0].instructions).toBeUndefined();
  });

  it('joins several system messages in order on v7', async () => {
    await backend().generateText({
      messages: [
        { role: 'system', content: 'A' },
        { role: 'user', content: 'u' },
        { role: 'system', content: 'B' },
      ],
    });
    expect(calls.generateText[0].instructions).toBe('A\n\nB');
    expect(calls.generateText[0].messages).toHaveLength(1);
  });

  it.each([4, 5, 6])('keeps positional system messages on v%i', async version => {
    major = version;
    reportedVersion = `${version}.0.0`;
    await backend().generateText({
      messages: [
        { role: 'system', content: 'A' },
        { role: 'user', content: 'u' },
        { role: 'system', content: 'B' },
      ],
    });
    const [call] = calls.generateText;
    expect(call.instructions).toBeUndefined();
    expect(call.messages.map(message => message.role)).toEqual(['system', 'user', 'system']);
    expect(call.messages[2].content).toBe('B');
  });

  it.each(['installed', null])('detects a bundled v7 SDK without metadata (%s)', async version => {
    reportedVersion = version;
    await backend().generateText({ messages });
    expectPrompt(calls.generateText[0]);
  });

  it('keeps positional system messages on bundled v6 without metadata', async () => {
    major = 6;
    reportedVersion = 'installed';
    await backend().generateText({
      messages: [
        { role: 'system', content: 'A' },
        { role: 'user', content: 'u' },
        { role: 'system', content: 'B' },
      ],
    });
    const [call] = calls.generateText;
    expect(call.instructions).toBeUndefined();
    expect(call.messages.map(message => message.role)).toEqual(['system', 'user', 'system']);
    expect(call.messages[2].content).toBe('B');
  });
});
