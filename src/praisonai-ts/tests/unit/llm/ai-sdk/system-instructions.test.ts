/**
 * AI SDK 7 rejects system-role entries in `messages` ("Use the instructions
 * option instead"). The backend must send agent instructions through the
 * dedicated option (`system` for ai@4–6, `instructions` for ai@7) on the
 * generateText, streamText and generateObject paths, keeping the rest of the
 * conversation in order.
 */

const calls: Record<string, any[]> = { generateText: [], streamText: [], generateObject: [] };

// Mirrors AI SDK 7's prompt validation so a regression fails offline.
function validateV7(opts: any) {
  if ((opts.messages ?? []).some((m: any) => m.role === 'system')) {
    throw new Error(
      'Invalid prompt: System messages are not allowed in the prompt or messages fields. Use the instructions option instead.'
    );
  }
}

jest.mock('ai', () => ({
  generateText: jest.fn(async (opts: any) => {
    validateV7(opts);
    calls.generateText.push(opts);
    return { text: 'ok', toolCalls: [], usage: {}, finishReason: 'stop' };
  }),
  streamText: jest.fn((opts: any) => {
    validateV7(opts);
    calls.streamText.push(opts);
    return {
      textStream: (async function* () { yield 'ok'; })(),
      toolCalls: Promise.resolve([]),
      usage: undefined,
      finishReason: 'stop',
    };
  }),
  generateObject: jest.fn(async (opts: any) => {
    validateV7(opts);
    calls.generateObject.push(opts);
    return { object: { ok: true }, usage: undefined };
  }),
}));

import { AISDKBackend } from '../../../../src/llm/providers/ai-sdk/backend';
import { toAISDKCallPrompt } from '../../../../src/llm/providers/ai-sdk/adapter';

const messages = [
  { role: 'system', content: 'You are a helpful assistant.' },
  { role: 'user', content: 'Hi' },
  { role: 'assistant', content: 'Hello!' },
  { role: 'user', content: 'Say hello.' },
];

function backend() {
  const b = new AISDKBackend('mistral/mistral-large-latest', { maxRetries: 0 });
  // A model already set makes ensureInitialized() return early: no provider, no key.
  (b as any).model = {};
  return b;
}

function expectPrompt(opts: any) {
  expect(opts.system).toBe('You are a helpful assistant.');
  expect(opts.instructions).toBe('You are a helpful assistant.');
  expect(opts.messages.map((m: any) => m.role)).toEqual(['user', 'assistant', 'user']);
  expect(opts.messages[2].content[0].text).toBe('Say hello.');
}

describe('AISDKBackend sends system messages through the dedicated option', () => {
  beforeEach(() => { for (const k of Object.keys(calls)) calls[k].length = 0; });

  it('generateText', async () => {
    const result = await backend().generateText({ messages } as any);
    expect(result.text).toBe('ok');
    expectPrompt(calls.generateText[0]);
  });

  it('streamText', async () => {
    for await (const _ of await backend().streamText({ messages } as any)) { /* drain */ }
    expectPrompt(calls.streamText[0]);
  });

  it('generateObject', async () => {
    await backend().generateObject({ messages, schema: {} } as any);
    expectPrompt(calls.generateObject[0]);
  });

  it('omits the option when there is no system message', async () => {
    await backend().generateText({ messages: [{ role: 'user', content: 'hi' }] } as any);
    expect(calls.generateText[0].system).toBeUndefined();
    expect(calls.generateText[0].instructions).toBeUndefined();
  });
});

describe('toAISDKCallPrompt', () => {
  it('joins several system messages in order', () => {
    const prompt = toAISDKCallPrompt([
      { role: 'system', content: 'A' },
      { role: 'user', content: 'u' },
      { role: 'system', content: 'B' },
    ] as any);
    expect(prompt.system).toBe('A\n\nB');
    expect(prompt.messages).toHaveLength(1);
  });
});
