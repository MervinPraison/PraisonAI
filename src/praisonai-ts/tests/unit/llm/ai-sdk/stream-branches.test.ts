/** In ai 5+ every read of `fullStream` opens another branch, and an unread one buffers the whole answer. */
let opened = 0;

jest.mock('ai', () => ({
  streamText: () => ({
    get fullStream() {
      opened++;
      return (async function* () {
        yield { type: 'text-delta', text: 'ok' };
        yield { type: 'finish', finishReason: 'stop' };
      })();
    },
    toolCalls: Promise.resolve([]),
  }),
}));

import { AISDKBackend } from '../../../../src/llm/providers/ai-sdk/backend';

it('AISDKBackend.streamText opens one branch of the stream', async () => {
  const backend = new AISDKBackend('anthropic/claude-sonnet-4-5');
  // A model already set makes ensureInitialized() return early: no provider, no key.
  (backend as any).model = {};
  let text = '';
  for await (const chunk of await backend.streamText({ messages: [{ role: 'user', content: 'hi' }] })) text += chunk.text ?? '';
  expect(text).toBe('ok');
  expect(opened).toBe(1);
});
