/**
 * What the wrapper sends to, and reads from, each major version of `ai`. The
 * version in node_modules is 6; the shapes below are those of ai 4 and 5.
 */
import { fromSDKStream, fromSDKToolResult, toSDKPrompt } from '../../../src/ai/sdk-compat';

const ai5 = { convertToCoreMessages: () => [] }; // ai 4 has it too
const ai6 = {};

describe('toSDKPrompt', () => {
  it('names the media type of a file for ai 4 and for later versions', () => {
    const file = { type: 'file', data: 'AAAA', mimeType: 'application/pdf', name: 'a.pdf' };
    const { messages } = toSDKPrompt(undefined, [{ role: 'user', content: [file] }], ai6);
    expect(messages![0].content[0]).toEqual({
      type: 'file', data: 'AAAA', mimeType: 'application/pdf', mediaType: 'application/pdf', filename: 'a.pdf',
    });
  });

  it('keeps system messages with provider options as objects, where the version takes them', () => {
    const marked = { role: 'system', content: 'Long rules', providerOptions: { anthropic: { cacheControl: { type: 'ephemeral' } } } };
    const user = { role: 'user', content: 'Hi' };
    const system = [{ role: 'system', content: 'Be brief' }, marked];
    expect(toSDKPrompt('Be brief', [marked, user], ai6)).toEqual({ system, messages: [user] });
    expect(toSDKPrompt('Be brief', [marked, user], ai5)).toEqual({ messages: [...system, user], allowSystemInMessages: true });
    expect(toSDKPrompt('Be brief', [{ role: 'system', content: 'Be kind' }, user], ai5))
      .toEqual({ system: 'Be brief\n\nBe kind', messages: [user] });
  });
});

describe('fromSDKToolResult', () => {
  it('keeps a null result', () => {
    expect(fromSDKToolResult({ toolCallId: 'a', result: null }).result).toBeNull(); // ai 4
    expect(fromSDKToolResult({ toolCallId: 'a', output: null }).result).toBeNull(); // ai 5+
    expect(fromSDKToolResult({ toolCallId: 'a', output: 3 }).result).toBe(3);
  });
});

describe('fromSDKStream', () => {
  it('opens one branch of the stream, because an unread one buffers every event', async () => {
    let opened = 0;
    const stream = fromSDKStream({
      get fullStream() {
        opened++;
        return new ReadableStream({ start(c) { c.enqueue({ type: 'text-delta', text: 'hi' }); c.close(); } });
      },
    });
    const parts: any[] = [];
    for await (const part of stream.fullStream) parts.push(part);
    expect(parts).toHaveLength(1);
    expect(opened).toBe(1);
  });
});
