/** Pictures reach Claude and Gemini in the form each API takes, without the `ai` package. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { AnthropicProvider } from '../../../src/llm/providers/anthropic';
import { GoogleProvider } from '../../../src/llm/providers/google';
import { Agent } from '../../../src/agent/simple';

const PNG = 'iVBORw0KGgo=';
const image = (url: string) => ({ type: 'image_url', image_url: { url } });
const messages: any = [{
  role: 'user',
  content: [{ type: 'text', text: 'What is this?' }, image(`data:image/png;base64,${PNG}`), image('https://example.com/a.WEBP?w=1')],
}];

describe('native providers and pictures', () => {
  let server: ModelServer;
  beforeEach(async () => { server = await startModelServer(() => ({ text: 'a cat' })); });
  afterEach(() => server.close());

  const claude = () => new AnthropicProvider('claude-x', { apiKey: 'dummy', baseUrl: server.url });
  const gemini = () => new GoogleProvider('gemini-x', { apiKey: 'dummy', baseUrl: server.geminiUrl });
  const send = async (provider: any, stream: boolean) => {
    if (stream) for await (const _ of await provider.streamText({ messages })) { /* drain */ }
    else await provider.generateText({ messages });
    return server.requests[0].messages[0];
  };

  it.each([false, true])('Claude gets image blocks (stream: %s)', async (stream) => {
    expect((await send(claude(), stream)).content).toEqual([
      { type: 'text', text: 'What is this?' },
      { type: 'image', source: { type: 'base64', media_type: 'image/png', data: PNG } },
      { type: 'image', source: { type: 'url', url: 'https://example.com/a.WEBP?w=1' } },
    ]);
  });

  it.each([false, true])('Gemini gets inline and file data (stream: %s)', async (stream) => {
    expect((await send(gemini(), stream)).parts).toEqual([
      { text: 'What is this?' },
      { inlineData: { mimeType: 'image/png', data: PNG } },
      { fileData: { mimeType: 'image/webp', fileUri: 'https://example.com/a.WEBP?w=1' } },
    ]);
  });

  it.each([
    ['anthropic/claude-x', () => server.url, (m: any) => m.content[1].source.data],
    ['google/gemini-x', () => server.geminiUrl, (m: any) => m.parts[1].inlineData.data],
  ])('an Agent on %s sends its attachment', async (llm, url, picture) => {
    const before = process.env.PRAISONAI_BACKEND;
    process.env.PRAISONAI_BACKEND = 'native';
    try {
      const agent = new Agent({ instructions: 'x', llm, apiKey: 'dummy', baseURL: url(), verbose: false, stream: false });
      expect(await agent.chat('What is this?', undefined, undefined, { attachments: [`data:image/png;base64,${PNG}`] })).toBe('a cat');
      expect(picture(server.requests[0].messages.at(-1))).toBe(PNG);
    } finally {
      if (before === undefined) delete process.env.PRAISONAI_BACKEND;
      else process.env.PRAISONAI_BACKEND = before;
    }
  });

  it('refuses a data URI that is not base64, before any request', async () => {
    const bad: any = [{ role: 'user', content: [image('data:image/svg+xml,%3Csvg/%3E')] }];
    await expect(claude().generateText({ messages: bad })).rejects.toThrow(/base64/);
    await expect(gemini().generateText({ messages: bad })).rejects.toThrow(/base64/);
    expect(server.requests).toHaveLength(0);
  });
});
