/** Every documented way to write a picture reaches every provider in the form its API takes. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { Agent, createImagePart, createMultimodalMessage } from '../../../src';
import { AnthropicProvider } from '../../../src/llm/providers/anthropic';
import { GoogleProvider } from '../../../src/llm/providers/google';
import { OpenAIProvider } from '../../../src/llm/providers/openai';
import { AISDKBackend } from '../../../src/llm/providers/ai-sdk';

const PNG = 'iVBORw0KGgo=';
const DATA = `data:image/png;base64,${PNG}`;
const LINK = 'https://example.com/a.png';
const text = { type: 'text', text: 'What is this?' };

const FORMS: Array<[string, () => unknown, 'link' | 'data']> = [
  ['a hand-written image_url link', () => ({ type: 'image_url', image_url: { url: LINK } }), 'link'],
  ['a hand-written image_url data URI', () => ({ type: 'image_url', image_url: { url: DATA } }), 'data'],
  ['image_url as plain text', () => ({ type: 'image_url', image_url: LINK }), 'link'],
  ['createImagePart(link)', () => createImagePart(LINK), 'link'],
  ['createImagePart(URL)', () => createImagePart(new URL(LINK)), 'link'],
  ['createImagePart(data URI)', () => createImagePart(DATA), 'data'],
  ['createImagePart(bytes)', () => createImagePart(new Uint8Array(Buffer.from(PNG, 'base64'))), 'data'],
  ['createImagePart(base64)', () => createImagePart(PNG), 'data'],
  ['{ type: "image", url }', () => ({ type: 'image', url: LINK }), 'link'],
];

const EXPECTED = {
  openai: { link: { type: 'image_url', image_url: { url: LINK } }, data: { type: 'image_url', image_url: { url: DATA } } },
  claude: {
    link: { type: 'image', source: { type: 'url', url: LINK } },
    data: { type: 'image', source: { type: 'base64', media_type: 'image/png', data: PNG } },
  },
  gemini: {
    link: { fileData: { mimeType: 'image/png', fileUri: LINK } },
    data: { inlineData: { mimeType: 'image/png', data: PNG } },
  },
};

let server: ModelServer;
beforeEach(async () => { server = await startModelServer(() => ({ text: 'a cat' })); });
afterEach(() => server.close());

describe.each(FORMS)('%s', (_name, part, kind) => {
  const send = async (provider: any) => {
    await provider.generateText({ messages: [{ role: 'user', content: [text, part()] }] });
    return server.requests[0].messages[0];
  };

  it('is right for OpenAI', async () => {
    const message = await send(new OpenAIProvider('gpt-4o', { apiKey: 'dummy', baseUrl: server.url }));
    expect(message.content).toEqual([text, EXPECTED.openai[kind]]);
  });

  it('is right for Claude', async () => {
    const message = await send(new AnthropicProvider('claude-x', { apiKey: 'dummy', baseUrl: server.origin }));
    expect(message.content).toEqual([text, EXPECTED.claude[kind]]);
  });

  it('is right for Gemini', async () => {
    const message = await send(new GoogleProvider('gemini-x', { apiKey: 'dummy', baseUrl: server.geminiUrl }));
    expect(message.parts).toEqual([{ text: text.text }, EXPECTED.gemini[kind]]);
  });

  it('is right through the AI SDK', async () => {
    const message = await send(new AISDKBackend('anthropic/claude-x', { providers: { anthropic: { apiKey: 'dummy', baseURL: server.url } } }));
    expect(message.content).toMatchObject([text, EXPECTED.claude[kind]]);
  });

  it('is right in agent.chat([...])', async () => {
    const agent = new Agent({ instructions: 'x', llm: 'gpt-4o', apiKey: 'dummy', baseURL: server.url, verbose: false });
    expect(await agent.chat([text, part()] as any)).toBe('a cat');
    expect(server.requests[0].messages.at(-1).content).toEqual([text, EXPECTED.openai[kind]]);
    // As with `attachments`, the conversation keeps the words only.
    expect(agent.getHistory()[0]).toMatchObject({ role: 'user', content: text.text });
  });
});

describe('agent.chat with content parts', () => {
  const agent = () => new Agent({ instructions: 'x', llm: 'gpt-4o', apiKey: 'dummy', baseURL: server.url, verbose: false });

  it('takes the message of createMultimodalMessage', async () => {
    await agent().chat(createMultimodalMessage('Compare', [LINK, DATA]) as any);
    expect(server.requests[0].messages.at(-1).content).toEqual([
      { type: 'text', text: 'Compare' }, EXPECTED.openai.link, EXPECTED.openai.data,
    ]);
  });

  it('keeps `detail`, and works in start() and stream()', async () => {
    const parts: any = [text, { type: 'image_url', image_url: { url: LINK, detail: 'low' } }];
    await agent().start(parts);
    for await (const _ of agent().stream(parts)) { /* drain */ }
    for (const request of server.requests) {
      expect(request.messages.at(-1).content[1]).toEqual({ type: 'image_url', image_url: { url: LINK, detail: 'low' } });
    }
    expect(server.requests).toHaveLength(2);
  });

  it('reads a file, and says so when there is none', async () => {
    const folder = mkdtempSync(path.join(tmpdir(), 'image-part-'));
    try {
      writeFileSync(path.join(folder, 'a.png'), Buffer.from(PNG, 'base64'));
      await agent().chat([text, createImagePart(path.join(folder, 'a.png'))] as any);
      expect(server.requests[0].messages.at(-1).content[1]).toEqual(EXPECTED.openai.data);
      await expect(agent().chat([text, createImagePart('./missing.png')] as any)).rejects.toThrow(/missing\.png/);
    } finally {
      rmSync(folder, { recursive: true, force: true });
    }
    expect(server.requests).toHaveLength(1);
  });

  it('refuses a part it cannot send, instead of dropping it', async () => {
    await expect(agent().chat([text, { type: 'pdf', data: 'x' }] as any)).rejects.toThrow(/'pdf'.*text and image/);
    expect(server.requests).toHaveLength(0);
  });
});

it('sends no empty text with a picture that has no question', async () => {
  const content = [{ type: 'text', text: '' }, createImagePart(LINK)] as any;
  await new AnthropicProvider('claude-x', { apiKey: 'dummy', baseUrl: server.origin })
    .generateText({ messages: [{ role: 'user', content }] });
  expect((server.requests[0] as any).messages[0].content).toEqual([EXPECTED.claude.link]);
});
