/**
 * Speech from OpenAI over a real local HTTP server. Addresses of api.openai.com
 * are sent to that server, so no test can reach OpenAI.
 */
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { AddressInfo } from 'node:net';
import { AudioAgent } from '../../../src/agent/audio';
import { chatAudioBytes, chatAudioRequest, defaultSpeechModel, speechModelName, usesChatAudio } from '../../../src/ai/chat-audio';
import { generateSpeech } from '../../../src/ai/speech';
import { execute as voice } from '../../../src/cli/commands/voice';
import { OpenAIVoiceProvider } from '../../../src/integrations/voice/base';
import { quickBackOff } from '../../helpers/quick-back-off';

// `voice speak` uses the package, which the test setup replaces.
jest.unmock('openai');

const SOUND = Buffer.from([0, 1, 127, 128, 200, 255]);
const requests: Array<{ url: string; auth?: string; body: any }> = [];
let server: http.Server;
let origin: string;
let reply: (body: any) => { status?: number; json: unknown };
const saved = { ...process.env };
const realFetch = globalThis.fetch;

const spoken = (transcript: string, finish_reason = 'stop') => ({
  choices: [{ index: 0, finish_reason, message: { role: 'assistant', content: null, audio: { id: 'a', data: SOUND.toString('base64'), transcript } } }],
});

beforeAll(async () => {
  server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on('data', c => chunks.push(c));
    req.on('end', () => {
      const body = JSON.parse(String(Buffer.concat(chunks)));
      requests.push({ url: req.url!, auth: req.headers.authorization, body });
      if (req.url!.endsWith('/audio/speech')) {
        res.writeHead(200, { 'content-type': 'audio/mpeg' });
        return res.end(SOUND);
      }
      const { status = 200, json } = reply(body);
      res.writeHead(status, { 'content-type': 'application/json' });
      res.end(JSON.stringify(json));
    });
  });
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  origin = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`;
});

afterAll(async () => {
  process.env = saved;
  server.closeAllConnections();
  await new Promise(resolve => server.close(resolve));
});

let warn: jest.SpyInstance;
beforeEach(() => {
  requests.length = 0;
  reply = body => ({ json: spoken(body.messages[1].content.replace(/<\/?read>/g, '')) });
  process.env.OPENAI_API_KEY = 'test-key';
  process.env.OPENAI_BASE_URL = origin;
  warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
  jest.spyOn(globalThis, 'fetch').mockImplementation((url: any, init?: any) =>
    realFetch(String(url).replace('https://api.openai.com/v1', origin), init));
});
afterEach(() => jest.restoreAllMocks());

describe('chat audio request', () => {
  it('asks the model to read the text, without storing it', () => {
    const request = chatAudioRequest('gpt-audio-1.5', 'What is the capital of France?', { format: 'pcm', speed: 1.5 });
    expect(request).toMatchObject({
      model: 'gpt-audio-1.5', modalities: ['text', 'audio'], store: false,
      audio: { voice: 'alloy', format: 'pcm16' },
    });
    expect(request.messages[1]).toEqual({ role: 'user', content: '<read>What is the capital of France?</read>' });
    expect(request.messages[0].content).toContain('1.5 times');
    expect(chatAudioRequest('m', 'hi', { speed: 1 }).messages[0].content).not.toContain('pace');
    expect(chatAudioRequest('m', 'hi').audio.format).toBe('mp3');
  });

  it('refuses an empty text before any request', async () => {
    await expect(generateSpeech({ model: 'openai/gpt-audio-1.5', text: '  ' })).rejects.toThrow(/no text/);
    expect(requests).toHaveLength(0);
  });
});

describe('model choice', () => {
  it.each([
    [undefined, 'gpt-audio-1.5'],
    ['https://api.openai.com/v1', 'gpt-audio-1.5'],
    ['https://eu.api.openai.com/v1', 'gpt-audio-1.5'],
    ['http://127.0.0.1:8880/v1', 'tts-1'],
    ['https://api.openai.com.example.org/v1', 'tts-1'],
  ])('for %s is %s', (baseURL, model) => {
    delete process.env.OPENAI_BASE_URL;
    expect(defaultSpeechModel(baseURL)).toBe(model);
  });

  it('warns once about a model that OpenAI turns off, and only there', () => {
    expect(usesChatAudio('tts-1-hd', origin)).toBe(false);
    expect(warn).not.toHaveBeenCalled();
    usesChatAudio('tts-1-hd', 'https://api.openai.com/v1');
    usesChatAudio('tts-1-hd', 'https://api.openai.com/v1');
    expect(warn).toHaveBeenCalledTimes(1);
    expect(warn.mock.calls[0][0]).toContain('January 6, 2027');
  });

  it('takes the openai/ prefix off for OpenAI only', () => {
    expect(speechModelName('openai/gpt-audio-1.5', 'https://api.openai.com/v1')).toBe('gpt-audio-1.5');
    expect(speechModelName('openai/gpt-audio-1.5', 'https://openrouter.ai/api/v1')).toBe('openai/gpt-audio-1.5');
    expect(usesChatAudio('openai/gpt-audio-1.5')).toBe(true);
  });

  it('names the right model when given a live one', () => {
    expect(() => usesChatAudio('gpt-realtime-2.1-mini')).toThrow(/live connection.*gpt-audio-1.5/);
    expect(() => usesChatAudio('openai/gpt-realtime-2.1-mini')).toThrow(/live connection/);
  });
});

describe('chat audio answer', () => {
  const text = 'The quick brown fox jumps over the lazy dog.';

  it('warns when the model said something else, without repeating it', () => {
    chatAudioBytes(spoken(text.toUpperCase()), text);
    chatAudioBytes(spoken('你好，世界'), '你好世界！');
    expect(warn).not.toHaveBeenCalled();
    chatAudioBytes(spoken('I cannot help with that request.'), text);
    expect(warn).toHaveBeenCalledTimes(1);
    expect(warn.mock.calls[0][0]).not.toContain('cannot help');
  });

  it('is an error when the speech is missing or cut short', () => {
    expect(() => chatAudioBytes(spoken(text, 'length'), text)).toThrow(/cut short.*length/);
    expect(() => chatAudioBytes({ choices: [{ finish_reason: 'content_filter', message: {} }] }, text)).toThrow(/no audio.*content_filter/);
    expect(() => chatAudioBytes({}, text)).toThrow(/no audio/);
  });
});

describe('every way to speak', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'chat-audio-'));
  afterAll(() => fs.rmSync(dir, { recursive: true, force: true }));
  const file = path.join(dir, 'out.mp3');
  const cli = async (model?: string) => {
    jest.spyOn(console, 'log').mockImplementation(() => {});
    await voice(['speak', 'hello', 'there'], { json: true, model, voice: 'nova', file });
    return fs.readFileSync(file);
  };

  it.each<[string, () => Promise<Uint8Array | ArrayBuffer>]>([
    ['generateSpeech', async () => (await generateSpeech({ model: 'openai/gpt-audio-1.5', text: 'hello there', voice: 'nova' })).audio],
    ['OpenAIVoiceProvider', () => new OpenAIVoiceProvider({ apiKey: 'test-key', model: 'gpt-audio-1.5' }).speak('hello there', { voice: 'nova' })],
    ['AudioAgent', async () => (await new AudioAgent({ model: 'gpt-audio-1.5', voice: 'nova' }).speak('hello there')).audio],
    ['voice speak', () => cli('gpt-audio-1.5')],
  ])('%s returns the bytes of the chat model', async (_name, speak) => {
    expect(Buffer.from((await speak()) as Uint8Array)).toEqual(SOUND);
    expect(requests).toHaveLength(1);
    expect(requests[0]).toMatchObject({
      url: '/v1/chat/completions', auth: 'Bearer test-key',
      body: { model: 'gpt-audio-1.5', audio: { voice: 'nova', format: 'mp3' }, messages: [{}, { content: '<read>hello there</read>' }] },
    });
  });

  it.each<[string, () => Promise<unknown>]>([
    ['AudioAgent', () => new AudioAgent().speak('hello there')],
    ['generateSpeech', () => generateSpeech({ model: 'openai/', text: 'hello there' })],
    ['OpenAIVoiceProvider', () => new OpenAIVoiceProvider({ apiKey: 'test-key' }).speak('hello there')],
    ['voice speak', () => cli()],
  ])('%s keeps /audio/speech and tts-1 on another server', async (_name, speak) => {
    await speak();
    expect(requests.map(r => [r.url, r.body.model])).toEqual([['/v1/audio/speech', 'tts-1']]);
    expect(warn).not.toHaveBeenCalled();
  });

  it.each<[string, () => Promise<unknown>]>([
    ['AudioAgent', () => new AudioAgent().speak('hi')],
    ['AudioAgent with a prefixed model', () => new AudioAgent({ model: 'openai/gpt-audio-1.5' }).speak('hi')],
    ['generateSpeech', () => generateSpeech({ model: 'openai/', text: 'hi' })],
    ['generateSpeech without a model', () => generateSpeech({ text: 'hi' })],
  ])('%s asks OpenAI for gpt-audio-1.5 under its own name', async (_name, speak) => {
    delete process.env.OPENAI_BASE_URL;
    await speak();
    expect(requests.map(r => [r.url, r.body.model])).toEqual([['/v1/chat/completions', 'gpt-audio-1.5']]);
  });

  it('AudioAgent tries again after a server error', async () => {
    const good = reply;
    reply = body => (requests.length === 1 ? { status: 503, json: {} } : good(body));
    quickBackOff();
    await new AudioAgent({ model: 'gpt-audio-1.5' }).speak('hi');
    expect(requests).toHaveLength(2);
  });

  it('generateSpeech still sends an old model to /audio/speech', async () => {
    const { audio } = await generateSpeech({ model: 'openai/tts-1', text: 'hi', format: 'opus' });
    expect(Buffer.from(audio)).toEqual(SOUND);
    expect(requests[0]).toMatchObject({ url: '/v1/audio/speech', body: { model: 'tts-1', input: 'hi', response_format: 'opus' } });
  });

  it("passes on OpenAI's own error", async () => {
    reply = () => ({ status: 404, json: { error: { message: 'You do not have access to gpt-audio-1.5' } } });
    await expect(generateSpeech({ model: 'openai/gpt-audio-1.5', text: 'hi' })).rejects.toThrow(/404.*do not have access/);
    await expect(new AudioAgent({ model: 'gpt-audio-1.5' }).speak('hi')).rejects.toThrow(/do not have access/);
  });
});
