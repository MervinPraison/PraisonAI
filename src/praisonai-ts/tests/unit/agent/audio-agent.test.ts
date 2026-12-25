/**
 * AudioAgent, generateSpeech(), transcribe() and the voice providers over a real
 * local HTTP server. Addresses of the vendors are sent to it, so nothing can reach them.
 */
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { AddressInfo } from 'node:net';
import { AudioAgent } from '../../../src/agent/audio';
import { generateSpeech, transcribe } from '../../../src/ai/speech';
import { ElevenLabsVoiceProvider, OpenAIVoiceProvider } from '../../../src/integrations/voice/base';

// None of this needs the AI SDK.
jest.mock('ai', () => { throw new Error("Cannot find module 'ai'"); });

const SOUND = Buffer.from([0xff, 0xfb, 0x90, 0x44, 1, 2, 3]);
const WAV = Buffer.concat([Buffer.from('RIFF\0\0\0\0WAVE', 'latin1'), SOUND]);

interface Seen { url: string; headers: http.IncomingHttpHeaders; body: Buffer }
const requests: Seen[] = [];
let failures = 0;
let server: http.Server;
let origin: string;
let dir: string;
const saved = { ...process.env };
const realFetch = globalThis.fetch;

const json = (index = 0) => JSON.parse(String(requests[index].body));
const form = (index = 0) =>
  new Response(new Uint8Array(requests[index].body), { headers: { 'content-type': requests[index].headers['content-type']! } }).formData();

beforeAll(async () => {
  server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on('data', c => chunks.push(c));
    req.on('end', () => {
      const body = Buffer.concat(chunks);
      if (req.url === '/recording.wav') return res.end(WAV);
      if (req.url === '/gone.wav') return res.writeHead(404).end('<html>not here</html>');
      requests.push({ url: req.url!, headers: req.headers, body });
      const answer = (value: unknown, status = 200) => {
        res.writeHead(status, { 'content-type': 'application/json' });
        res.end(JSON.stringify(value));
      };
      if (failures > 0) { failures--; return answer({ error: { message: 'busy' } }, 503); }
      if (/\/audio\/speech|\/text-to-speech\//.test(req.url!)) return res.end(SOUND);
      if (req.url!.endsWith('/chat/completions')) {
        return answer({ choices: [{ finish_reason: 'stop', message: { audio: { data: SOUND.toString('base64') } } }] });
      }
      if (String(body).match(/name="response_format"\s+srt/)) return res.end('1\n00:00:00,000 --> 00:00:01,000\nhello\n');
      const long = String(body).includes('verbose_json');
      answer({ text: 'hello world', ...(long ? { language: 'english', duration: 1.5, segments: [{ start: 0, end: 1.5, text: 'hello world' }], words: [{ word: 'hello', start: 0, end: 0.7 }] } : {}) });
    });
  });
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  origin = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'audio-agent-'));
  fs.writeFileSync(path.join(dir, 'in.wav'), WAV);
});
afterAll(async () => {
  process.env = saved;
  fs.rmSync(dir, { recursive: true, force: true });
  server.closeAllConnections();
  await new Promise(resolve => server.close(resolve));
});

let warn: jest.SpyInstance;
beforeEach(() => {
  requests.length = 0;
  failures = 0;
  process.env.OPENAI_API_KEY = 'env-key';
  process.env.ELEVENLABS_API_KEY = 'eleven-key';
  delete process.env.OPENAI_BASE_URL;
  warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
  jest.spyOn(globalThis, 'fetch').mockImplementation((url: any, init?: any) =>
    realFetch(String(url).replace(/^https:\/\/(api\.openai\.com|api\.elevenlabs\.io)/, origin), init));
});
afterEach(() => jest.restoreAllMocks());

describe('AudioAgent.speak', () => {
  it('saves the speech with `output` and with say()', async () => {
    const output = path.join(dir, 'a.mp3');
    const { audio } = await new AudioAgent().speak('hi', { output });
    expect(fs.readFileSync(output)).toEqual(SOUND);
    expect(Buffer.isBuffer(audio)).toBe(true);
    expect(await new AudioAgent().say('hi', path.join(dir, 'b.mp3'))).toBe(path.join(dir, 'b.mp3'));
    expect(fs.readFileSync(path.join(dir, 'b.mp3'))).toEqual(SOUND);
  });

  it('takes its settings from `audio`, its own key and its own address', async () => {
    const agent = new AudioAgent({
      llm: 'kokoro', apiKey: 'own-key', baseURL: `${origin}/other/v1`,
      audio: { voice: 'nova', speed: 1.2, responseFormat: 'wav' },
    });
    expect(JSON.stringify(agent)).not.toContain('own-key');
    expect((await agent.speak('hi')).format).toBe('wav');
    expect(requests[0].url).toBe('/other/v1/audio/speech');
    expect(requests[0].headers.authorization).toBe('Bearer own-key');
    expect(json()).toEqual({ model: 'kokoro', input: 'hi', voice: 'nova', speed: 1.2, response_format: 'wav' });
  });

  it('reads the provider from the model name, and does not send an OpenAI voice to ElevenLabs', async () => {
    await new AudioAgent({ llm: 'elevenlabs/eleven_multilingual_v2' }).speak('hi', { format: 'pcm', speed: 1.1 });
    expect(requests[0].url).toBe('/v1/text-to-speech/21m00Tcm4TlvDq8ikWAM?output_format=pcm_24000');
    expect(requests[0].headers['xi-api-key']).toBe('eleven-key');
    expect(json()).toMatchObject({ text: 'hi', model_id: 'eleven_multilingual_v2', voice_settings: { speed: 1.1 } });
  });

  it('says that a format is not offered, before any request', async () => {
    await expect(new AudioAgent({ provider: 'elevenlabs' }).speak('hi', { format: 'flac' })).rejects.toThrow(/ElevenLabs.*flac/);
    expect(requests).toHaveLength(0);
  });
});

describe('AudioAgent.transcribe', () => {
  it('sends the file under its real type, and the language as gpt-transcribe reads it', async () => {
    const agent = new AudioAgent({ language: 'ta' });
    expect((await agent.transcribe(path.join(dir, 'in.wav'))).text).toBe('hello world');
    expect(await agent.listen(WAV)).toBe('hello world');
    for (const i of [0, 1]) {
      const sent = await form(i);
      expect(sent.get('model')).toBe('gpt-transcribe');
      expect(sent.get('languages[]')).toBe('ta');
      expect(sent.has('language')).toBe(false);
      expect(sent.get('response_format')).toBe('json');
      expect((sent.get('file') as File).name).toBe('audio.wav');
      expect(Buffer.from(await (sent.get('file') as File).arrayBuffer())).toEqual(WAV);
    }
  });

  it('uses a transcription model given as the model of the agent or of the call', async () => {
    await new AudioAgent({ llm: 'openai/gpt-4o-transcribe' }).transcribe(WAV);
    await new AudioAgent().transcribe(WAV, { model: 'gpt-4o-transcribe', prompt: 'Rex', temperature: 0.2 });
    const [first, second] = [await form(0), await form(1)];
    expect([first.get('model'), second.get('model')]).toEqual(['gpt-4o-transcribe', 'gpt-4o-transcribe']);
    expect([second.get('prompt'), second.get('temperature')]).toEqual(['Rex', '0.2']);
  });

  it('asks a model that has them for times, and says when OpenAI turns it off', async () => {
    const result = await new AudioAgent().transcribe(WAV, { timestamps: true, segments: true });
    expect(result).toMatchObject({ duration: 1.5, words: [{ word: 'hello', start: 0, end: 0.7 }], segments: [{ text: 'hello world', start: 0, end: 1.5 }] });
    const sent = await form();
    expect(sent.get('model')).toBe('whisper-1');
    expect(sent.getAll('timestamp_granularities[]')).toEqual(['word', 'segment']);
    expect(warn.mock.calls.flat().join()).toContain('February 26, 2027');
  });

  it('downloads a link itself, and refuses one that is gone', async () => {
    await new AudioAgent().transcribe(`${origin}/recording.wav`);
    expect(Buffer.from(await ((await form()).get('file') as File).arrayBuffer())).toEqual(WAV);
    await expect(new AudioAgent().transcribe(`${origin}/gone.wav`)).rejects.toThrow(/404/);
    await expect(transcribe({ audio: `${origin}/gone.wav` })).rejects.toThrow(/404/);
    expect(requests).toHaveLength(1);
  });

  it('tries again when the server is busy', async () => {
    failures = 1;
    expect((await new AudioAgent().transcribe(WAV)).text).toBe('hello world');
    expect(requests).toHaveLength(2);
  });
});

describe('generateSpeech() and transcribe()', () => {
  it('ElevenLabs gets the speed and the format', async () => {
    const result = await generateSpeech({ model: 'elevenlabs/eleven_flash_v2_5', text: 'hi', voice: 'v1', format: 'opus', speed: 0.9 });
    expect(result.format).toBe('opus');
    expect(requests[0].url).toBe('/v1/text-to-speech/v1?output_format=opus_48000_64');
    expect(json()).toMatchObject({ model_id: 'eleven_flash_v2_5', voice_settings: { speed: 0.9 } });
  });

  it('sends provider options', async () => {
    await generateSpeech({ model: 'openai/tts-1', text: 'hi', providerOptions: { instructions: 'Whisper.' } });
    await transcribe({ audio: WAV, providerOptions: { openai: { keywords: ['Rex', 'Ada'] } } });
    expect(json().instructions).toBe('Whisper.');
    expect((await form(1)).getAll('keywords[]')).toEqual(['Rex', 'Ada']);
  });

  it('returns subtitles when asked for them', async () => {
    const { text } = await transcribe({ model: 'openai/whisper-1', audio: WAV, format: 'srt' });
    expect(text).toContain('00:00:00,000 --> 00:00:01,000');
    // gpt-transcribe, the usual default, refuses these formats.
    await transcribe({ audio: WAV, format: 'vtt' });
    expect((await form(1)).get('model')).toBe('whisper-1');
  });

  it('reads a path, base64 and a data URI', async () => {
    for (const audio of [path.join(dir, 'in.wav'), WAV.toString('base64'), `data:audio/wav;base64,${WAV.toString('base64')}`]) {
      await transcribe({ audio });
    }
    for (const i of [0, 1, 2]) expect(Buffer.from(await ((await form(i)).get('file') as File).arrayBuffer())).toEqual(WAV);
    await expect(transcribe({ audio: './missing.mp3' })).rejects.toThrow(/Cannot read the audio "\.\/missing\.mp3"/);
  });

  it('leaves out a temperature that gpt-transcribe does not take, and says so', async () => {
    await transcribe({ audio: WAV, temperature: 0.4 });
    expect((await form()).has('temperature')).toBe(false);
    expect(warn.mock.calls.flat().join()).toMatch(/temperature/);
  });

  it('names what is missing for other providers, and refuses unknown ones', async () => {
    await expect(transcribe({ model: 'deepgram/nova-3', audio: WAV })).rejects.toThrow('npm install ai @ai-sdk/deepgram');
    await expect(generateSpeech({ model: 'acme/voice', text: 'hi' })).rejects.toThrow(/not supported.*acme\/voice/);
  });
});

describe('voice providers', () => {
  it('OpenAI uses the model and address it is given', async () => {
    const voice = new OpenAIVoiceProvider({ apiKey: 'k', model: 'kokoro', baseURL: `${origin}/other/v1` });
    expect(await voice.speak('hi', { format: 'ogg' })).toEqual(SOUND);
    expect(requests[0].url).toBe('/other/v1/audio/speech');
    expect(json()).toMatchObject({ model: 'kokoro', response_format: 'opus' });
  });

  it('listens to a stream', async () => {
    const stream = new Response(new Uint8Array(WAV)).body!;
    expect(await new OpenAIVoiceProvider({ apiKey: 'k' }).listen(stream)).toBe('hello world');
    expect(Buffer.from(await ((await form()).get('file') as File).arrayBuffer())).toEqual(WAV);
  });

  it('ElevenLabs uses its model, a current one by default', async () => {
    await new ElevenLabsVoiceProvider({ apiKey: 'k' }).speak('hi');
    await new ElevenLabsVoiceProvider({ apiKey: 'k', model: 'eleven_v4' }).speak('hi', { format: 'wav', speed: 1.1 });
    expect([json(0).model_id, json(1).model_id]).toEqual(['eleven_multilingual_v2', 'eleven_v4']);
    expect(requests[1].url).toContain('output_format=wav_24000');
  });
});
