/**
 * The media agents over a real local HTTP server: what matters is whether the
 * picture or the sound itself is in the request, which a mocked client hides.
 */
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { AddressInfo } from 'node:net';
import { ImageAgent } from '../../../src/agent/image';
import { AudioAgent } from '../../../src/agent/audio';
import { VideoAgent } from '../../../src/agent/video';
import { VisionAgent } from '../../../src/agent/vision';

jest.unmock('openai');

const IMAGE_URL = 'https://example.com/photo.jpg';
const PICTURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 13, 10, 26, 10, 0, 1, 2]);
const SPEECH = Buffer.from([0xff, 0xfb, 0x90, 0x44, 1, 2, 3, 4, 5]);

interface Seen { url: string; type: string; body: Buffer; auth?: string }
const requests: Seen[] = [];
let server: http.Server;
let dir: string;
/** Whether whisper-1 answers with word times. */
let withWords = true;
const saved = { ...process.env };

beforeAll(async () => {
  server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on('data', c => chunks.push(c));
    req.on('end', () => {
      requests.push({ url: req.url!, type: String(req.headers['content-type']), body: Buffer.concat(chunks), auth: req.headers.authorization });
      if (req.url!.endsWith('/audio/speech')) {
        res.writeHead(200, { 'content-type': 'audio/mpeg' });
        return res.end(SPEECH);
      }
      if (req.url!.endsWith('/audio/transcriptions')) {
        res.writeHead(200, { 'content-type': 'application/json' });
        return res.end(JSON.stringify({
          text: 'hello world', language: 'english', duration: 1.5,
          segments: [{ id: 0, seek: 0, start: 0, end: 1.5, text: 'hello world', tokens: [], temperature: 0, avg_logprob: 0, compression_ratio: 1, no_speech_prob: 0 }],
          ...(String(Buffer.concat(chunks)).includes('whisper-1') && withWords
            ? { words: [{ word: 'hello', start: 0, end: 0.7 }, { word: 'world', start: 0.8, end: 1.5 }] }
            : {}),
        }));
      }
      if (req.url!.includes('/images/')) {
        res.writeHead(200, { 'content-type': 'application/json' });
        return res.end(JSON.stringify({ created: 1, data: [{ b64_json: PICTURE.toString('base64') }, { b64_json: PICTURE.toString('base64') }] }));
      }
      if (req.url === '/photo.png') {
        res.writeHead(200, { 'content-type': 'image/png' });
        return res.end(PICTURE);
      }
      const text = String(Buffer.concat(chunks)).includes('lined.jpg') ? '1. a cat\n2. a mat' : 'a cat, a mat';
      const base = { id: 'c1', created: 1, model: 'gpt-4o' };
      if (JSON.parse(String(Buffer.concat(chunks))).stream) {
        res.writeHead(200, { 'content-type': 'text/event-stream' });
        const event = (delta: object, finish_reason: string | null) =>
          `data: ${JSON.stringify({ ...base, object: 'chat.completion.chunk', choices: [{ index: 0, delta, finish_reason }] })}\n\n`;
        return res.end(event({ role: 'assistant', content: text }, null) + event({}, 'stop') + 'data: [DONE]\n\n');
      }
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({
        ...base, object: 'chat.completion',
        choices: [{ index: 0, message: { role: 'assistant', content: text }, finish_reason: 'stop' }],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      }));
    });
  });
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  process.env.OPENAI_API_KEY = 'test-key';
  process.env.OPENAI_BASE_URL = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`;
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'media-agents-'));
});

afterAll(async () => {
  process.env = saved;
  fs.rmSync(dir, { recursive: true, force: true });
  server.closeAllConnections();
  await new Promise(resolve => server.close(resolve));
});

beforeEach(() => { requests.length = 0; withWords = true; });
afterEach(() => { process.env.PATH = saved.PATH; });

/** Parts of the last user message of request `index`. */
function userParts(index = 0): any[] {
  const { messages } = JSON.parse(String(requests[index].body));
  const { content } = messages[messages.length - 1];
  return Array.isArray(content) ? content : [{ type: 'text', text: content }];
}
const imageUrls = (index = 0) => userParts(index).filter(p => p.type === 'image_url').map(p => p.image_url.url);

describe('VisionAgent', () => {
  const vision = () => new VisionAgent({ llm: 'gpt-4o', verbose: false });

  it('reads a list of objects with one on each line', async () => {
    expect(await vision().detectObjects('https://example.com/lined.jpg')).toEqual(['a cat', 'a mat']);
  });

  it('sends the picture with every method', async () => {
    const agent = vision();
    expect((await agent.analyze(IMAGE_URL)).description).toBe('a cat, a mat');
    await agent.ask('How many cats?', IMAGE_URL);
    await agent.describe(IMAGE_URL);
    expect(await agent.detectObjects(IMAGE_URL)).toEqual(['a cat', 'a mat']);
    await agent.extractText(IMAGE_URL);
    expect(requests.map((_, i) => imageUrls(i))).toEqual(Array(5).fill([IMAGE_URL]));
    expect(userParts(1)[0].text).toContain('How many cats?');
  });

  it('reads a local file, whatever its extension', async () => {
    const file = path.join(dir, 'scan.bin');
    fs.writeFileSync(file, 'pixels');
    await vision().analyze(file);
    expect(imageUrls()).toEqual([`data:image/png;base64,${Buffer.from('pixels').toString('base64')}`]);
  });

  it('sends a file with an unknown extension as PNG, also one named like an object member', async () => {
    const file = path.join(dir, 'picture.constructor');
    fs.writeFileSync(file, 'pixels');
    await vision().analyze(file);
    expect(imageUrls()[0]).toMatch(/^data:image\/png;base64,/);
  });

  it('refuses a missing file instead of asking about nothing', async () => {
    await expect(vision().analyze(path.join(dir, 'missing.png'))).rejects.toThrow(/Cannot read the image/);
    expect(requests).toHaveLength(0);
  });
});

describe('VisionAgent options', () => {
  const picture = (index = 0) => userParts(index).filter(p => p.type === 'image_url').map(p => p.image_url);

  it('sends the detail level of the agent, and that of one call', async () => {
    const agent = new VisionAgent({ llm: 'gpt-4o', verbose: false, vision: { detail: 'low' } });
    await agent.analyze(IMAGE_URL);
    await agent.ask('How many?', IMAGE_URL, { detail: 'high' });
    const plain = new VisionAgent({ llm: 'gpt-4o', verbose: false });
    await plain.extractText(IMAGE_URL);
    await plain.describe(IMAGE_URL);
    expect([0, 1, 2, 3].map(i => picture(i)[0].detail)).toEqual(['low', 'high', 'high', undefined]);
  });

  it('compares pictures in one request, and needs two', async () => {
    const agent = new VisionAgent({ llm: 'gpt-4o', verbose: false });
    expect(await agent.compare([IMAGE_URL, 'data:image/png;base64,AAAA'], { prompt: 'What changed?' })).toBe('a cat, a mat');
    expect(requests).toHaveLength(1);
    expect(imageUrls()).toEqual([IMAGE_URL, 'data:image/png;base64,AAAA']);
    expect(userParts()[0].text).toContain('What changed?');
    await expect(agent.compare([IMAGE_URL])).rejects.toThrow(/at least 2 images/i);
  });

  it('answers each question by itself, without the pictures before it', async () => {
    const agent = new VisionAgent({ llm: 'gpt-4o', verbose: false });
    await agent.ask('First?', IMAGE_URL);
    await agent.ask('Second?', IMAGE_URL);
    expect(String(requests[1].body)).not.toContain('First?');
  });

  it('uses its own key, address, model and answer length', async () => {
    const address = process.env.OPENAI_BASE_URL!;
    process.env.OPENAI_BASE_URL = 'http://127.0.0.1:9/v1';
    try {
      const agent = new VisionAgent({ model: 'gpt-4o', verbose: false, apiKey: 'own-key', baseURL: address, vision: { maxTokens: 77 } });
      await agent.analyze(IMAGE_URL, { prompt: 'What does this chart show?', model: 'gpt-4o-mini' });
      expect(JSON.stringify(agent)).not.toContain('own-key');
    } finally {
      process.env.OPENAI_BASE_URL = address;
    }
    expect(requests[0].auth).toBe('Bearer own-key');
    expect(JSON.parse(String(requests[0].body))).toMatchObject({ model: 'gpt-4o-mini', max_tokens: 77 });
    expect(userParts()[0].text).toContain('What does this chart show?');
  });

  it('stops waiting after `timeout` seconds', async () => {
    const silent = http.createServer(() => {});
    await new Promise<void>(resolve => silent.listen(0, '127.0.0.1', resolve));
    const agent = new VisionAgent({
      llm: 'gpt-4o', verbose: false, apiKey: 'k', baseURL: `http://127.0.0.1:${(silent.address() as AddressInfo).port}/v1`, vision: { timeout: 0.1 },
    });
    try {
      await expect(agent.analyze(IMAGE_URL)).rejects.toThrow();
    } finally {
      silent.closeAllConnections();
      silent.close();
    }
  });
});

describe('ImageAgent', () => {
  it('asks for a paid image once when the answer does not come in time', async () => {
    const gaveUp = Object.assign(new TypeError('fetch failed'), { cause: Object.assign(new Error('Headers Timeout Error'), { code: 'UND_ERR_HEADERS_TIMEOUT' }) });
    const fetch = jest.spyOn(globalThis, 'fetch').mockRejectedValue(gaveUp);
    try {
      await expect(new ImageAgent({ verbose: false }).generate({ prompt: 'a cat' })).rejects.toThrow(/timed out/);
      expect(fetch).toHaveBeenCalledTimes(1);
    } finally {
      fetch.mockRestore();
    }
  });

  const file = (name: string) => {
    const at = path.join(dir, name);
    fs.writeFileSync(at, PICTURE);
    return at;
  };
  const form = (index = 0) => new Response(new Uint8Array(requests[index].body), { headers: { 'content-type': requests[index].type } }).formData();

  it('generate saves the pictures when asked, one file for each', async () => {
    const output = path.join(dir, 'made.png');
    const images = await new ImageAgent().generate({ prompt: 'a fox', n: 2, output });
    expect(images).toHaveLength(2);
    expect(fs.readFileSync(output)).toEqual(PICTURE);
    expect(fs.readFileSync(path.join(dir, 'made-2.png'))).toEqual(PICTURE);
    expect(JSON.parse(String(requests[0].body))).not.toHaveProperty('output');
  });

  it('edit sends the pictures, the mask and the prompt', async () => {
    const images = await new ImageAgent().edit({ image: file('a.png'), mask: file('m.png'), prompt: 'Add a sunset', size: '1024x1024' });
    expect(images[0]).toBe(`data:image/png;base64,${PICTURE.toString('base64')}`);
    expect(requests[0].url).toBe('/v1/images/edits');
    const sent = await form();
    expect([sent.get('model'), sent.get('prompt'), sent.get('size')]).toEqual(['gpt-image-2.5-flare', 'Add a sunset', '1024x1024']);
    for (const field of ['image', 'mask']) {
      expect(Buffer.from(await (sent.get(field) as File).arrayBuffer())).toEqual(PICTURE);
    }
    expect((sent.get('image') as File).type).toBe('image/png');
  });

  it('edit takes links and several pictures', async () => {
    const link = process.env.OPENAI_BASE_URL!.replace('/v1', '/photo.png');
    await new ImageAgent().edit({ image: [link, `data:image/png;base64,${PICTURE.toString('base64')}`], prompt: 'Join them' });
    const sent = (await form(1)).getAll('image[]') as File[];
    expect(await Promise.all(sent.map(async part => Buffer.from(await part.arrayBuffer())))).toEqual([PICTURE, PICTURE]);
  });

  it('variation works with the models of today, and with dall-e-2 where a server has it', async () => {
    await new ImageAgent().variation({ image: file('a.png'), n: 2 });
    await new ImageAgent({ imageModel: 'dall-e-2' }).variation({ image: file('a.png') });
    expect(requests.map(r => r.url)).toEqual(['/v1/images/edits', '/v1/images/variations']);
    expect((await form(0)).get('prompt')).toMatch(/variation/i);
  });

  it("generate uses Google's image models through the AI SDK", async () => {
    const real = globalThis.fetch;
    const asked: Array<{ url: string; body: any }> = [];
    const spy = jest.spyOn(globalThis, 'fetch').mockImplementation(async (url: any, init?: any) => {
      if (!String(url).includes('generativelanguage')) return real(url, init);
      asked.push({ url: String(url), body: JSON.parse(init.body) });
      return Response.json({ candidates: [{ content: { parts: [{ inlineData: { mimeType: 'image/png', data: PICTURE.toString('base64') } }] }, finishReason: 'STOP' }] });
    });
    process.env.GOOGLE_GENERATIVE_AI_API_KEY = 'g';
    try {
      const images = await new ImageAgent({ imageModel: 'google/gemini-nano-banana-3' }).generate({ prompt: 'a fox', size: '1536x1024' });
      expect(images).toEqual([`data:image/png;base64,${PICTURE.toString('base64')}`]);
    } finally {
      spy.mockRestore();
    }
    expect(asked[0].url).toContain('/models/gemini-nano-banana-3:generateContent');
    expect(asked[0].body.generationConfig.imageConfig).toEqual({ aspectRatio: '3:2' });
  });

  it('names every variable that can hold the Google key', async () => {
    const names = ['GOOGLE_API_KEY', 'GEMINI_API_KEY', 'GOOGLE_GENERATIVE_AI_API_KEY'];
    names.forEach((name) => { delete process.env[name]; });
    const imageModel = 'google/gemini-nano-banana-3';
    for (const agent of [new ImageAgent({ imageModel }), new ImageAgent({ imageModel, apiKey: 'k' })]) {
      await expect(agent.generate({ prompt: 'a fox' })).rejects.toThrow('Set GOOGLE_API_KEY, GEMINI_API_KEY or GOOGLE_GENERATIVE_AI_API_KEY');
    }
  });

  it('uses its own key and address for pictures and for answers', async () => {
    const address = process.env.OPENAI_BASE_URL!;
    process.env.OPENAI_BASE_URL = 'http://127.0.0.1:9/v1';
    try {
      const agent = new ImageAgent({ apiKey: 'own-key', baseURL: address });
      await agent.generate({ prompt: 'a fox' });
      await agent.analyze({ imageUrl: IMAGE_URL });
      expect(JSON.stringify(agent)).not.toContain('own-key');
    } finally {
      process.env.OPENAI_BASE_URL = address;
    }
    expect(requests.map(r => r.auth)).toEqual(['Bearer own-key', 'Bearer own-key']);
  });

  it('analyze and chat send the picture and the detail level', async () => {
    const agent = new ImageAgent();
    expect(await agent.analyze({ imageUrl: IMAGE_URL, prompt: 'What is it?', detail: 'high' })).toBe('a cat, a mat');
    await agent.chat('Colours?', IMAGE_URL);
    expect(userParts(0)).toEqual([
      { type: 'text', text: 'What is it?' },
      { type: 'image_url', image_url: { url: IMAGE_URL, detail: 'high' } },
    ]);
    expect(imageUrls(1)).toEqual([IMAGE_URL]);
  });

  it('compare sends both pictures in order', async () => {
    await new ImageAgent({ llm: 'gpt-4o' }).compare(IMAGE_URL, 'data:image/png;base64,AAAA');
    expect(imageUrls()).toEqual([IMAGE_URL, 'data:image/png;base64,AAAA']);
  });
});

describe('AudioAgent', () => {
  it('speak returns a Buffer that can be written, in the format asked for', async () => {
    const result = await new AudioAgent().speak('hi', { format: 'opus', speed: 1.5 });
    expect(Buffer.isBuffer(result.audio)).toBe(true);
    const file = path.join(dir, 'out.mp3');
    fs.writeFileSync(file, result.audio as Buffer);
    expect(fs.readFileSync(file)).toEqual(SPEECH);
    expect(result.format).toBe('opus');
    expect(JSON.parse(String(requests[0].body))).toMatchObject({ response_format: 'opus', speed: 1.5, input: 'hi' });
  });

  it('transcribe takes a path, a Buffer and an ArrayBuffer', async () => {
    const file = path.join(dir, 'in.mp3');
    fs.writeFileSync(file, SPEECH);
    const agent = new AudioAgent();
    for (const input of [file, SPEECH, new Uint8Array(SPEECH).buffer]) {
      expect((await agent.transcribe(input)).text).toBe('hello world');
    }
    for (const request of requests) {
      expect(request.body.includes(SPEECH)).toBe(true);
      expect(String(request.body)).not.toContain('name="language"');
    }
  });

  it('transcribe sends a language hint and returns times', async () => {
    const result = await new AudioAgent({ language: 'fr' }).transcribe(SPEECH, { segments: true });
    expect(String(requests[0].body)).toMatch(/name="language"\s+fr/);
    expect(result).toMatchObject({ duration: 1.5, segments: [{ text: 'hello world', start: 0, end: 1.5 }] });
  });

  it('transcribe asks for word times and returns them', async () => {
    const result = await new AudioAgent({ language: 'fr' }).transcribe(SPEECH, { timestamps: true, segments: true });
    expect(result.words).toEqual([{ word: 'hello', start: 0, end: 0.7 }, { word: 'world', start: 0.8, end: 1.5 }]);
    expect(result.segments).toEqual([{ text: 'hello world', start: 0, end: 1.5 }]);
    expect(String(requests[0].body)).toMatch(/name="timestamp_granularities\[\]"\s+word/);
    expect(String(requests[0].body)).toMatch(/name="language"\s+fr/);
  });

  it('transcribe fails when word times were asked for and none came', async () => {
    withWords = false;
    await expect(new AudioAgent().transcribe(SPEECH, { timestamps: true })).rejects.toThrow(/No word timestamps/);
    expect((await new AudioAgent().transcribe(SPEECH)).words).toBeUndefined();
  });
});

describe('VideoAgent', () => {
  const video = () => new VideoAgent({ llm: 'gpt-4o', verbose: false, video: { maxFrames: 3 } });

  it('says clearly that it cannot see the video without ffmpeg', async () => {
    process.env.PATH = dir;
    await expect(video().analyze('https://example.com/v.mp4')).rejects.toThrow(/ffmpeg/);
    expect(requests).toHaveLength(0);
  });

  const onPosix = process.platform === 'win32' ? it.skip : it;
  onPosix('sends frames spread over the video', async () => {
    // Stands in for ffmpeg: reports a length, then writes three pictures and its arguments.
    const bin = path.join(dir, 'bin');
    fs.mkdirSync(bin);
    fs.writeFileSync(path.join(bin, 'ffmpeg'), `#!/bin/sh
for last; do :; done
case "$last" in
  *sound.mp3) printf "ID3sound" > "$last";;
  *.jpg) echo "$@" > "${dir}/args"; out=$(dirname "$last"); for n in 1 2 3; do printf "frame$n" > "$out/frame-0000$n.jpg"; done;;
  *) echo "  Duration: 00:01:00.00, start: 0" >&2; echo "  Stream #0:1: Audio: aac" >&2; exit 1;;
esac
`, { mode: 0o755 });
    process.env.PATH = `${bin}${path.delimiter}${saved.PATH}`;

    const result = await video().analyze('/videos/v.mp4');
    expect(result).toMatchObject({ description: 'a cat, a mat', duration: 60, metadata: { frameTimestamps: [0, 20, 40] } });
    expect(imageUrls()).toEqual(
      ['frame1', 'frame2', 'frame3'].map(f => `data:image/jpeg;base64,${Buffer.from(f).toString('base64')}`)
    );
    expect(userParts()[0].text).toContain('0s, 20s, 40s');
    expect(fs.readFileSync(path.join(dir, 'args'), 'utf8')).toContain('-i file:/videos/v.mp4');
    expect(result).not.toHaveProperty('transcript');

    requests.length = 0;
    const heard = await new VideoAgent({ llm: 'gpt-4o', verbose: false, video: { transcribeAudio: true } }).analyze('/videos/v.mp4');
    expect(heard.transcript).toBe('hello world');
    expect(String(requests[0].body)).toContain('ID3sound');
    expect(userParts(1)[0].text).toContain('hello world');
  });
});
