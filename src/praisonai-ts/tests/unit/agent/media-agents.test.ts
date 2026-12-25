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
const SPEECH = Buffer.from([0xff, 0xfb, 0x90, 0x44, 1, 2, 3, 4, 5]);

interface Seen { url: string; type: string; body: Buffer }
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
      requests.push({ url: req.url!, type: String(req.headers['content-type']), body: Buffer.concat(chunks) });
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
      const text = 'a cat, a mat';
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

describe('ImageAgent', () => {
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
  *.jpg) echo "$@" > "${dir}/args"; out=$(dirname "$last"); for n in 1 2 3; do printf "frame$n" > "$out/frame-0000$n.jpg"; done;;
  *) echo "  Duration: 00:01:00.00, start: 0" >&2; exit 1;;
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
  });
});
