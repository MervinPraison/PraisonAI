/** VideoAgent making videos, over a local server that speaks Google's Interactions and Files APIs. */
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { AddressInfo } from 'node:net';
import { VideoAgent, type VideoConfig } from '../../../src/agent/video';
import { allowModelRequests, ModelRequestBlocked } from '../../../src/model-harness/guard';

const MP4 = Buffer.from('\0\0\0\x18ftypmp42 a video', 'latin1');
const PNG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 1, 2, 3]);

interface Seen { method: string; url: string; key?: string; body: any }
const requests: Seen[] = [];
/** Answers for the paths in it, one after the other; the last one stays. */
let script: Record<string, Array<{ status?: number; json?: unknown; bytes?: Buffer; location?: string }>>;
let server: http.Server;
let elsewhere: http.Server;
let elsewhereKeys: Array<string | undefined>;
let base: string;
let other: string;
let dir: string;
const saved = { ...process.env };

const listen = async (it: http.Server) => {
  await new Promise<void>(resolve => it.listen(0, '127.0.0.1', resolve));
  return `http://127.0.0.1:${(it.address() as AddressInfo).port}`;
};
const made = (part: object, id = 'v1_a') => ({
  id, status: 'completed', object: 'interaction',
  steps: [{ type: 'thought', content: [] }, { type: 'model_output', content: [{ type: 'video', mime_type: 'video/mp4', ...part }] }],
});
const LINK = 'https://generativelanguage.googleapis.com/v1beta/files/f1:download?alt=media';

beforeAll(async () => {
  server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on('data', c => chunks.push(c));
    req.on('end', () => {
      const body = String(Buffer.concat(chunks));
      requests.push({ method: req.method!, url: req.url!, key: req.headers['x-goog-api-key'] as string, body: body ? JSON.parse(body) : undefined });
      const answers = script[`${req.method} ${req.url}`];
      const answer = answers?.length > 1 ? answers.shift()! : answers?.[0] ?? { status: 404, json: { error: { message: `no ${req.url}` } } };
      if (answer.location) return res.writeHead(302, { location: answer.location }).end();
      res.writeHead(answer.status ?? 200, { 'content-type': answer.bytes ? 'video/mp4' : 'application/json' });
      res.end(answer.bytes ?? JSON.stringify(answer.json));
    });
  });
  elsewhere = http.createServer((req, res) => { elsewhereKeys.push(req.headers['x-goog-api-key'] as string); res.end(MP4); });
  base = `${await listen(server)}/v1beta`;
  other = await listen(elsewhere);
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'video-generation-'));
});
afterAll(async () => {
  process.env = saved;
  fs.rmSync(dir, { recursive: true, force: true });
  for (const each of [server, elsewhere]) {
    each.closeAllConnections();
    await new Promise(resolve => each.close(resolve));
  }
});
beforeEach(() => {
  requests.length = 0;
  elsewhereKeys = [];
  process.env.GOOGLE_API_KEY = 'google-key';
  script = {
    'POST /v1beta/interactions': [{ json: { id: 'v1_a', status: 'in_progress' } }],
    'GET /v1beta/interactions/v1_a': [{ json: { id: 'v1_a', status: 'in_progress' } }, { json: made({ data: MP4.toString('base64') }) }],
  };
});

const agent = (video: VideoConfig = {}, rest = {}) =>
  new VideoAgent({ verbose: false, video: { apiBase: base, pollInterval: 0.01, ...video }, ...rest });

it('start() makes a video, waits for it and saves it', async () => {
  const output = path.join(dir, 'cat.mp4');
  const video = await agent().start('A cat playing with yarn', { output });
  expect(video).toEqual({ id: 'v1_a', status: 'completed', model: 'gemini/gemini-omni-1.2-flash' });
  expect(fs.readFileSync(output)).toEqual(MP4);
  expect(requests.map(r => `${r.method} ${r.url}`)).toEqual([
    'POST /v1beta/interactions', 'GET /v1beta/interactions/v1_a', 'GET /v1beta/interactions/v1_a',
  ]);
  expect(requests.every(r => r.key === 'google-key')).toBe(true);
  expect(requests[0].body).toEqual({
    model: 'gemini-omni-1.2-flash',
    input: 'A cat playing with yarn',
    response_format: { type: 'video', delivery: 'uri', duration: '8s' },
    background: true,
  });
});

it('generate(), status(), content() and download() work one by one, from the id alone', async () => {
  const video = await agent().generate('A lake');
  expect(video.status).toBe('in_progress');
  expect((await agent().status(video.id)).status).toBe('in_progress');
  expect((await agent().waitForCompletion(video.id)).status).toBe('completed');
  expect(Buffer.from(await agent().content(video.id))).toEqual(MP4);
  const file = path.join(dir, 'lake.mp4');
  expect(await agent().download(video.id, file)).toBe(file);
  expect(fs.readFileSync(file)).toEqual(MP4);
});

it('sends seconds, size and the picture to start from', async () => {
  const picture = path.join(dir, 'start.png');
  fs.writeFileSync(picture, PNG);
  await agent({ seconds: 5, size: '1080x1920' }).generate('Move', { inputReference: picture });
  await agent({ seconds: '5' }).generate('Move', { seconds: '12', size: '3840x2160' });
  expect(requests[0].body.input).toEqual([
    { type: 'image', data: PNG.toString('base64'), mime_type: 'image/png' }, { type: 'text', text: 'Move' },
  ]);
  expect(requests[0].body.response_format).toMatchObject({ duration: '5s', aspect_ratio: '9:16', resolution: '1080p' });
  expect(requests[1].body.response_format).toMatchObject({ duration: '12s', aspect_ratio: '16:9', resolution: '4k' });
  await expect(agent().generate('x', { size: '1000x1000' })).rejects.toThrow(/1280x720/);
  expect(requests).toHaveLength(2);
});

it('remix() changes a video made before', async () => {
  await agent().remix('v1_a', 'Make the violin invisible');
  expect(requests[0].body).toMatchObject({ previous_interaction_id: 'v1_a', input: 'Make the violin invisible' });
  expect(requests[0].body.response_format).not.toHaveProperty('duration');
});

it('waits for the file of a finished video, and gives the key to no other server', async () => {
  script['POST /v1beta/interactions'] = [{ json: made({ uri: LINK }) }];
  script['GET /v1beta/files/f1'] = [{ json: { state: 'PROCESSING' } }, { json: { state: 'ACTIVE' } }];
  script['GET /v1beta/files/f1:download?alt=media'] = [{ location: `${other}/store` }];
  expect(Buffer.from(await agent().content(await agent().generate('A lake')))).toEqual(MP4);
  expect(elsewhereKeys).toEqual([undefined]);
});

it('asks without `background` where a server does not take it', async () => {
  script['POST /v1beta/interactions'] = [{ status: 400, json: { error: { message: 'background is not supported for this model' } } }, { json: made({ data: 'AAAA' }) }];
  expect((await agent().generate('A lake')).status).toBe('completed');
  expect(requests[1].body).not.toHaveProperty('background');
});

it('never pays twice: a failed request is not sent again', async () => {
  script['POST /v1beta/interactions'] = [{ status: 503, json: { error: { message: 'busy' } } }];
  await expect(agent().generate('A lake')).rejects.toThrow(/503.*busy/);
  expect(requests).toHaveLength(1);
});

it('reports a failed or refused video, and never saves one', async () => {
  const output = path.join(dir, 'none.mp4');
  script['GET /v1beta/interactions/v1_a'] = [{ json: { id: 'v1_a', status: 'failed', errors: [{ code: 'X', message: 'blocked' }] } }];
  expect(await agent().start('x')).toMatchObject({ status: 'failed', error: 'blocked' });
  await expect(agent().start('x', { output })).rejects.toThrow(/blocked/);
  script['GET /v1beta/interactions/v1_a'] = [{ json: { id: 'v1_a', status: 'completed', steps: [{ type: 'model_output', content: [{ type: 'text', text: 'I cannot make that.' }] }] } }];
  expect(await agent().start('x')).toMatchObject({ status: 'failed', error: 'I cannot make that.' });
  expect(fs.existsSync(output)).toBe(false);
});

it('stops waiting after maxWaitTime, and returns at once with wait: false', async () => {
  script['GET /v1beta/interactions/v1_a'] = [{ json: { id: 'v1_a', status: 'in_progress' } }];
  await expect(agent({ maxWaitTime: 0.05 }).start('x')).rejects.toThrow(/v1_a.*0.05 seconds/);
  requests.length = 0;
  expect((await agent().start('x', { wait: false })).status).toBe('in_progress');
  expect(requests).toHaveLength(1);
});

it('names what to use in place of models that are gone or unknown', async () => {
  await expect(agent({}, { videoModel: 'openai/sora-2' }).generate('x')).rejects.toThrow(/September 24, 2026.*gemini-omni/s);
  await expect(agent({}, { videoModel: 'gemini/veo-3.1-generate-preview' }).generate('x')).rejects.toThrow(/October 22, 2026.*gemini-omni/s);
  await expect(agent({}, { videoModel: 'runwayml/gen4_turbo' }).generate('x')).rejects.toThrow(/runwayml\/gen4_turbo.*gemini-omni/s);
  expect(requests).toHaveLength(0);
});

it('needs a key, hides it, and respects the guard', async () => {
  expect(JSON.stringify(agent({ apiKey: 'own' }))).not.toContain('own');
  await agent({ apiKey: 'own' }).generate('x');
  expect(requests[0].key).toBe('own');
  for (const name of ['GOOGLE_API_KEY', 'GEMINI_API_KEY', 'GOOGLE_GENERATIVE_AI_API_KEY']) delete process.env[name];
  await expect(agent().generate('x')).rejects.toThrow(/GOOGLE_API_KEY/);
  allowModelRequests(false);
  await expect(agent({ apiKey: 'own' }).generate('x').finally(() => allowModelRequests(true))).rejects.toBeInstanceOf(ModelRequestBlocked);
  expect(requests).toHaveLength(1);
});
