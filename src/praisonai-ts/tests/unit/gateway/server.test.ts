/** The gateway over real sockets, with a real Agent and a local model server. */
import { createHmac } from 'crypto';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import WebSocket from 'ws';
import { Agent, Bot } from '../../../src/index';
import { GatewayClient } from '../../../src/gateway/client';
import { WebSocketGateway } from '../../../src/gateway/server';
import { PairingStore } from '../../../src/bots/pairing';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { startPlatformApi } from '../../helpers/platform-api';

let model: ModelServer;
let gateway: WebSocketGateway;
const clients: GatewayClient[] = [];
const makeAgent = (extra: any = {}) => new Agent({ name: 'helper', instructions: 'You repeat.', llm: 'openai/gpt-6-luna', baseURL: model.url, apiKey: 'dummy', verbose: false, ...extra } as any);
const connect = async (options: any = {}) => {
  const client = new GatewayClient({ url: gateway.url, agentId: 'helper', ...options });
  clients.push(client);
  await client.connect();
  return client;
};
const until = async (done: () => unknown) => {
  for (const end = Date.now() + 3000; !done();) {
    if (Date.now() > end) throw new Error('timed out');
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
};
/** What a client that is not ours sees. */
const raw = (url: string, options: any, ...frames: unknown[]) => new Promise<{ frames: any[]; code: number }>((resolve) => {
  const seen: any[] = [];
  const socket = new WebSocket(url, options);
  socket.on('open', () => frames.forEach((frame) => socket.send(JSON.stringify(frame))));
  socket.on('message', (data) => {
    seen.push(JSON.parse(String(data)));
    if (seen.at(-1).status === 'final' || seen.at(-1).type === 'error' || frames.length === 1) socket.close();
  });
  socket.on('close', (code) => resolve({ frames: seen, code }));
  socket.on('error', () => undefined);
});

beforeEach(async () => {
  model = await startModelServer((request) => ({
    text: `heard ${request.messages.filter((m) => m.role === 'user').map((m) => m.content).join(' and ')}`,
  }));
});
afterEach(async () => {
  clients.splice(0).forEach((client) => client.close());
  await gateway?.stop();
  await model.close();
});

it('streams an answer, and keeps the conversations of two clients apart', async () => {
  gateway = new WebSocketGateway({ port: 0, agents: { helper: makeAgent() } });
  await gateway.start();
  const [ann, bob] = [await connect(), await connect()];
  expect(await Promise.all([ann.send('Ann'), bob.send('Bob')])).toEqual(['heard Ann', 'heard Bob']);
  const tokens: string[] = [];
  for await (const token of ann.stream('more')) tokens.push(token);
  expect(tokens.length).toBeGreaterThan(1);
  expect(tokens.join('')).toBe('heard Ann and more');
});

it('speaks the frames of the Python gateway', async () => {
  gateway = new WebSocketGateway({ port: 0, agents: [makeAgent()] });
  await gateway.start();
  const { frames } = await raw(gateway.url, {},
    { type: 'hello', agent_id: 'helper', protocol_min: 1, protocol_max: 1, capabilities: ['streaming'], session_id: 'mine' },
    { type: 'ping' }, { type: 'message', content: 'hi', request_id: 'r1' }, { type: 'message', content: 'other', request_id: 'r1' });
  expect(frames[0]).toMatchObject({
    type: 'hello_ok', protocol: 1, session_id: 'mine', resumed: false, cursor: 0,
    features: { methods: ['message', 'leave', 'abort'], events: expect.arrayContaining(['token_stream', 'stream_end']) },
    policy: { max_payload: 1048576, heartbeat_ms: 30000 },
  });
  expect(frames.slice(1, 4)).toEqual([
    { type: 'pong' },
    { type: 'response', status: 'accepted', content: 'Started processing.', session_id: 'mine', request_id: 'r1' },
    { type: 'response', status: 'error', reason: 'request-conflict', session_id: 'mine', request_id: 'r1' },
  ]);
  const live = frames.slice(4);
  expect(live.map((f) => f.cursor)).toEqual(live.map((_, i) => i + 1));
  expect(live[0]).toMatchObject({ type: 'token_stream', source: 'helper', data: { session_id: 'mine', content: expect.any(String) } });
  expect(live.at(-1)).toMatchObject({ type: 'response', status: 'final', content: 'heard hi', outcome: { status: 'ok' }, request_id: 'r1' });

  const refused = await raw(gateway.url, {}, { type: 'hello', agent_id: 'nobody' });
  expect(refused.frames[0]).toMatchObject({ type: 'hello_error', code: 'agent_not_found' });
});

it('continues after a dropped connection and does not run a message twice', async () => {
  let release = () => {};
  model.setScript([{ text: 'late answer', waitFor: new Promise<void>((resolve) => (release = resolve)) }]);
  gateway = new WebSocketGateway({ port: 0, agents: [makeAgent()] });
  await gateway.start();
  const client = await connect();
  const answer = client.send('slow');
  await model.waitForRequests(1);
  (client as any).socket.close(); // The network goes away in the middle of the turn.
  await until(() => !client.isConnected);
  release();
  expect(await answer).toBe('late answer');
  expect(model.requests).toHaveLength(1);
});

it('cancels the running turn and the waiting messages', async () => {
  model.setScript([{ hang: true }]);
  gateway = new WebSocketGateway({ port: 0, agents: [makeAgent()] });
  await gateway.start();
  const client = await connect();
  const answers = [client.send('one'), client.send('two')].map((p) => p.catch((e) => e.message));
  await model.waitForRequests(1);
  client.abort(true);
  expect(await Promise.all(answers)).toEqual(['Cancelled.', 'Cancelled.']);
  await model.waitForAborts(1);
  model.setScript([{ text: 'fresh' }]);
  expect(await client.send('three')).toBe('fresh');
  expect(model.requests).toHaveLength(2);
});

it('lets nobody in without the token, or from another web page', async () => {
  await expect(new WebSocketGateway({ host: '0.0.0.0', port: 0 }).start()).rejects.toThrow('GATEWAY_AUTH_TOKEN');
  gateway = new WebSocketGateway({ port: 0, authToken: 'secret', agents: [makeAgent()], allowedOrigins: ['https://app.example'] });
  await gateway.start();
  await expect(connect()).rejects.toMatchObject({ code: 'auth_required', nextStep: 'reauthenticate' });
  expect(await (await connect({ token: 'secret' })).send('hi')).toBe('heard hi');
  const headers = { authorization: 'Bearer secret' };
  const hello = { type: 'hello', agent_id: 'helper' };
  expect((await raw(gateway.url, { headers }, hello)).frames[0].type).toBe('hello_ok');
  const evil = await raw(gateway.url, { headers, origin: 'https://evil.example' }, hello);
  expect([evil.frames[0].code, evil.code]).toEqual(['origin_not_allowed', 4003]);
  expect((await raw(gateway.url, { headers, origin: 'https://app.example' }, hello)).frames[0].type).toBe('hello_ok');

  const http = `http://127.0.0.1:${gateway.port}`;
  expect(await (await fetch(`${http}/health`)).json()).toEqual({ status: 'healthy' });
  expect(await (await fetch(`${http}/health`, { headers })).json()).toMatchObject({ status: 'healthy', agents: 1 });
  expect((await fetch(`${http}/info`)).status).toBe(401);
  expect((await fetch(`${http}/api/pairing/pending`)).status).toBe(401);
  expect(JSON.stringify(gateway)).not.toContain('secret');
});

it("lets every web page in with '*', but only with the token", async () => {
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
  const hello = { type: 'hello', agent_id: 'helper' };
  const origin = 'https://any.example';
  gateway = new WebSocketGateway({ port: 0, agents: [makeAgent()], allowedOrigins: ['*'] });
  await gateway.start();
  expect((await raw(gateway.url, { origin }, hello)).frames[0].code).toBe('origin_not_allowed');
  expect(warn.mock.calls.join()).toContain('has no effect without a token');
  await gateway.stop();
  warn.mockRestore();

  gateway = new WebSocketGateway({ port: 0, authToken: 'secret', agents: [makeAgent()], allowedOrigins: ['*'] });
  await gateway.start();
  expect((await raw(gateway.url, { origin }, hello)).frames[0].code).toBe('auth_required');
  expect((await raw(gateway.url, { origin, headers: { authorization: 'Bearer secret' } }, hello)).frames[0].type).toBe('hello_ok');
});

it('without a token serves this machine only, also when a web page points its own name here', async () => {
  gateway = new WebSocketGateway({ port: 0, agents: [makeAgent()] });
  await gateway.start();
  const { frames } = await raw(gateway.url, { headers: { host: `evil.example:${gateway.port}` }, origin: `http://evil.example:${gateway.port}` }, { type: 'hello', agent_id: 'helper' });
  expect(frames[0].code).toBe('auth_required');
});

it('runs a bot at /webhooks/<platform> with the first agent, and approves its users', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gw-'));
  const pairingStore = new PairingStore({ storeDir: dir });
  const api = await startPlatformApi(({ path: p }) => (p.includes('/messages') ? { messages: [{ id: 'x' }] } : { display_phone_number: '1' }));
  const bot = new Bot('whatsapp', { token: 't', phoneNumberId: '1', appSecret: 'shh', apiUrl: api.url, unknownUserPolicy: 'pair', pairingStore });
  gateway = new WebSocketGateway({ port: 0, agents: [makeAgent()], channels: [bot], pairingStore });
  await gateway.start();
  const http = `http://127.0.0.1:${gateway.port}`;
  const say = (id: string) => {
    const body = JSON.stringify({ entry: [{ changes: [{ value: { metadata: { phone_number_id: '1' }, messages: [{ id, from: '44', type: 'text', text: { body: 'hi' } }] } }] }] });
    return fetch(`${http}/webhooks/whatsapp`, { method: 'POST', body, headers: { 'x-hub-signature-256': `sha256=${createHmac('sha256', 'shh').update(body).digest('hex')}` } });
  };
  expect((await say('a')).status).toBe(200);
  const [{ body: asked }] = await api.waitFor('/messages');
  const code = /code: (\w{8})/.exec(asked.text.body)![1];
  const post = (action: string, body: unknown) => fetch(`${http}/api/pairing/${action}`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }).then((r) => r.status);
  expect(await (await fetch(`${http}/api/pairing/pending`)).json()).toMatchObject({ pending: [{ channel_type: 'whatsapp', channel_id: '44' }] });
  expect(await post('approve', { channel_type: 'whatsapp', code: 'WRONGONE' })).toBe(404);
  expect(await post('approve', { channel_type: 'whatsapp', code })).toBe(200);
  await say('b');
  await (await bot.adapter()).idle();
  expect(api.to('/messages').at(-1)!.body.text.body).toBe('heard hi');
  expect(gateway.health()).toMatchObject({ channels: { whatsapp: { running: true } } });
  expect(await post('revoke', { channel_type: 'whatsapp', channel_id: '44' })).toBe(200);
  await gateway.stop();
  expect(bot.isRunning).toBe(false);
  await api.close();
  fs.rmSync(dir, { recursive: true, force: true });
});

it('refuses a message it cannot read, and stays up', async () => {
  gateway = new WebSocketGateway({ port: 0, agents: { helper: makeAgent() } });
  await gateway.start();
  const odd = { toString: 1, valueOf: 1 };
  const hello = { type: 'hello', agent_id: 'helper' };
  expect((await raw(gateway.url, {}, { type: 'hello', agent_id: odd }, hello)).frames[0]).toEqual({ type: 'error', message: 'Invalid message' });
  expect((await raw(gateway.url, {}, hello, { type: odd })).frames[1]).toEqual({ type: 'error', message: 'Invalid message' });
  expect(await (await connect()).send('hi')).toBe('heard hi');
});
