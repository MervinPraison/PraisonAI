/** The gateway over real sockets, with a real Agent and a local model server. */
import { createHmac } from 'crypto';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import WebSocket, { WebSocketServer } from 'ws';
import { Agent, Bot } from '../../../src/index';
import { GatewayClient } from '../../../src/gateway/client';
import { WebSocketGateway } from '../../../src/gateway/server';
import { PairingStore } from '../../../src/bots/pairing';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { startPlatformApi } from '../../helpers/platform-api';
import { until } from '../../helpers/wait';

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

describe('what must not wait for ever', () => {
  /** A gateway of one agent that answers with the length of the message, and the connections it has seen. */
  const plain = async (options: any = {}, chat = async (message: string) => `got ${message.length}`) => {
    gateway = new WebSocketGateway({ port: 0, agents: { helper: { name: 'helper', chat } }, ...options });
    await gateway.start();
    let connections = 0;
    const onConnection = (gateway as any).onConnection.bind(gateway);
    (gateway as any).onConnection = (...args: unknown[]) => (connections++, onConnection(...args));
    return () => connections;
  };
  const dropAll = () => [...(gateway as any).clients].forEach((client: any) => client.socket.terminate());
  /** A server that is not our gateway. */
  const fake = async (onFrame: (socket: WebSocket, frame: any) => void, options: any = {}) => {
    const server = new WebSocketServer({ port: 0, host: '127.0.0.1', ...options });
    await new Promise((resolve) => server.once('listening', resolve));
    server.on('connection', (socket) => {
      socket.on('error', () => undefined);
      socket.on('message', (data) => onFrame(socket, JSON.parse(String(data))));
    });
    fakes.push(server);
    return { server, url: `ws://127.0.0.1:${(server.address() as any).port}/ws` };
  };
  const fakes: WebSocketServer[] = [];
  const greet = (socket: WebSocket) => socket.send(JSON.stringify({ type: 'hello_ok', session_id: 's', cursor: 0 }));
  afterEach(() => fakes.splice(0).forEach((server) => {
    server.clients.forEach((socket) => socket.terminate());
    server.close();
  }));

  it.each(['/stop', 'stop', ' /STOP ', '/stop all', '/cancel'])('answers %p, and streams the next answer', async (word) => {
    gateway = new WebSocketGateway({ port: 0, agents: { helper: makeAgent() } });
    await gateway.start();
    const client = await connect();
    expect(await client.send(word)).toBe('Nothing was running.');
    const tokens: string[] = [];
    expect(await client.send('one two', (token) => tokens.push(token))).toBe('heard one two');
    expect(tokens.join('')).toBe('heard one two');
  });

  describe('a gateway that says nothing any more', () => {
    const HEARTBEAT = 100;
    const hello = (socket: WebSocket, policy?: object) => socket.send(JSON.stringify({ type: 'hello_ok', session_id: 's', cursor: 0, policy }));
    const answer = (socket: WebSocket, frame: any) => socket.send(JSON.stringify({ type: 'response', request_id: frame.request_id, status: 'ok', content: `heard ${frame.content}` }));

    it('is left for a new connection, which gets what waits', async () => {
      const seen: string[] = [];
      let first: WebSocket | undefined;
      const { url } = await fake((socket, frame) => {
        first ??= socket;
        seen.push(`${socket === first ? 1 : 2} ${frame.type}`);
        if (frame.type === 'hello') hello(socket, { heartbeat_ms: HEARTBEAT });
        else if (socket !== first && frame.type === 'ping') socket.send('{"type":"pong"}');
        else if (socket !== first) answer(socket, frame);
      });
      const frames: string[] = [];
      const client = await connect({ url, onFrame: (frame: any) => { frames.push(frame.type); } });
      expect(await client.send('hi')).toBe('heard hi');
      expect(seen).toEqual(expect.arrayContaining(['1 ping', '2 hello', '2 message']));
      const { length } = seen;
      await until(() => seen.length >= length + 5);
      expect(seen.slice(length)).toEqual(Array(5).fill('2 ping'));
      expect(frames).not.toContain('pong');
    });

    it('gets one more interval when this computer slept', async () => {
      const connections: WebSocket[] = [];
      let quiet = false;
      const { url } = await fake((socket, frame) => {
        if (frame.type === 'hello') { connections.push(socket); hello(socket, { heartbeat_ms: HEARTBEAT }); }
        if (frame.type === 'ping' && !quiet) socket.send('{"type":"pong"}');
      });
      await connect({ url });
      const { now } = Date;
      let asleep = 0;
      const clock = jest.spyOn(Date, 'now').mockImplementation(() => now() + asleep);
      asleep = 3_600_000;
      await new Promise((resolve) => setTimeout(resolve, 5 * HEARTBEAT));
      expect(connections).toHaveLength(1);
      quiet = true;
      asleep += 3_600_000;
      await until(() => connections.length === 2);
      clock.mockRestore();
    });

    it.each([undefined, {}, { heartbeat_ms: 0 }, { heartbeat_ms: 'often' }])('is not asked with the policy %j', async (policy) => {
      const seen: string[] = [];
      const { url } = await fake((socket, frame) => {
        seen.push(frame.type);
        if (frame.type === 'hello') hello(socket, policy);
      });
      await connect({ url });
      await new Promise((resolve) => setTimeout(resolve, 50));
      expect(seen).toEqual(['hello']);
    });

    it('no timer is left after close()', async () => {
      const { url } = await fake((socket, frame) => { if (frame.type === 'hello') hello(socket, { heartbeat_ms: 60_000 }); });
      const [set, clear] = [jest.spyOn(globalThis, 'setInterval'), jest.spyOn(globalThis, 'clearInterval')];
      const client = await connect({ url });
      const timer = set.mock.results[set.mock.calls.findIndex(([, every]) => every === 60_000)].value;
      client.close();
      expect(clear).toHaveBeenCalledWith(timer);
      set.mockRestore();
      clear.mockRestore();
    });
  });

  it("'/stop' cancels the running answer, and '/stop all' also what waits", async () => {
    model.setScript([{ hang: true }, { hang: true }]);
    gateway = new WebSocketGateway({ port: 0, agents: [makeAgent()] });
    await gateway.start();
    const client = await connect();
    const send = (text: string) => client.send(text).catch((error) => error.message);
    const first = send('one');
    await model.waitForRequests(1);
    expect([await send('/stop'), await first]).toEqual(['Stopped.', 'Cancelled.']);
    const waiting = [send('two'), send('three'), send('four')];
    await model.waitForRequests(2);
    expect(await send('/stop all')).toBe('Stopped.');
    expect(await Promise.all(waiting)).toEqual(['Cancelled.', 'Cancelled.', 'Cancelled.']);
    expect(model.requests).toHaveLength(2);
  });

  it('settles a stop that the gateway answers without its request_id, as Python does', async () => {
    const { url } = await fake((socket, frame) => {
      if (frame.type === 'hello') greet(socket);
      if (frame.content === '/stop all') socket.send(JSON.stringify({ type: 'aborted', session_id: 's', turn_aborted: true, pending_cancelled: 1 }));
    });
    const client = await connect({ url });
    const running = client.send('one');
    const waiting = client.send('two');
    expect(await Promise.all([client.send('/stop all'), waiting.catch((error) => error.message)])).toEqual(['Stopped.', 'Cancelled.']);
    // The final frame of the running answer is still to come.
    expect(await Promise.race([running.catch(() => 'settled'), new Promise((resolve) => setTimeout(resolve, 20, 'waits'))])).toBe('waits');
    client.close();
    await expect(running).rejects.toThrow('closed');
  });

  it('refuses a message over the limit of the gateway at once, also one that was sent while it was away', async () => {
    const connections = await plain({ maxPayload: 2000 });
    const client = await connect();
    await expect(client.send('x'.repeat(2000))).rejects.toThrow(/too long for the gateway: \d+ bytes, and it takes 2000/);
    await expect(client.send('é'.repeat(1000))).rejects.toThrow('too long');
    expect(await client.send('small')).toBe('got 5');
    expect(connections()).toBe(1);
    dropAll();
    await until(() => !client.isConnected);
    const answers = [client.send('x'.repeat(2000)).catch((error) => error.message), client.send('later')];
    expect(await Promise.all(answers)).toEqual([expect.stringContaining('too long'), 'got 5']);
    expect(connections()).toBe(2);
  });

  it('refuses the longest message when a server that gave no limit closes with 1009', async () => {
    const { url } = await fake((socket, frame) => {
      if (frame.type === 'hello') greet(socket);
      else if (frame.content !== 'short') socket.close(1009);
      else socket.send(JSON.stringify({ type: 'response', status: 'final', content: 'fine', outcome: { status: 'ok' }, request_id: frame.request_id }));
    });
    const client = await connect({ url });
    await expect(client.send('a longer message')).rejects.toThrow('too long');
    expect(await client.send('short')).toBe('fine');
  });

  it('stops, and says why, when another client continues the session', async () => {
    let end = (_answer: string) => {}; // An answer that never came would leave the gateway's async store on for later files.
    const connections = await plain({}, () => new Promise<string>((resolve) => { end = resolve; }));
    const paused: unknown[] = [];
    const first = await connect({ sessionId: 'shared', onReconnectPaused: (...reason: unknown[]) => paused.push(reason) });
    const answer = first.send('hello');
    const second = await connect({ sessionId: 'shared' });
    await expect(answer).rejects.toMatchObject({ name: 'GatewayConnectError', code: 'session_continued_elsewhere' });
    await expect(first.send('again')).rejects.toThrow('Another client continued this session');
    expect(paused).toEqual([['session_continued_elsewhere', 'do_not_retry']]);
    await new Promise((resolve) => setTimeout(resolve, 200));
    expect([first.isConnected, second.isConnected, connections()]).toEqual([false, true, 2]);
    await first.connect(); // Asked for, so it takes the session back.
    await until(() => !second.isConnected);
    expect(first.isConnected).toBe(true);
    end('late');
  });

  it('gives a client that takes a session over no pieces of the answer that was running', async () => {
    let release = () => {};
    model.setScript([{ text: 'old answer', waitFor: new Promise<void>((resolve) => (release = resolve)) }, { text: 'new answer' }]);
    gateway = new WebSocketGateway({ port: 0, agents: [makeAgent()] });
    await gateway.start();
    const first = await connect({ sessionId: 'shared' });
    const old = first.send('one').catch((error) => error.code);
    await model.waitForRequests(1);
    const second = await connect({ sessionId: 'shared' });
    const tokens: string[] = [];
    const answer = second.send('two', (token) => tokens.push(token));
    await until(() => [...(gateway as any).sessions.values()][0].queue.length);
    release();
    expect([await old, await answer, tokens.join('')]).toEqual(['session_continued_elsewhere', 'new answer', 'new answer']);
  });

  it('without reconnect, refuses what is sent after the connection was lost, until connect()', async () => {
    await plain();
    const client = await connect({ reconnect: false });
    dropAll();
    await until(() => !client.isConnected);
    await expect(client.send('hi')).rejects.toThrow('The connection to the gateway was lost.');
    await client.connect();
    expect(await client.send('hi')).toBe('got 2');
  });

  it('waits longer each time when the gateway drops it right after the greeting', async () => {
    const greetings: number[] = [];
    const { url } = await fake((socket) => (greetings.push(Date.now()), greet(socket), socket.close(1011)));
    const random = jest.spyOn(Math, 'random').mockReturnValue(0); // 250 ms, then 500 ms
    await connect({ url });
    await until(() => greetings.length === 3);
    random.mockRestore();
    expect(greetings[2] - greetings[1]).toBeGreaterThan(400);
  });

  it('ignores a frame it cannot read', async () => {
    const { url } = await fake((socket, frame) => {
      if (frame.type === 'hello') return greet(socket);
      ['not json', 'null', '7'].forEach((odd) => socket.send(odd));
      socket.send(JSON.stringify({ type: 'response', status: 'final', content: 'fine', outcome: { status: 'ok' }, request_id: frame.request_id }));
    });
    expect(await (await connect({ url })).send('hi')).toBe('fine');
  });

  it('close() ends a connect() that has no answer yet', async () => {
    let asked = 0;
    const { server, url } = await fake(() => asked++);
    const client = new GatewayClient({ url, agentId: 'helper' });
    const connecting = client.connect().catch((error) => error.message);
    await until(() => asked);
    client.close();
    expect(await connecting).toContain('closed');
    await until(() => server.clients.size === 0);
    expect(client.isConnected).toBe(false);
  });

  it('gives a client that was away every answer, also more than it may lag behind', async () => {
    const big = 'y'.repeat(5 * 1024 * 1024);
    let release = () => {};
    const waited = new Promise<void>((resolve) => (release = resolve));
    const connections = await plain({}, async () => (await waited, big));
    const client = await connect();
    const answers = ['one', 'two', 'three'].map((text) => client.send(text));
    await until(() => [...(gateway as any).sessions.values()][0].queue.length === 2);
    dropAll();
    await until(() => !client.isConnected);
    release();
    expect((await Promise.all(answers)).map((text) => text.length)).toEqual([big.length, big.length, big.length]);
    expect(connections()).toBe(2);
  });

  it('answers a message of a client that is in no session with its request_id', async () => {
    await plain();
    const { frames } = await raw(gateway.url, {}, { type: 'message', content: 'hi', request_id: 'r1' }, { type: 'ping' });
    expect(frames[0]).toEqual({ type: 'error', message: 'Not joined to any session', request_id: 'r1' });
  });
});

it('runs without a bot that refuses the first agent', async () => {
  const errors = jest.spyOn(console, 'error').mockImplementation(() => undefined);
  const helper = makeAgent({ tools: [{ name: 'clock', description: 'The time', execute: async () => 'noon' }] });
  const bot = new Bot('telegram', { token: 'T', apiUrl: 'http://127.0.0.1:1', autoApproveTools: false });
  gateway = new WebSocketGateway({ port: 0, agents: { helper }, channels: [bot] });
  await gateway.start();
  expect(errors.mock.calls.flat().join(' ')).toMatch(/the telegram bot did not start.*autoApproveTools: false needs/s);
  expect(gateway.health()).toMatchObject({ channels: { telegram: { running: false } } });
  expect(await (await connect()).send('hi')).toBe('heard hi');
  errors.mockRestore();
});

it('closes a port again that was just being opened when it is stopped', async () => {
  gateway = new WebSocketGateway({ port: 0, agents: { helper: makeAgent() }, channels: [new Bot('telegram', { token: '1:a', apiUrl: 'http://127.0.0.1:1' })] });
  const starting = gateway.start();
  await gateway.stop();
  await starting;
  expect(gateway.isRunning).toBe(false);
  expect(gateway.health()).toMatchObject({ status: 'stopped', channels: { telegram: { running: false } } });
  // A start that fails leaves nothing to stop, and the next one works.
  const blocker = new WebSocketGateway({ port: 0, agents: { helper: makeAgent() } });
  await blocker.start();
  const taken = new WebSocketGateway({ port: blocker.port, agents: { helper: makeAgent() } });
  const refused = expect(taken.start()).rejects.toThrow(/EADDRINUSE/);
  await taken.stop();
  await refused;
  await blocker.stop();
  await gateway.start();
  expect(await (await connect()).send('hi')).toBe('heard hi');
});

describe('a callback of the client that fails', () => {
  let logged: jest.SpyInstance;
  let rejections: unknown[];
  const onRejection = (reason: unknown) => rejections.push(reason);
  beforeEach(() => {
    logged = jest.spyOn(console, 'error').mockImplementation(() => undefined);
    rejections = [];
    process.on('unhandledRejection', onRejection);
  });
  afterEach(async () => {
    await new Promise((resolve) => setImmediate(resolve));
    process.removeListener('unhandledRejection', onRejection);
    logged.mockRestore();
    expect(rejections).toEqual([]);
  });
  const failing = [['throws', () => { throw new Error('mine'); }], ['rejects', async () => { throw new Error('mine'); }]] as const;

  it.each(failing)('onReconnectPaused %s: the client is stopped, and says so', async (_, fail) => {
    let connections = 0;
    const server = new WebSocketServer({ port: 0 });
    server.on('connection', (socket) => {
      const first = !connections++;
      socket.on('message', () => {
        socket.send(JSON.stringify(first ? { type: 'hello_ok', session_id: 's' } : { type: 'hello_error', message: 'no', code: 'gone', next_step: 'do_not_retry' }));
        socket.close(first ? 1011 : 1000);
      });
    });
    const paused = jest.fn(fail);
    const client = new GatewayClient({ url: `ws://127.0.0.1:${(server.address() as any).port}`, agentId: 'helper', onReconnectPaused: paused });
    clients.push(client);
    try {
      await client.connect();
      await expect(client.send('hi')).rejects.toMatchObject({ code: 'gone' });
      await until(() => logged.mock.calls.length);
      expect(paused).toHaveBeenCalledWith('gone', 'do_not_retry');
      expect(logged.mock.calls.join()).toContain('onReconnectPaused failed');
      await expect(client.send('hi')).rejects.toMatchObject({ code: 'gone' });
    } finally {
      server.close();
    }
  });

  it.each(failing)('onFrame or onToken %s: the answer arrives', async (_, fail) => {
    gateway = new WebSocketGateway({ port: 0, agents: { helper: makeAgent() } });
    await gateway.start();
    const client = await connect({ onFrame: fail });
    expect(await client.send('hi', fail)).toBe('heard hi');
    expect(logged.mock.calls.join()).toMatch(/onFrame failed[^]*onToken failed/);
  });
});
