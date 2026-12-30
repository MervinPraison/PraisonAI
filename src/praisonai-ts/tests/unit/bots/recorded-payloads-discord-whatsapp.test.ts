/**
 * What Discord and WhatsApp really send, delivered as they deliver it: Discord
 * over its Gateway socket, WhatsApp as a signed webhook. The files in
 * tests/fixtures/platforms hold every field of the payload; ids, numbers and
 * names are made up, and "$source" is the page that describes the payload.
 *
 * The tables say what happens today. Where that is a choice and not a rule of
 * the platform, a comment says so.
 */
import { createHmac } from 'crypto';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent, Bot } from '../../../src/index';
import { PairingStore } from '../../../src/bots/pairing';
import { reservedClosedPort, startMinimalWsServer, type MinimalWsConnection, type MinimalWsServer } from '../../helpers/minimal-ws-server';
import { reply, startPlatformApi, type ApiRequest, type PlatformApi } from '../../helpers/platform-api';

const FIXTURES = path.join(__dirname, '../../fixtures/platforms');
const filesOf = (platform: string) => fs.readdirSync(path.join(FIXTURES, platform)).map((file) => file.replace(/\.json$/, '')).sort();
const load = (platform: string, name: string): any => {
  const { $source, ...payload } = JSON.parse(fs.readFileSync(path.join(FIXTURES, platform, `${name}.json`), 'utf8'));
  expect($source).toMatch(/^https:\/\//);
  return payload;
};

/** `asked`: chat and text of every question the agent got. `sent`: chat and text of every answer. */
interface Expected { asked: Array<[chat: string, text: string]>; sent: Array<[chat: string, text: string]> }
const answered = (chat: string, text: string): Expected => ({ asked: [[chat, text]], sent: [[chat, `heard: ${text}`]] });
const SILENT: Expected = { asked: [], sent: [] };
/** The agent is not asked; the user is told why. */
const cannotRead = (chat: string): Expected => ({ asked: [], sent: [[chat, 'I can only read text messages.']] });

let model: ModelServer;
let api: PlatformApi;
let ws: MinimalWsServer | undefined;
let dir: string;
let bot: Bot | undefined;
let errors: jest.SpyInstance;
let warnings: jest.SpyInstance;

const until = async (done: () => unknown, what: string) => {
  for (const end = Date.now() + 5000; !done();) {
    if (Date.now() > end) throw new Error(`timed out: ${what}`);
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
};
const questions = () => model.requests.map((r) => r.messages.filter((m) => m.role === 'user').at(-1).content as string);
const logged = (spy: jest.SpyInstance) => spy.mock.calls.flat().map(String).join(' ');
const common = () => ({
  agent: new Agent({ instructions: 'You repeat.', llm: 'openai/gpt-6-luna', baseURL: model.url, apiKey: 'dummy', verbose: false } as any),
  pairingStore: new PairingStore({ storeDir: dir }), unknownUserPolicy: 'allow' as const,
});

beforeEach(async () => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'recorded-'));
  errors = jest.spyOn(console, 'error').mockImplementation(() => undefined);
  warnings = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
  model = await startModelServer((request) => ({ text: `heard: ${request.messages.filter((m) => m.role === 'user').at(-1).content}` }));
});
afterEach(async () => {
  await bot?.stop();
  bot = undefined;
  await api?.close();
  await ws?.close();
  ws = undefined;
  await model.close();
  fs.rmSync(dir, { recursive: true, force: true });
  jest.restoreAllMocks();
});

describe('Discord', () => {
  const ROOM = '1100000000000000901';
  const DM = '1100000000000000902';
  const HEARTBEAT = 41_250;

  interface Discord {
    heartbeat?: number;
    /** Answers heartbeats. Default: true. */
    acks?: boolean;
    /** Takes the place of READY or RESUMED for the connection with this index. */
    greet?: (connection: MinimalWsConnection, index: number) => boolean | void;
    /** Drops the connection to this path before it is open. */
    drop?: (url: string) => boolean;
    /** Answers POST /channels/:id/messages. */
    post?: (request: ApiRequest) => unknown;
    options?: Record<string, unknown>;
  }
  const last = () => ws!.connections.at(-1)!;
  const hello = (connection: MinimalWsConnection) => connection.received.find((m) => m.op === 2 || m.op === 6);
  const ready = () => {
    const payload = load('discord', 'ready');
    payload.d.resume_gateway_url = ws!.url.replace(/\/[^/]*$/, '/resume');
    return payload;
  };

  const start = async ({ heartbeat = HEARTBEAT, acks = true, greet, drop, post, options }: Discord = {}) => {
    ws = await startMinimalWsServer({
      drop,
      onConnection: (connection) => {
        const index = ws!.connections.indexOf(connection);
        connection.send({ t: null, s: null, op: 10, d: { heartbeat_interval: heartbeat, _trace: [] } });
        let seen = 0;
        const { push } = connection.received;
        connection.received.push = (...messages: any[]) => {
          for (const message of messages) {
            if (message.op === 1 && acks) connection.send({ t: null, s: null, op: 11, d: null });
            if ((message.op === 2 || message.op === 6) && !seen++ && !greet?.(connection, index)) {
              connection.send(message.op === 2 ? ready() : { t: 'RESUMED', s: message.d.seq, op: 0, d: { _trace: [] } });
            }
          }
          return push.apply(connection.received, messages);
        };
      },
    });
    let id = 0;
    api = await startPlatformApi((request) => {
      if (request.path === '/users/@me') return { ...load('discord', 'ready').d.user };
      if (request.path === '/gateway/bot') return { url: ws!.url, shards: 1, session_start_limit: { total: 1000, remaining: 999, reset_after: 0, max_concurrency: 1 } };
      if (request.path.endsWith('/typing')) return reply({ status: 200, json: {} });
      return post?.(request) ?? { id: String(1300000000000000000n + BigInt(++id)) };
    });
    bot = new Bot('discord', { token: 'DC-TOKEN', apiUrl: api.url, ...common(), ...options });
    await bot.start();
    return bot;
  };
  const posts = () => api.to('/messages').map((c) => ({ chat: c.path.split('/')[2], ...c.body }));
  const sent = () => posts().map((p) => [p.chat, p.content]);
  /** A question that is answered for sure. Events come in order, so what was sent before it has been read by then. */
  const marker = (connection = last()) => {
    const event = load('discord', 'message-create-direct');
    event.d.id = '1200000000000099999';
    event.d.channel_id = 'marker';
    event.d.content = 'still there?';
    connection.send(event);
  };

  const TABLE: Record<string, Expected> = {
    'message-create-direct': answered(DM, 'When do you open?'),
    'message-create-mention': answered(ROOM, 'when do you open?'),
    'message-create-reply': answered(ROOM, 'And on Sunday?'),
    // The sender turned the "@" of the reply off. It is still an answer to the bot.
    'message-create-reply-without-ping': answered(ROOM, 'And on Monday?'),
    'message-create-chatter': SILENT,
    // A choice: Discord offers the role of the bot under the same name as the bot, and a mention of the role is not heard.
    'message-create-role-mention': SILENT,
    // A choice: the agent does not see the picture. In a server the bot says nothing.
    'message-create-attachment-only': cannotRead(DM),
    // A choice: the text of a forwarded message is in `message_snapshots`, which is not read.
    'message-create-forwarded': cannotRead(DM),
    'message-create-webhook': SILENT,
    'message-create-joined': SILENT,
    'message-create-without-content-intent': SILENT,
    'message-delete': SILENT,
    // A choice: an edited question is not answered again.
    'message-update': SILENT,
    // A choice: buttons and slash commands are not supported. The user reads "This interaction failed".
    'interaction-create': SILENT,
    // The next three belong to the connection, and have tests of their own below.
    ready: SILENT, reconnect: SILENT, 'invalid-session': SILENT,
  };

  it('has an expectation for every payload', () => expect(Object.keys(TABLE).sort()).toEqual(filesOf('discord')));

  it.each(Object.keys(TABLE).filter((name) => name.startsWith('message') || name.startsWith('interaction')))('%s', async (name) => {
    const { asked, sent: answers } = TABLE[name];
    const running = await start();
    last().send(load('discord', name));
    marker();
    await until(() => sent().some(([chat]) => chat === 'marker'), 'the answer to the marker');
    await (await running.adapter()).idle();
    expect(questions().sort()).toEqual([...asked.map(([, text]) => text), 'still there?'].sort());
    expect(sent().filter(([chat]) => chat !== 'marker')).toEqual(answers);
    expect(errors).not.toHaveBeenCalled();
  });

  it('says nothing when Discord leaves out the text, also when it should answer all messages', async () => {
    // A choice: without the "Message Content" intent the text is empty, and no line in the log says why.
    const running = await start({ options: { groupPolicy: 'respond_all' } });
    last().send(load('discord', 'message-create-without-content-intent'));
    marker();
    await until(() => sent().length === 1, 'the answer to the marker');
    await (await running.adapter()).idle();
    expect(sent().map(([chat]) => chat)).toEqual(['marker']);
    expect(logged(warnings)).toBe('');
  });

  it('sends heartbeats with the last sequence number, also when Discord asks for one', async () => {
    await start();
    expect(last().received).toHaveLength(1);
    last().send({ t: null, s: null, op: 1, d: null });
    await until(() => last().received.length === 2, 'a heartbeat');
    expect(last().received[1]).toEqual({ op: 1, d: 1 });
    last().send({ op: 0, s: 57, t: 'TYPING_START', d: {} });
    last().send({ t: null, s: null, op: 1, d: null });
    await until(() => last().received.length === 3, 'a second heartbeat');
    expect(last().received[2]).toEqual({ op: 1, d: 57 });
  });

  it('stays connected while its heartbeats are answered', async () => {
    await start({ heartbeat: 500 });
    await until(() => ws!.connections[0].received.filter((m) => m.op === 1).length >= 3, 'three heartbeats');
    expect(ws!.connections).toHaveLength(1);
  });

  it('resumes on a new connection when a heartbeat is not answered', async () => {
    await start({ heartbeat: 250, acks: false });
    ws!.connections[0].send({ op: 0, s: 8, t: 'TYPING_START', d: {} });
    await until(() => ws!.connections[1] && hello(ws!.connections[1]), 'a second connection');
    // 1000 and 1001 would end the session.
    expect(ws!.connections[0].closeCode).toBe(4000);
    expect(ws!.connections[0].received.filter((m) => m.op === 1)).toHaveLength(1);
    expect(hello(ws!.connections[1])).toMatchObject({ op: 6, d: { session_id: load('discord', 'ready').d.session_id } });
  });

  it('resumes after RECONNECT, and answers what it missed once', async () => {
    const direct = load('discord', 'message-create-direct');
    const missed = { ...load('discord', 'message-create-mention'), s: 5 };
    const running = await start({
      greet: (connection, index) => {
        if (index === 0) return false;
        // Discord repeats all events after `seq` before it says RESUMED. One of them was seen already.
        for (const event of [{ ...direct, s: 4 }, missed, { t: 'RESUMED', s: 6, op: 0, d: {} }]) connection.send(event);
        return true;
      },
    });
    ws!.connections[0].send({ ...direct, s: 4 });
    await api.waitFor(`/channels/${DM}/messages`);
    ws!.connections[0].send(load('discord', 'reconnect'));
    await api.waitFor(`/channels/${ROOM}/messages`);
    marker();
    await until(() => sent().length === 3, 'the answer to the marker');
    await (await running.adapter()).idle();

    expect(ws!.connections[1].url).toBe('/v1/resume?v=10&encoding=json');
    expect(hello(ws!.connections[1])).toEqual({ op: 6, d: { token: 'DC-TOKEN', session_id: load('discord', 'ready').d.session_id, seq: 4 } });
    expect(questions()).toEqual(['When do you open?', 'when do you open?', 'still there?']);
  });

  it('begins a new session after INVALID_SESSION false, at the first address', async () => {
    await start();
    ws!.connections[0].send({ op: 0, s: 40, t: 'TYPING_START', d: {} });
    ws!.connections[0].send(load('discord', 'invalid-session'));
    await until(() => ws!.connections[1] && hello(ws!.connections[1]), 'a second connection');
    expect(ws!.connections[1].url).toContain('/v1/realtime?');
    expect(hello(ws!.connections[1])).toMatchObject({ op: 2, d: { intents: 37376 } });
    // The sequence number of the old session is forgotten.
    ws!.connections[1].send({ op: 0, s: 1, t: 'TYPING_START', d: {} });
    ws!.connections[1].send({ op: 1, d: null });
    await until(() => ws!.connections[1].received.some((m) => m.op === 1), 'a heartbeat');
    expect(ws!.connections[1].received.find((m) => m.op === 1)).toEqual({ op: 1, d: 1 });
  });

  it('resumes after INVALID_SESSION true', async () => {
    await start();
    ws!.connections[0].send({ ...load('discord', 'invalid-session'), d: true });
    await until(() => ws!.connections[1] && hello(ws!.connections[1]), 'a second connection');
    expect(hello(ws!.connections[1])).toMatchObject({ op: 6, d: { seq: 1 } });
  });

  it('identifies again when the resume came too late', async () => {
    await start({
      greet: (connection, index) => {
        if (index !== 1) return false;
        connection.send(load('discord', 'invalid-session'));
        return true;
      },
    });
    ws!.connections[0].close(4000);
    await until(() => ws!.connections[2] && hello(ws!.connections[2]), 'a third connection');
    expect(ws!.connections.map((connection) => hello(connection).op)).toEqual([2, 6, 2]);
    marker();
    await api.waitFor('/channels/marker/messages');
  });

  it('goes back to the first address when the one for resuming does not answer', async () => {
    const nobody = await reservedClosedPort();
    await start({
      greet: (connection, index) => {
        if (index !== 0) return false;
        const payload = ready();
        payload.d.resume_gateway_url = `ws://127.0.0.1:${nobody}`;
        connection.send(payload);
        return true;
      },
    });
    ws!.connections[0].close(4000);
    await until(() => ws!.connections[1] && hello(ws!.connections[1]), 'a second connection');
    expect(ws!.connections[1].url).toContain('/v1/realtime?');
    // The session goes on, so that nothing is lost.
    expect(hello(ws!.connections[1])).toMatchObject({ op: 6, d: { seq: 1 } });
  });

  it('goes back to the address for resuming after an outage of both', async () => {
    const tried: string[] = [];
    let down = false;
    await start({
      drop: (url) => {
        tried.push(url.replace(/^.*\/|\?.*$/g, ''));
        return down;
      },
    });
    down = true;
    ws!.connections[0].close(4000);
    await until(() => tried.length === 3, 'an attempt at each address');
    down = false;
    await until(() => ws!.connections[1] && hello(ws!.connections[1]), 'a second connection');
    expect(tried).toEqual(['realtime', 'resume', 'realtime', 'resume']);
    expect(hello(ws!.connections[1])).toMatchObject({ op: 6, d: { seq: 1 } });
    // One that works is used again the next time.
    ws!.connections[1].close(4000);
    await until(() => ws!.connections[2] && hello(ws!.connections[2]), 'a third connection');
    expect(tried.slice(4)).toEqual(['resume']);
  });

  it('waits as long as a 429 says, then sends the same answer', async () => {
    const at: number[] = [];
    const running = await start({
      post: () => {
        at.push(Date.now());
        return at.length > 1 ? undefined : reply({
          status: 429, headers: { 'retry-after': '1', 'x-ratelimit-scope': 'user', 'x-ratelimit-reset-after': '0.3' },
          json: { message: 'You are being rate limited.', retry_after: 0.3, global: false },
        });
      },
    });
    last().send(load('discord', 'message-create-direct'));
    await api.waitFor('/messages', 2);
    await (await running.adapter()).idle();
    // The exact 0.3 of the body, not the rounded 1 of the header.
    expect(at[1] - at[0]).toBeGreaterThanOrEqual(290);
    expect(sent()).toEqual([[DM, 'heard: When do you open?'], [DM, 'heard: When do you open?']]);
    expect(errors).not.toHaveBeenCalled();
  });

  it('gives up after three times 429, says so in the log, and goes on', async () => {
    let refuse = true;
    const running = await start({
      post: () => (refuse ? reply({ status: 429, json: { message: 'You are being rate limited.', retry_after: 0.01, global: true } }) : undefined),
    });
    last().send(load('discord', 'message-create-direct'));
    await api.waitFor('/messages', 3);
    await (await running.adapter()).idle();
    expect(sent()).toHaveLength(3);
    expect(logged(errors)).toContain('You are being rate limited.');
    refuse = false;
    marker();
    await api.waitFor('/channels/marker/messages');
  });

  it('cuts an answer over 2000 characters, never inside a character, and refers to the question once', async () => {
    const long = `${'All about tea. '.repeat(200).trim()}\n\n${'🍵'.repeat(1100)}`;
    model.setScript([{ text: long }]);
    const running = await start();
    const question = load('discord', 'message-create-mention');
    last().send(question);
    await api.waitFor('/messages', 4);
    await (await running.adapter()).idle();
    const parts = posts();
    expect(parts).toHaveLength(4);
    for (const { content } of parts) {
      expect(content.length).toBeLessThanOrEqual(2000);
      expect(content).not.toMatch(/^[\udc00-\udfff]|[\ud800-\udbff]$/);
    }
    expect(parts.map((p) => p.content).join('').replace(/\s/g, '')).toBe(long.replace(/\s/g, ''));
    expect(parts.map((p) => p.message_reference?.message_id)).toEqual([question.d.id, undefined, undefined, undefined]);
  });
});

describe('WhatsApp', () => {
  const ANN = '15550100123';
  const BO = 'US.10000000000000000123';
  const OUTSIDE_WINDOW = {
    error: {
      message: '(#131047) Re-engagement message', type: 'OAuthException', code: 131047, fbtrace_id: 'MadeUpTrace',
      error_data: { messaging_product: 'whatsapp', details: 'Message failed to send because more than 24 hours have passed since the customer last replied to this number.' },
    },
  };
  const RATE_LIMIT = {
    error: {
      message: '(#130429) Rate limit hit', type: 'OAuthException', code: 130429, fbtrace_id: 'MadeUpTrace',
      error_data: { messaging_product: 'whatsapp', details: 'Cloud API message throughput has been reached.' },
    },
  };

  const start = async (post: (request: ApiRequest) => unknown = () => undefined, options: Record<string, unknown> = {}) => {
    let id = 0;
    api = await startPlatformApi((request) => {
      if (!request.path.includes('/messages')) return { display_phone_number: '+1 555-010-0001', verified_name: 'Example Shop', id: '100000000000001' };
      if (request.body.status === 'read') return { success: true };
      return post(request) ?? {
        messaging_product: 'whatsapp', contacts: [{ input: request.body.to, wa_id: request.body.to }], messages: [{ id: `wamid.OUT${++id}` }],
      };
    });
    bot = new Bot('whatsapp', {
      token: 'WA-TOKEN', phoneNumberId: '100000000000001', appSecret: 'made-up-secret', verifyToken: 'verify-me', apiUrl: `${api.url}/v27.0`, webhookPort: 0, ...common(), ...options,
    });
    await bot.start();
    return bot;
  };
  const address = () => `http://127.0.0.1:${bot!.port}/webhook`;
  /** As Meta does: the signature is made over the bytes that are sent. */
  const deliver = async (payload: unknown, secret = 'made-up-secret') => {
    const body = typeof payload === 'string' ? payload : JSON.stringify(payload);
    const response = await fetch(address(), {
      method: 'POST', body,
      headers: { 'content-type': 'application/json', 'x-hub-signature-256': `sha256=${createHmac('sha256', secret).update(body).digest('hex')}` },
    });
    return response.status;
  };
  const texts = () => api.to('/messages').filter((c) => c.body.type === 'text').map((c) => [c.body.to ?? c.body.recipient, c.body.text.body]);
  const idle = async () => (await bot!.adapter()).idle();

  const TABLE: Record<string, Expected> = {
    text: answered(ANN, 'Do you deliver?'),
    'text-from-ad': answered(ANN, 'Can I get more info about this?'),
    // A user with a username, whose phone number Meta does not show.
    'text-from-username': answered(BO, 'Do you deliver?'),
    'image-with-caption': answered(ANN, 'Is this one in stock?'),
    // A choice: the agent sees neither the picture nor the voice message.
    'image-without-caption': cannotRead(ANN),
    voice: cannotRead(ANN),
    'template-button': answered(ANN, 'Unsubscribe'),
    // A choice: the agent reads the label of the button, not its id.
    'button-reply': answered(ANN, 'Yes, please'),
    'list-reply': answered(ANN, 'Express delivery'),
    reaction: SILENT,
    // A choice: a corrected question is not answered again.
    edit: SILENT,
    revoke: SILENT,
    // A choice: `group_id` is not read. Every message in a group is answered, in private.
    'group-text': answered(ANN, 'What does everyone think?'),
    'message-with-errors': cannotRead(ANN),
    'two-messages': {
      asked: [[ANN, 'First question'], ['15550100124', 'Second question']],
      sent: [[ANN, 'heard: First question'], ['15550100124', 'heard: Second question']],
    },
    'status-delivered': SILENT,
    'status-read': SILENT,
    // A choice: an answer that Meta took and could not deliver is not in the log.
    'status-failed': SILENT,
    'account-error': SILENT,
  };

  it('has an expectation for every payload', () => expect(Object.keys(TABLE).sort()).toEqual(filesOf('whatsapp')));

  it.each(Object.keys(TABLE))('%s', async (name) => {
    await start();
    expect(await deliver(load('whatsapp', name))).toBe(200);
    await idle();
    expect(questions().sort()).toEqual(TABLE[name].asked.map(([, text]) => text).sort());
    expect(texts().sort()).toEqual([...TABLE[name].sent].sort());
    expect(errors).not.toHaveBeenCalled();
  });

  it('confirms the address with the right verify token only', async () => {
    await start();
    const verify = (query: Record<string, string>) => fetch(`${address()}?${new URLSearchParams(query)}`);
    const right = await verify({ 'hub.mode': 'subscribe', 'hub.challenge': '1158201444', 'hub.verify_token': 'verify-me' });
    expect([right.status, await right.text()]).toEqual([200, '1158201444']);
    expect((await verify({ 'hub.mode': 'subscribe', 'hub.challenge': '1', 'hub.verify_token': 'other' })).status).toBe(403);
    expect((await verify({ 'hub.challenge': '1', 'hub.verify_token': 'verify-me' })).status).toBe(403);
    expect((await verify({})).status).toBe(403);
  });

  it('accepts a payload with the signature of its own bytes only', async () => {
    await start();
    const payload = load('whatsapp', 'text');
    expect(await deliver(payload, 'another-secret')).toBe(401);
    expect((await fetch(address(), { method: 'POST', body: JSON.stringify(payload) })).status).toBe(401);
    expect(questions()).toEqual([]);
    // Meta writes some letters as \u escapes and others as they are.
    payload.entry[0].changes[0].value.messages[0].text.body = 'Zoë 🍵 / tea?';
    expect(await deliver(JSON.stringify(payload, null, 1).replace('ë', '\\u00eb').replace('/ tea', '\\/ tea'))).toBe(200);
    await idle();
    expect(questions()).toEqual(['Zoë 🍵 / tea?']);
  });

  it('confirms payloads without anything to answer', async () => {
    await start();
    for (const payload of [{}, null, { entry: [] }, { entry: [{ id: '1' }] }, { entry: [{ changes: [{ field: 'account_update' }] }] }, { entry: [{ changes: [{ value: {} }] }] }]) {
      expect(await deliver(payload)).toBe(200);
    }
    expect(await deliver('{"entry":')).toBe(400);
    expect(errors).not.toHaveBeenCalled();
  });

  it('answers once when Meta delivers a message again, also with another one beside it', async () => {
    await start();
    const first = load('whatsapp', 'text');
    const both = load('whatsapp', 'two-messages');
    both.entry[0].changes[0].value.messages.unshift(...first.entry[0].changes[0].value.messages);
    expect(await Promise.all([deliver(first), deliver(first)])).toEqual([200, 200]);
    await idle();
    expect(await deliver(both)).toBe(200);
    await idle();
    expect(questions().sort()).toEqual(['Do you deliver?', 'First question', 'Second question']);
  });

  it('writes to a user without a phone number under `recipient`, and compares the user id as a whole', async () => {
    await start(undefined, { unknownUserPolicy: undefined, allowedUsers: [BO, '+1 555 010 0123'] });
    await deliver(load('whatsapp', 'text-from-username'));
    await deliver(load('whatsapp', 'text'));
    await idle();
    const [first, second] = api.to('/messages').filter((c) => c.body.type === 'text').map((c) => c.body).sort((a) => (a.recipient ? -1 : 1));
    expect(first).toMatchObject({ recipient: BO, recipient_type: 'individual' });
    expect(first).not.toHaveProperty('to');
    expect(second).toMatchObject({ to: ANN });
    expect(second).not.toHaveProperty('recipient');
    await bot!.stop();
    await api.close();
    // The digits of a user id are not a phone number.
    await start(undefined, { unknownUserPolicy: undefined, allowedUsers: ['10000000000000000123'] });
    await deliver(load('whatsapp', 'text-from-username'));
    await idle();
    expect(texts()).toEqual([]);
  });

  describe('sender rules', () => {
    const NUMBER = '+1 555 010 0123';
    /** What the bot answers to a message with these ids, and whether the agent got it. */
    const write = async (ids: { from?: string; from_user_id?: string; from_parent_user_id?: string }, options: Record<string, unknown>) => {
      await start(undefined, { unknownUserPolicy: undefined, ...options });
      const payload = load('whatsapp', 'text');
      const { value } = payload.entry[0].changes[0];
      const { from: _from, from_user_id: _id, ...message } = value.messages[0];
      value.messages = [{ ...message, ...ids }];
      value.contacts = [{ profile: { name: 'Ann' }, ...(ids.from ? { wa_id: ids.from } : {}), user_id: ids.from_user_id }];
      expect(await deliver(payload)).toBe(200);
      await idle();
      return texts().map(([, text]) => text);
    };
    const both = { from: ANN, from_user_id: BO };
    const hidden = { from_user_id: BO };
    const YES = ['heard: Do you deliver?'];

    it.each<[string, Parameters<typeof write>[0], Record<string, unknown>, string[]]>([
      ['a number in allowedUsers', both, { allowedUsers: [NUMBER] }, YES],
      ['a user id in allowedUsers, with the number visible', both, { allowedUsers: [BO] }, YES],
      ['a user id in allowedChannels', both, { allowedChannels: [BO], unknownUserPolicy: 'allow' }, YES],
      ['the id of a parent account', { ...both, from_parent_user_id: 'US.ENT.900' }, { allowedUsers: ['US.ENT.900'] }, YES],
      ['the owner by user id', both, { ownerUserId: BO, allowedUsers: ['1'] }, YES],
      ['somebody else', both, { allowedUsers: ['US.1', '15550100999'] }, []],
      ['a number in the blocklist', both, { blocklist: [NUMBER] }, []],
      ['a user id in the blocklist, with the number visible', both, { blocklist: [BO], allowedUsers: [NUMBER] }, []],
      ['a user id in the blocklist, without a number', hidden, { blocklist: [BO], allowedUsers: [BO] }, []],
      ['another number in the blocklist', both, { blocklist: ['15550100999'] }, YES],
      ['no blocklist, without a number', hidden, {}, YES],
      ['an empty blocklist, without a number', hidden, { blocklist: [] }, YES],
      ['a blocklist and an allowed user id, without a number', hidden, { blocklist: [NUMBER], allowedUsers: [BO] }, YES],
      ['a blocklist and the owner, without a number', hidden, { blocklist: [NUMBER], ownerUserId: BO }, YES],
    ])('%s', async (_name, ids, options, expected) => expect(await write(ids, options)).toEqual(expected));

    it.each([undefined, 'allow', 'pair'])('does not answer a sender without a visible number when there is a blocklist, and logs it once (%s)', async (unknownUserPolicy) => {
      expect(await write(hidden, { blocklist: ['15550100999'], unknownUserPolicy })).toEqual([]);
      const again = load('whatsapp', 'text-from-username');
      again.entry[0].changes[0].value.messages[0].id = 'wamid.AGAIN';
      await deliver(again);
      await idle();
      expect(texts()).toEqual([]);
      const lines = warnings.mock.calls.map(String).filter((line) => line.includes(BO));
      expect(lines).toHaveLength(1);
      expect(lines[0]).toContain('has no visible phone number to compare with the blocklist');
    });

    it('a user who was approved by user id may write with and without the number', async () => {
      const pairingStore = new PairingStore({ storeDir: dir });
      await pairingStore.approve('whatsapp', await pairingStore.generateCode('whatsapp', BO));
      const options = { unknownUserPolicy: 'deny', pairingStore, blocklist: ['15550100999'] };
      expect(await write(both, options)).toEqual(YES);
      await bot!.stop();
      await api.close();
      expect(await write(hidden, options)).toEqual(YES);
    });

    it('/approve and /deny know the owner by user id', async () => {
      await start(undefined, { ownerUserId: BO });
      const payload = load('whatsapp', 'text');
      payload.entry[0].changes[0].value.messages[0].text.body = '/deny NOCODE99';
      await deliver(payload);
      await idle();
      expect(texts().map(([, text]) => text)).toEqual(['No request has this code. It may have expired.']);
    });
  });

  it('does not try again when the 24 hours are over, and says so in the log', async () => {
    await start(() => reply({ status: 400, json: OUTSIDE_WINDOW }));
    await deliver(load('whatsapp', 'text'));
    await idle();
    expect(texts()).toHaveLength(1);
    expect(logged(errors)).toContain('Re-engagement message');
  });

  it('tries again when Meta says "rate limit" with status 400', async () => {
    let calls = 0;
    await start(() => (calls++ ? undefined : reply({ status: 400, json: RATE_LIMIT })));
    await deliver(load('whatsapp', 'text'));
    await idle();
    expect(texts()).toEqual([[ANN, 'heard: Do you deliver?'], [ANN, 'heard: Do you deliver?']]);
    expect(errors).not.toHaveBeenCalled();
  });

  it('cuts an answer over 4096 characters', async () => {
    const long = 'All about tea. '.repeat(600).trim();
    model.setScript([{ text: long }]);
    await start();
    await deliver(load('whatsapp', 'text'));
    await idle();
    const parts = texts().map(([, text]) => text);
    expect(parts).toHaveLength(3);
    expect(Math.max(...parts.map((part) => part.length))).toBeLessThanOrEqual(4096);
    expect(parts.join(' ')).toBe(long);
  });
});
