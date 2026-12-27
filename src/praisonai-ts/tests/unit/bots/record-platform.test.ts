/**
 * scripts/record-platform.mjs, started as a person would, between a real bot of
 * the SDK and a pretend platform on this machine. The bot has to work through
 * it, and no file may hold a token, phone number, name, id or message text.
 */
import { spawn, type ChildProcess } from 'child_process';
import { createHmac } from 'crypto';
import * as fs from 'fs';
import * as http from 'http';
import * as os from 'os';
import * as path from 'path';
import { Bot } from '../../../src/index';
import { startMinimalWsServer, type MinimalWsServer } from '../../helpers/minimal-ws-server';
import { startPlatformApi, type PlatformApi } from '../../helpers/platform-api';

const PACKAGE = path.join(__dirname, '../../..');
let dir: string;
let api: PlatformApi | undefined;
let ws: MinimalWsServer | undefined;
let bot: Bot | undefined;
let recorder: ChildProcess | undefined;

const until = async (done: () => unknown, what: string) => {
  for (const end = Date.now() + 8000; !done();) {
    if (Date.now() > end) throw new Error(`timed out: ${what}`);
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
};
/** Start the script on a free port, and resolve with its address. */
const record = async (platform: string, ...options: string[]): Promise<string> => {
  recorder = spawn(process.execPath, ['scripts/record-platform.mjs', platform, '0', '--out', dir, ...options], { cwd: PACKAGE });
  let output = '';
  recorder.stdout!.on('data', (part) => (output += part));
  recorder.stderr!.on('data', (part) => (output += part));
  await until(() => /http:\/\/127\.0\.0\.1:\d+/.test(output) || recorder!.exitCode !== null, 'the recorder').catch(() => undefined);
  const url = /http:\/\/127\.0\.0\.1:\d+/.exec(output)?.[0];
  if (!url) throw new Error(`the recorder did not start: ${output}`);
  return url;
};
const files = () => fs.readdirSync(dir).sort();
const read = (file: string) => JSON.parse(fs.readFileSync(path.join(dir, file), 'utf8'));
const all = () => files().map((file) => fs.readFileSync(path.join(dir, file), 'utf8')).join('\n');
const expectNoneOf = (secrets: string[]) => {
  // A short one could be made up again by chance.
  expect(secrets.filter((secret) => secret.length < (/^\d+$/.test(secret) ? 10 : 8))).toEqual([]);
  const written = all().toLowerCase();
  expect(secrets.filter((secret) => written.includes(secret.toLowerCase()))).toEqual([]);
};
/** Answers with the text it was asked. */
const agent = { chat: async (text: string) => `heard: ${text}` };

beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'record-'));
});
afterEach(async () => {
  await bot?.stop();
  bot = undefined;
  if (recorder && recorder.exitCode === null) {
    const gone = new Promise((resolve) => recorder!.once('exit', resolve));
    recorder.kill();
    await gone;
  }
  recorder = undefined;
  await api?.close();
  await ws?.close();
  api = ws = undefined;
  fs.rmSync(dir, { recursive: true, force: true });
});

it('Telegram: records each update, and keeps what belongs together', async () => {
  const TOKEN = '7112233445:AAMadeUpTokenOfTelegram';
  const ann = { id: 5912345678, is_bot: false, first_name: 'Ännchenlotte', last_name: '𝓑𝓵𝓾𝓮𝓱𝓮𝓷𝓭', username: 'Bluemeadow_Heronsbill', language_code: 'de' };
  const group = { id: -1001987654321, title: 'Gardenpath Friendship', type: 'supergroup' };
  const updates = [
    {
      update_id: 2088412233,
      message: {
        message_id: 7, from: ann, chat: group, date: 1793610000,
        text: '@helper_robot telephone Bluemeadow_Heronsbill on +49 170 1234567, see https://ann-blaureiher.example/cv?key=s3cr3tkey99 ❤️',
        entities: [{ offset: 0, length: 13, type: 'mention' }],
      },
    },
    {
      update_id: 2088412234,
      message: {
        message_id: 8, from: ann, chat: { id: ann.id, type: 'private', first_name: ann.first_name }, date: 1793610001,
        contact: { phone_number: '491701234567', first_name: 'Karlheinz', user_id: 5933445566, vcard: 'BEGIN:VCARD\nTEL:491701234567' },
        venue: { location: { latitude: 52.5163, longitude: 13 }, title: 'Heronsbillstreet' },
        document: { file_name: 'Bluehend_CV.pdf', mime_type: 'application/pdf', file_id: 'BQACAgIAAxkBAAIB', file_unique_id: 'AgADuQAD', file_size: 120433 },
      },
    },
    { update_id: 2088412235, message: { message_id: 9, from: ann, chat: { id: ann.id, type: 'private' }, date: 1793610002, text: '/whoami' } },
  ];
  api = await startPlatformApi(async ({ path: p, body }) => {
    if (!p.startsWith(`/bot${TOKEN}/`)) return { ok: false };
    if (p.endsWith('/getMe')) return { ok: true, result: { id: 7112233445, is_bot: true, username: 'helper_robot' } };
    if (!p.endsWith('/getUpdates')) return { ok: true, result: { message_id: 100 } };
    const result = updates.filter((update) => update.update_id >= body.offset);
    if (!result.length && body.timeout) await new Promise((resolve) => setTimeout(resolve, 50));
    return { ok: true, result };
  });
  const url = await record('telegram', '--platform-url', api.url);
  bot = new Bot('telegram', { token: TOKEN, apiUrl: url, agent, unknownUserPolicy: 'allow' });
  await bot.start();
  await api.waitFor('/sendMessage', 3, 8000);

  // The bot got the payloads as they were.
  expect(api.to('/sendMessage').map((c) => c.body.text).join()).toContain('heard: telephone Bluemeadow_Heronsbill on +49 170 1234567');
  expect(files()).toEqual(['001-message.json', '002-message.json', '003-message.json']);
  expectNoneOf([
    TOKEN, 'AAMadeUp', '7112233445', '5912345678', '5933445566', '1987654321', '2088412233', 'Ännchenlotte', '𝓑𝓵𝓾𝓮𝓱𝓮𝓷𝓭', 'Bluemeadow', 'Heronsbill',
    'Gardenpath', 'Friendship', 'helper_robot', '491701234567', 'blaureiher', 's3cr3tkey99', 'Karlheinz', 'Bluehend', 'BQACAgIAAxkBAAIB', 'AgADuQAD', 'telephone',
  ]);

  const [first, second, third] = files().map((file) => read(file).message);
  expect(first.from).toMatchObject({ is_bot: false, language_code: 'de' });
  expect(first.chat).toMatchObject({ type: 'supergroup' });
  expect(String(first.chat.id)).toMatch(/^-100\d{10}$/);
  expect(first.date).toBe(1767225600);
  // The same user everywhere, and a mention that still fits its place.
  expect(second.from).toEqual(first.from);
  expect(second.chat.id).toBe(first.from.id);
  expect(second.chat.first_name).toBe(first.from.first_name);
  expect(first.text).toContain(first.from.username);
  expect(first.text).toMatch(/ \+\d\d \d{3} \d{7},/);
  expect(first.text).not.toMatch(/\+49|1234567/);
  expect(first.text).toMatch(/^@[a-z]{6}_[a-z]{5} /);
  expect(first.text).toMatch(/https:\/\/example\.com\/\S+ ❤️$/);
  expect(first.entities).toEqual([{ offset: 0, length: 13, type: 'mention' }]);
  expect(second.contact.phone_number).toMatch(/^1\d{3}55501\d\d$/);
  expect(second.contact.vcard).toContain(second.contact.phone_number);
  expect(second.venue.location).toEqual({ latitude: 0, longitude: 0 });
  expect(second.document.mime_type).toBe('application/pdf');
  expect(third.text).toBe('/whoami');
});

it('Discord: stands in the socket, also for resuming, and leaves out heartbeats', async () => {
  const ready = {
    op: 0, s: 1, t: 'READY',
    d: { v: 10, session_id: 'deadbeefcafe0123', resume_gateway_url: '', user: { id: '1100000000000000777', username: 'helperrobot' }, guilds: [{ id: '1100000000000000900', unavailable: true }] },
  };
  const message = {
    op: 0, s: 2, t: 'MESSAGE_CREATE',
    d: {
      id: '1200000000000000001', type: 0, channel_id: '1100000000000000901', guild_id: '1100000000000000900', timestamp: '2026-11-02T09:15:27.299000+00:00',
      author: { id: '1100000000000000005', username: 'blueheron', global_name: 'Ännchenlotte Blauvogel' }, member: { nick: 'Annieblue' },
      mentions: [{ id: '1100000000000000777', username: 'helperrobot' }], content: '<@1100000000000000777> my name is Annieblue, ann@heron.example',
    },
  };
  const interaction = {
    op: 0, s: 3, t: 'INTERACTION_CREATE',
    d: { id: '1200000000000000800', type: 2, token: 'aW50ZXJhY3Rpb24', data: { name: 'greetings', resolved: { users: { '1100000000000000005': { id: '1100000000000000005', username: 'blueheron' } } } } },
  };
  ws = await startMinimalWsServer({
    onConnection: (connection) => {
      connection.send({ op: 10, d: { heartbeat_interval: 500 } });
      const { push } = connection.received;
      connection.received.push = (...sent: any[]) => {
        for (const { op, d } of sent) {
          if (op === 1) connection.send({ op: 11 });
          if (op === 2) connection.send({ ...ready, d: { ...ready.d, resume_gateway_url: ws!.url.replace(/\/[^/]*$/, '/resume') } });
          if (op === 6) connection.send({ op: 0, s: d.seq, t: 'RESUMED', d: {} });
        }
        return push.apply(connection.received, sent);
      };
    },
  });
  api = await startPlatformApi(({ path: p }) => {
    if (p === '/users/@me') return { id: '1100000000000000777', username: 'helperrobot' };
    return p === '/gateway/bot' ? { url: ws!.url, shards: 1 } : { id: '1' };
  });
  const url = await record('discord', '--platform-url', api.url);
  bot = new Bot('discord', { token: 'MadeUp.Discord.Token', apiUrl: url, agent, unknownUserPolicy: 'allow' });
  await bot.start();
  expect(ws.connections[0].url).toBe('/v1/realtime?v=10&encoding=json');
  expect(ws.connections[0].received[0]).toMatchObject({ op: 2, d: { token: 'MadeUp.Discord.Token' } });
  ws.connections[0].send(message);
  ws.connections[0].send(interaction);
  const [answer] = await api.waitFor('/messages', 1, 8000);
  expect(answer.headers.authorization).toBe('Bot MadeUp.Discord.Token');
  expect(answer.body.content).toBe('heard: my name is Annieblue, ann@heron.example');
  await until(() => ws!.connections[0].received.some((m) => m.op === 1), 'a heartbeat');
  ws.connections[0].send({ op: 7, d: null });
  await until(() => ws!.connections[1]?.received.length, 'a second connection');
  expect(ws.connections[1].url).toBe('/v1/resume?v=10&encoding=json');
  expect(ws.connections[1].received[0]).toMatchObject({ op: 6, d: { session_id: 'deadbeefcafe0123', seq: 3 } });
  await until(() => files().length === 5, 'five files');

  expect(files()).toEqual(['001-READY.json', '002-MESSAGE_CREATE.json', '003-INTERACTION_CREATE.json', '004-op-7.json', '005-RESUMED.json']);
  expectNoneOf([
    'MadeUp.Discord.Token', '11000000000', '12000000000', 'deadbeefcafe', '127.0.0.1', 'helperrobot', 'blueheron', 'heron.example', 'Ännchenlotte', 'Blauvogel',
    'Annieblue', 'aW50ZXJhY3Rpb24', 'greetings', 'my name is',
  ]);
  const { d } = read('002-MESSAGE_CREATE.json');
  expect(d.content.startsWith(`<@${d.mentions[0].id}> `)).toBe(true);
  expect(d.mentions[0].id).toMatch(/^[1-9]\d{18}$/);
  expect(d.content).toContain(d.member.nick);
  expect(d).toMatchObject({ type: 0, timestamp: '2026-01-01T00:00:00.000000+00:00' });
  // An id that is the name of a field.
  expect(read('003-INTERACTION_CREATE.json').d.data.resolved.users[d.author.id]).toEqual({ id: d.author.id, username: d.author.username });
});

it('Slack: stands in the socket, and does not write its address', async () => {
  ws = await startMinimalWsServer({ onConnection: (c) => c.send({ type: 'hello', num_connections: 1, connection_info: { app_id: 'A0BLUEHERN1' } }) });
  api = await startPlatformApi(({ path: p }) => {
    if (p === '/apps.connections.open') return { ok: true, url: `${ws!.url}?ticket=0c1d2e3f&app_id=A0BLUEHERN1` };
    return p === '/auth.test' ? { ok: true, user_id: 'U0HELPER99', user: 'helper' } : { ok: true, ts: '9.9' };
  });
  const url = await record('slack', '--platform-url', api.url);
  bot = new Bot('slack', { token: 'xoxb-made-up', appToken: 'xapp-made-up', apiUrl: url, agent, unknownUserPolicy: 'allow' });
  await bot.start();
  expect(ws.connections[0].url).toContain('ticket=0c1d2e3f');
  ws.connections[0].send({
    type: 'events_api', envelope_id: 'b1946ac9-2492-4d23', accepts_response_payload: false,
    payload: {
      token: 'verificationtoken', team_id: 'T0HERON001', api_app_id: 'A0BLUEHERN1', type: 'event_callback', event_id: 'Ev0MADEUP01', event_time: 1793610000,
      event: { type: 'app_mention', user: 'U0ANNBLAU1', text: '<@U0HELPER99> telephone <#C0GARDEN01|garden-friends> &lt;3 <!here>', ts: '1793610000.000200', channel: 'C0GARDEN01', event_ts: '1793610000.000200' },
    },
  });
  await api.waitFor('/chat.postMessage', 1, 8000);
  // The confirmation came back through the recorder.
  expect(ws.connections[0].received).toEqual([{ envelope_id: 'b1946ac9-2492-4d23' }]);
  expect(files()).toEqual(['001-hello.json', '002-app_mention.json']);
  expectNoneOf([
    'xoxb-made-up', 'xapp-made-up', '0c1d2e3f', 'BLUEHERN', 'U0HELPER99', 'T0HERON001', 'U0ANNBLAU1', 'C0GARDEN01', 'garden-friends', 'verificationtoken',
    'b1946ac9-2492', '1793610000', 'telephone',
  ]);
  const { payload } = read('002-app_mention.json');
  expect(payload.event.text).toMatch(new RegExp(`^<@U[A-Z0-9]{9}> [a-z]{9} <#${payload.event.channel}\\|[a-z]{6}-[a-z]{7}> &lt;\\d <!here>$`));
  expect(payload.event.channel).toMatch(/^C[A-Z0-9]{9}$/);
  expect(payload.event.ts).toBe(payload.event.event_ts);
  expect(payload.event_time).toBe(1767225600);
});

it('WhatsApp: passes on the signed webhook, and records only what the bot accepted', async () => {
  api = await startPlatformApi(({ path: p }) => (p.includes('/messages') ? { messages: [{ id: 'out' }] } : { display_phone_number: '+1 555' }));
  bot = new Bot('whatsapp', { token: 'WA-TOKEN', phoneNumberId: '100000000000001', appSecret: 'made-up-secret', verifyToken: 'verify-me', apiUrl: api.url, webhookPort: 0, agent });
  await bot.start();
  const url = `${await record('whatsapp', '--bot', `http://127.0.0.1:${bot.port}/webhook`)}/webhook`;

  expect(await (await fetch(`${url}?hub.mode=subscribe&hub.verify_token=verify-me&hub.challenge=4711`)).text()).toBe('4711');
  const deliver = async (payload: unknown, secret = 'made-up-secret') => {
    const body = JSON.stringify(payload);
    return (await fetch(url, { method: 'POST', body, headers: { 'x-hub-signature-256': `sha256=${createHmac('sha256', secret).update(body).digest('hex')}` } })).status;
  };
  const change = (more: object) => ({
    object: 'whatsapp_business_account',
    entry: [{ id: '100000000000900', changes: [{ field: 'messages', value: { messaging_product: 'whatsapp', metadata: { display_phone_number: '4915112345678', phone_number_id: '100000000000001' }, ...more } }] }],
  });
  const message = change({
    contacts: [{ wa_id: '4917098765432', user_id: 'DE.13491208655302741918', profile: { name: 'Ännchenlotte Blauvogel' } }],
    messages: [{ from: '4917098765432', from_user_id: 'DE.13491208655302741918', id: 'wamid.HBgLNDkxNzA5ODc2NTQzMg==', timestamp: '1793610000', type: 'text', text: { body: 'I am Ännchenlotte, 4917098765432 ✿' } }],
  });
  expect(await deliver(message, 'wrong')).toBe(401);
  expect(await deliver(message)).toBe(200);
  expect(await deliver(change({ statuses: [{ id: 'wamid.HBgLNDkxNzA5ODc2NTQzMg==', status: 'failed', recipient_id: '4917098765432', timestamp: '1793610001', errors: [{ code: 131047, title: 'Re-engagement message' }] }] }))).toBe(200);
  await (await bot.adapter()).idle();
  expect(api.to('/messages').find((c) => c.body.type === 'text')!.body).toMatchObject({ to: '4917098765432', text: { body: 'heard: I am Ännchenlotte, 4917098765432 ✿' } });

  expect(files()).toEqual(['001-text.json', '002-status.json']);
  expectNoneOf(['WA-TOKEN', 'made-up-secret', '4917098765432', '4915112345678', '10000000000', '13491208655302741918', 'Ännchenlotte', 'Blauvogel', 'HBgLNDkxNzA5ODc2NTQzMg']);
  expect(all()).not.toContain('sha256=');
  const [text, status] = files().map((file) => read(file).entry[0].changes[0].value);
  expect(text.messages[0]).toMatchObject({ type: 'text', timestamp: '1767225600', from: expect.stringMatching(/^1\d{3}55501\d\d$/) });
  expect(text.messages[0].from).toBe(text.contacts[0].wa_id);
  expect(text.messages[0].text.body).toContain(`${text.contacts[0].profile.name.split(' ')[0]}, ${text.messages[0].from} ✿`);
  expect(text.messages[0].id).toMatch(/^wamid\./);
  expect(status.statuses[0]).toMatchObject({ id: text.messages[0].id, status: 'failed', recipient_id: text.messages[0].from, errors: [{ code: 131047 }] });
});

describe('one payload', () => {
  /** Send it through the recorder to a bot that accepts everything, and read what was written. */
  const scrubbed = async (platform: string, payload: unknown) => {
    api = await startPlatformApi(() => ({}));
    const url = await record(platform, '--bot', `${api.url}/webhook`);
    expect((await fetch(`${url}/webhook`, { method: 'POST', body: JSON.stringify(payload) })).status).toBe(200);
    expect(api.to('/webhook')[0].body).toEqual(payload);
    return read(files()[0]);
  };

  it('keeps the words of a platform, and not those of a person in the same field', async () => {
    const card = {
      name: { formatted_name: 'Karlheinz' }, phones: [{ phone: '+49 170 1234567', type: 'Mum' }], emails: [{ email: 'a@b.example', type: 'My_Boss' }],
      addresses: [{ city: 'Heronsbill', type: 'Grandma' }],
    };
    const value = {
      messaging_product: 'whatsapp',
      messages: [
        { type: 'contacts', contacts: [card] }, { type: 'image', image: { mime_type: 'image/jpeg' } }, { type: 'voice', voice: { mime_type: 'audio/ogg; codecs=opus' } },
        { type: 'document', document: { mime_type: 'application/x-karlheinz' } }, { type: 'Mum', status: 'Karlheinz', locale: 'Karlheinz', constructor: 'Karlheinz' } as object,
      ],
    };
    const { object, entry } = await scrubbed('whatsapp', { object: 'whatsapp_business_account', entry: [{ changes: [{ field: 'messages', value }] }] });
    expect(object).toBe('whatsapp_business_account');
    expect(entry[0].changes[0].field).toBe('messages');
    const { messaging_product, messages } = entry[0].changes[0].value;
    expect(messaging_product).toBe('whatsapp');
    expect(messages.map((m: any) => m.type).slice(0, 4)).toEqual(['contacts', 'image', 'voice', 'document']);
    expect([messages[1].image.mime_type, messages[2].voice.mime_type]).toEqual(['image/jpeg', 'audio/ogg; codecs=opus']);
    const [saved] = messages[0].contacts;
    expect([saved.phones[0].type, messages[4].type]).not.toContain('Mum');
    expect(saved.emails[0].type).not.toMatch(/My|Boss/);
    expect(saved.addresses[0].type).not.toBe('Grandma');
    expectNoneOf(['Karlheinz', 'Heronsbill']);
  });

  it('keeps a command of the bot at the start of a `text` only', async () => {
    const saved = await scrubbed('telegram', {
      update_id: 1,
      message: { text: '/whoami@helper_robot /status', caption: '/whoami', reply_to_message: { text: '/karlheinz' }, quote: { text: 'say /whoami' }, name: '/whoami' },
    });
    expect(saved.message.text).toMatch(/^\/whoami@[a-z]{6}_[a-z]{5} \/[a-z]{6}$/);
    expect(saved.message.reply_to_message.text).toMatch(/^\/[a-z]{9}$/);
    expect([saved.message.text.slice(-7), saved.message.caption, saved.message.name, saved.message.quote.text.slice(4)]).not.toContain('/whoami');
    expect(saved.message.text).not.toMatch(/status/);
    expectNoneOf(['karlheinz', 'helper_robot']);
  });

  it('moves the entities of Telegram with the text', async () => {
    const words = ['4917012345678901', 'https://ann.example/cv', '351912345678901', '𝓑𝓵𝓾', '@ann_blau', 'bold', '/help'];
    const at = (text: string, word: string, type: string) => ({ offset: text.indexOf(word), length: word.length, type });
    const text = words.join(' ');
    const types = ['phone_number', 'url', 'phone_number', 'italic', 'mention', 'bold', 'bot_command'];
    const entities = [...words.map((word, i) => at(text, word, types[i])), { offset: 0, length: text.length, type: 'blockquote' }];
    const saved = await scrubbed('telegram', { update_id: 1, message: { text, entities, caption: `see ${text}`, caption_entities: [at(`see ${text}`, '@ann_blau', 'mention')], entities_of: 1 } });
    const { message } = saved;
    expect(message.text.length).not.toBe(text.length);
    const parts = message.entities.map((e: any) => message.text.slice(e.offset, e.offset + e.length));
    expect(parts.pop()).toBe(message.text);
    expect(parts).toEqual(message.text.split(' '));
    expect(parts[4]).toMatch(/^@[a-z]{3}_[a-z]{4}$/);
    expect(message.entities.map((e: any) => e.type)).toEqual([...types, 'blockquote']);
    const [mention] = message.caption_entities;
    expect(message.caption.slice(mention.offset, mention.offset + mention.length)).toBe(parts[4]);
  });
});

it('leads nobody to the platform who comes through the tunnel of the webhook', async () => {
  ws = await startMinimalWsServer();
  api = await startPlatformApi(({ path: p }) => (p === '/gateway/bot' ? { url: ws!.url } : { ok: true }));
  const url = new URL(await record('discord', '--platform-url', api.url, '--bot', `${api.url}/webhook`));
  /** `fetch` cannot set the Host header. */
  const ask = (method: string, target: string, host: string, headers = {}) => new Promise<{ status?: number; first: Buffer }>((resolve, reject) => {
    const request = http.request({ host: url.hostname, port: url.port, method, path: target, headers: { host, ...headers } }, (response) => {
      response.resume().on('end', () => resolve({ status: response.statusCode, first: Buffer.alloc(0) }));
    });
    request.on('upgrade', (response, socket, head) => {
      const done = (first: Buffer) => {
        socket.destroy();
        resolve({ status: response.statusCode, first });
      };
      if (head.length) done(head);
      else socket.once('data', done);
    });
    request.on('error', reject).end(method === 'POST' ? '{}' : undefined);
  });
  expect((await ask('GET', '/gateway/bot', url.host)).status).toBe(200);
  expect((await ask('GET', '/gateway/bot', `localhost:${url.port}`)).status).toBe(200);
  const before = api.calls.length;
  for (const host of ['ann.tunnel.example', 'localhost.tunnel.example', '127.0.0.1.tunnel.example:443']) {
    expect((await ask('GET', '/users/@me', host)).status).toBe(403);
  }
  expect(api.calls).toHaveLength(before);
  expect((await ask('POST', '/webhook', 'ann.tunnel.example')).status).toBe(200);

  const upgrade = { connection: 'Upgrade', upgrade: 'websocket', 'sec-websocket-version': '13', 'sec-websocket-key': 'dGhlIHNhbXBsZSBub25jZQ==' };
  const { first } = await ask('GET', '/socket/0', 'ann.tunnel.example', upgrade);
  expect([first[0], first.readUInt16BE(2)]).toEqual([0x88, 1008]); // Closed at once.
  expect(ws.connections).toHaveLength(0);
});
