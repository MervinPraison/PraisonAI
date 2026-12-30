/**
 * What Telegram and Slack really send, taken from their public reference with
 * every field, delivered the way the platform does it. The tables say for each
 * payload whether the agent is asked, with which text, and where the answer goes.
 * The rest is what a platform does around the messages: retries, limits,
 * refusals and dropped connections.
 *
 * Some rows are choices and not promises, for example that a sticker gets
 * "I can only read text messages.". They are here so that a change is seen.
 */
import { createHmac } from 'crypto';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { Bot } from '../../../src/bots/bot';
import { PairingStore } from '../../../src/bots/pairing';
import type { SlackChatBot } from '../../../src/bots/slack';
import { startMinimalWsServer, type MinimalWsServer } from '../../helpers/minimal-ws-server';
import { reply, startPlatformApi, type ApiRequest, type PlatformApi } from '../../helpers/platform-api';

const FIXTURES = path.resolve(__dirname, '../../fixtures/platforms');
const ONLY_TEXT = 'I can only read text messages.';

/** A payload as it is sent. Keys with `$` are ours: `$source` is the page it is from, `$headers` came with it. */
function load(platform: string, name: string): { body: any; headers: Record<string, string>; source: string[] } {
  const file = JSON.parse(fs.readFileSync(path.join(FIXTURES, platform, `${name}.json`), 'utf8'));
  const body = Object.fromEntries(Object.entries(file).filter(([key]) => !key.startsWith('$')));
  return { body, headers: file.$headers ?? {}, source: [file.$source].flat() };
}
const names = (platform: string) => fs.readdirSync(path.join(FIXTURES, platform)).map((file) => file.replace(/\.json$/, '')).sort();

let api: PlatformApi;
let ws: MinimalWsServer | undefined;
let dir: string;
let asked: string[];
let logged: string[];
/** What the agent does with a text. A test can replace it. */
let think: (text: string) => unknown;
const running: Array<{ stop(): Promise<void> }> = [];

const agent = { chat: async (text: string) => (asked.push(text), think(text)) };
const until = async (done: () => unknown, what: string) => {
  for (const end = Date.now() + 5000; !done();) {
    if (Date.now() > end) throw new Error(`timed out: ${what}`);
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
};
function make(platform: 'telegram' | 'slack', options: Record<string, unknown>): Bot {
  const bot = new Bot<string>(platform, {
    apiUrl: api.url, agent, pairingStore: new PairingStore({ storeDir: dir }), unknownUserPolicy: 'allow', webhookPort: 0, ...options,
  });
  running.push(bot);
  return bot;
}
/** Waits asked for before a message is sent again, in seconds. They are not waited out. */
async function skipWaits(bot: Bot): Promise<number[]> {
  const waits: number[] = [];
  jest.spyOn((await bot.adapter()) as any, 'sleep').mockImplementation(async (seconds) => void waits.push(seconds as number));
  return waits;
}
const idle = async (bot: Bot) => (await bot.adapter()).idle();

beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'payloads-'));
  asked = [];
  logged = [];
  think = (text) => `heard: ${text}`;
  for (const method of ['warn', 'error'] as const) {
    jest.spyOn(console, method).mockImplementation((...args) => void logged.push(args.map(String).join(' ')));
  }
});
afterEach(async () => {
  await Promise.all(running.splice(0).map((bot) => bot.stop()));
  await api.close();
  await ws?.close();
  ws = undefined;
  jest.restoreAllMocks();
  fs.rmSync(dir, { recursive: true, force: true });
});

describe('Telegram', () => {
  const TOKEN = '7000000001:MADE-UP';
  const refuse = (code: number, description: string, parameters?: object) =>
    reply({ status: code, json: { ok: false, error_code: code, description, ...(parameters ? { parameters } : {}) } });
  /** Updates Telegram holds until they are confirmed with a higher `offset`. */
  let held: any[];
  let release: () => void;
  /** Answers to the next calls of a method, in place of a good one. */
  let next: Record<string, unknown[]>;
  let polls: number[];
  const push = (...updates: any[]) => {
    held.push(...updates);
    release();
  };

  /** Telegram's own checks of a text: tags have to nest, and 1 to 4096 characters have to be left. */
  function checkText({ text, parse_mode: mode }: any): unknown {
    let shown = text;
    if (mode === 'HTML') {
      const open: string[] = [];
      for (const [, end, tag] of text.matchAll(/<(\/?)([a-z]+)[^>]*>/g)) {
        if (!end) open.push(tag);
        else if (open.pop() !== tag) return refuse(400, `Bad Request: can't parse entities: Unmatched end tag "</${tag}>"`);
      }
      if (open.length) return refuse(400, `Bad Request: can't parse entities: Can't find end tag corresponding to start tag "${open.pop()}"`);
      shown = text.replace(/<[^>]+>/g, '').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');
    }
    if (!shown.trim()) return refuse(400, 'Bad Request: message text is empty');
    return shown.length > 4096 ? refuse(400, 'Bad Request: message is too long') : undefined;
  }

  beforeEach(async () => {
    held = [];
    release = () => undefined;
    next = {};
    polls = [];
    let sent = 5000;
    api = await startPlatformApi(async ({ path: p, body }: ApiRequest) => {
      const method = p.slice(`/bot${TOKEN}/`.length);
      if (method === 'getUpdates' && body.timeout) polls.push(Date.now());
      const instead = next[method]?.shift();
      if (instead) return instead;
      const ok = (result: unknown) => ({ ok: true, result });
      if (method === 'getMe') return ok({ id: 7000000001, is_bot: true, first_name: 'Helper', username: 'helper_bot', can_join_groups: true, can_read_all_group_messages: false, supports_inline_queries: false });
      if (method === 'getUpdates') {
        held = held.filter((update) => update.update_id >= body.offset);
        if (!held.length && body.timeout) await new Promise<void>((resolve) => { release = resolve; setTimeout(resolve, 200).unref(); });
        return ok(held);
      }
      if (method === 'sendMessage') return checkText(body) ?? ok({ message_id: sent++, date: 1766700000, chat: { id: body.chat_id }, text: body.text });
      return ok(true);
    });
  });
  const telegram = (options: Record<string, unknown> = {}) => make('telegram', { token: TOKEN, ...options });
  const sent = () => api.to('/sendMessage').map((call) => call.body);
  const confirmed = (offset: number) => until(() => api.to('/getUpdates').some((call) => call.body.offset >= offset), `offset ${offset}`);
  const message = (id: number, text: string, extra: object = {}) => {
    const { body } = load('telegram', 'text-private');
    return { update_id: id, message: { ...body.message, message_id: id, text, entities: undefined, ...extra } };
  };

  /** File, text the agent got (null: not asked), and the message that was sent (null: none). */
  const PRIVATE = '1111111';
  const GROUP = '-1002222222222';
  const cases: Array<[file: string, text: string | null, answer: object | null]> = [
    // Bold and italics are entities next to the text, so the agent does not see them.
    ['text-private', 'Bold and italics', { chat_id: PRIVATE, text: 'heard: Bold and italics' }],
    // The first message of every new chat. There is no built-in /start, so it is a question to the agent.
    ['start-command', '/start', { chat_id: PRIVATE, text: 'heard: /start' }],
    ['mention-group', 'what is the time in Tokyo?', { chat_id: GROUP, text: 'heard: what is the time in Tokyo?', reply_parameters: { message_id: 2001, allow_sending_without_reply: true } }],
    // The agent does not get the text that was answered. It knows it only from its own conversation.
    ['reply-to-bot', 'and in Delhi?', { chat_id: GROUP, text: 'heard: and in Delhi?', reply_parameters: { message_id: 2003, allow_sending_without_reply: true } }],
    ['mention-topic', 'Plan a trip,', { chat_id: GROUP, message_thread_id: 2010, text: 'heard: Plan a trip,', reply_parameters: { message_id: 2011, allow_sending_without_reply: true } }],
    // Only the caption: the agent is not told that there was a picture.
    ['photo-caption', 'What is on this picture?', { chat_id: PRIVATE, text: 'heard: What is on this picture?' }],
    ['voice', null, { chat_id: PRIVATE, text: ONLY_TEXT }],
    ['sticker', null, { chat_id: PRIVATE, text: ONLY_TEXT }],
    // Quiet from here on.
    ['edited-message', null, null],
    ['channel-post', null, null],
    // The button keeps its waiting mark, because answerCallbackQuery is not called.
    ['callback-query', null, null],
    ['new-member', null, null],
    // An admin who writes in the name of the group is a bot for Telegram.
    ['anonymous-admin', null, null],
  ];
  const HTML = { parse_mode: 'HTML' };

  it('has a row for every file, and every file names its page', () => {
    expect(cases.map(([name]) => name).sort()).toEqual(names('telegram'));
    for (const name of names('telegram')) {
      expect(load('telegram', name).source).toEqual(expect.arrayContaining([expect.stringMatching(/^https:\/\/core\.telegram\.org\/bots\//)]));
    }
  });

  describe.each(['long polling', 'a webhook'])('by %s', (way) => {
    async function deliver(options: Record<string, unknown>, ...payloads: any[]): Promise<Bot> {
      if (way === 'long polling') {
        const bot = telegram(options);
        await bot.start();
        push(...payloads);
        await confirmed(payloads.at(-1).update_id + 1);
        await idle(bot);
        return bot;
      }
      const bot = telegram({ ...options, mode: 'webhook', webhookUrl: 'https://bot.example/webhook' });
      await bot.start();
      const { secret_token: secret } = api.to('/setWebhook')[0].body;
      for (const payload of payloads) {
        const response = await fetch(`http://127.0.0.1:${bot.port}/webhook`, {
          method: 'POST', headers: { 'content-type': 'application/json', 'x-telegram-bot-api-secret-token': secret }, body: JSON.stringify(payload),
        });
        expect(response.status).toBe(200);
      }
      await idle(bot);
      return bot;
    }

    it.each(cases)('%s', async (name, text, answer) => {
      await deliver({}, load('telegram', name).body);
      expect(asked).toEqual(text === null ? [] : [text]);
      expect(sent()).toEqual(answer ? [{ ...answer, ...HTML }] : []);
      expect(logged).toEqual([]);
    });

    it('stays quiet for the same payloads when it answers everything in a group', async () => {
      const quiet = cases.filter(([, , answer]) => !answer).map(([name]) => load('telegram', name).body);
      await deliver({ groupPolicy: 'respond_all' }, ...quiet);
      expect([asked, sent(), logged]).toEqual([[], [], []]);
    });

    it('answers all of them when they come at once', async () => {
      await deliver({}, ...cases.map(([name]) => load('telegram', name).body));
      expect([...asked].sort()).toEqual(cases.flatMap(([, text]) => (text === null ? [] : [text])).sort());
      expect(sent()).toHaveLength(cases.filter(([, , answer]) => answer).length);
    });
  });

  it('asks Telegram for new messages only', async () => {
    await telegram().start();
    await api.waitFor('/getUpdates');
    expect(api.to('/getUpdates')[0].body).toEqual({ offset: 0, timeout: 30, allowed_updates: ['message', 'callback_query'] });
  });

  it('goes on after a handler that throws: the message is confirmed, logged and not tried again', async () => {
    const seen: string[] = [];
    const bot = telegram().onMessage(({ text }) => {
      seen.push(text);
      if (text === 'bad') throw new Error('handler broke');
    });
    await bot.start();
    push(message(20, 'bad'), message(21, 'good'));
    await confirmed(22);
    push(message(22, 'later'));
    await confirmed(23);
    await idle(bot);
    expect(seen).toEqual(['bad', 'good', 'later']);
    // The user who wrote 'bad' hears nothing.
    expect(sent().map((body) => body.text).sort()).toEqual(['heard: good', 'heard: later']);
    expect(logged).toEqual([expect.stringContaining('handler broke')]);
  });

  it('tells the user when the agent failed, without the reason', async () => {
    think = () => Promise.reject(new Error('internal detail'));
    const bot = telegram();
    await bot.start();
    push(message(20, 'hi'));
    await confirmed(21);
    await idle(bot);
    expect(sent().map((body) => body.text)).toEqual(['Sorry, something went wrong. Please try again.']);
    expect(logged.join()).toContain('internal detail');
  });

  it('keeps trying while another program reads with the same token (409), and says so once', async () => {
    const conflict = () => refuse(409, 'Conflict: terminated by other getUpdates request; make sure that only one bot instance is running');
    next.getUpdates = [conflict(), conflict()];
    const bot = telegram();
    await bot.start();
    push(message(20, 'hi'));
    await api.waitFor('/sendMessage');
    expect(bot.isRunning).toBe(true);
    expect(logged).toEqual([expect.stringContaining('only one bot instance is running')]);
    expect(logged[0]).not.toContain(TOKEN);
    expect(asked).toEqual(['hi']);
  });

  it('waits as long as Telegram says before it reads again (429)', async () => {
    next.getUpdates = [refuse(429, 'Too Many Requests: retry after 1', { retry_after: 1 })];
    await telegram().start();
    push(message(20, 'hi'));
    await api.waitFor('/sendMessage', 1, 5000);
    // A timer may fire a little early. Without the wait it is half a second at most.
    expect(polls[1] - polls[0]).toBeGreaterThan(950);
    expect(asked).toEqual(['hi']);
  });

  it('stops when the token is revoked while it runs', async () => {
    const bot = telegram();
    const run = bot.run();
    await api.waitFor('/getUpdates');
    next.getUpdates = [refuse(401, 'Unauthorized')];
    release();
    await expect(run).rejects.toThrow('Unauthorized');
    expect(bot.isRunning).toBe(false);
  });

  it('sends an answer again after the wait that Telegram asks for (429)', async () => {
    next.sendMessage = [refuse(429, 'Too Many Requests: retry after 7', { retry_after: 7 })];
    const bot = telegram();
    const waits = await skipWaits(bot);
    await bot.start();
    push(message(20, 'hi'));
    await confirmed(21);
    await idle(bot);
    expect(waits).toEqual([7]);
    expect(sent().map((body) => body.text)).toEqual(['heard: hi', 'heard: hi']);
    expect(logged).toEqual([]);
  });

  it('gives an answer up after three refusals, and writes it to the log', async () => {
    next.sendMessage = [1, 2, 3].map((n) => refuse(429, `Too Many Requests: retry after ${n}`, { retry_after: n }));
    const bot = telegram();
    const waits = await skipWaits(bot);
    await bot.start();
    push(message(20, 'hi'));
    await confirmed(21);
    await idle(bot);
    expect(waits).toEqual([1, 2]);
    expect(sent()).toHaveLength(3);
    expect(logged).toEqual([expect.stringMatching(/an answer to chat \S+ could not be sent/)]);
  });

  it('does not wait on when it is stopped, and does not send again', async () => {
    next.sendMessage = [refuse(429, 'Too Many Requests: retry after 3600', { retry_after: 3600 })];
    const bot = telegram();
    await bot.start();
    push(message(20, 'hi'));
    await api.waitFor('/sendMessage');
    await bot.stop();
    expect(sent()).toHaveLength(1);
    expect(logged).toEqual([expect.stringMatching(/an answer to chat \S+ could not be sent: .*Too Many Requests/)]);
    expect(logged[0]).not.toContain('heard: hi');
  });

  it('gives up an answer that would be sent again after a short fault (503) when it is stopped', async () => {
    next.sendMessage = [1, 2, 3].map(() => refuse(503, 'Service Unavailable'));
    const bot = telegram();
    // Stopped at the very start of the wait. A wait that goes on would end in a second message.
    const adapter = (await bot.adapter()) as any;
    const sleep = adapter.sleep.bind(adapter);
    let stopped: Promise<void> | undefined;
    jest.spyOn(adapter, 'sleep').mockImplementation((seconds) => {
      const wait = sleep(seconds);
      stopped = bot.stop();
      return wait;
    });
    await bot.start();
    push(message(20, 'hi'));
    await until(() => stopped, 'the wait');
    await stopped;
    expect(sent()).toHaveLength(1);
    expect(logged).toEqual([expect.stringMatching(/an answer to chat \S+ could not be sent/)]);
  });

  it('puts no listener on a shared signal for each answer that waits, and works again after a new start', async () => {
    const chats = 12;
    next.sendMessage = Array.from({ length: chats }, () => refuse(429, 'Too Many Requests: retry after 3600', { retry_after: 3600 }));
    const bot = telegram();
    const waiting = jest.spyOn((await bot.adapter()) as any, 'sleep');
    const added = jest.spyOn(EventTarget.prototype, 'addEventListener');
    await bot.start();
    push(...Array.from({ length: chats }, (_, n) => message(20 + n, 'hi', { chat: { id: 500 + n, type: 'private', first_name: 'Ada' } })));
    await until(() => waiting.mock.calls.length === chats, 'every answer waits');
    const perSignal = new Map<unknown, number>();
    added.mock.contexts.forEach((target, n) => {
      if (added.mock.calls[n][0] === 'abort') perSignal.set(target, (perSignal.get(target) ?? 0) + 1);
    });
    // Node 18 and 20 print "Possible EventTarget memory leak detected" from the eleventh on.
    expect(Math.max(0, ...perSignal.values())).toBeLessThan(chats);

    await bot.stop();
    expect(sent()).toHaveLength(chats);
    expect(logged).toHaveLength(chats);

    waiting.mockImplementation(async () => undefined);
    next.sendMessage = [refuse(503, 'Service Unavailable')];
    await bot.start();
    push(message(60, 'back'));
    await confirmed(61);
    await idle(bot);
    expect(sent().slice(chats).map((body) => body.text)).toEqual(['heard: back', 'heard: back']);
  });

  it('answers each picture of an album on its own, so the ones without a caption get the notice', async () => {
    const { body } = load('telegram', 'photo-caption');
    const picture = (n: number, caption?: string) => ({ update_id: 20 + n, message: { ...body.message, message_id: 20 + n, media_group_id: '13900000000000001', caption } });
    const bot = telegram();
    await bot.start();
    push(picture(0, 'my trip'), picture(1), picture(2));
    await confirmed(23);
    await idle(bot);
    expect(sent().map((answer) => answer.text).sort()).toEqual([ONLY_TEXT, ONLY_TEXT, 'heard: my trip']);
  });

  it('does not write again to a user who blocked the bot', async () => {
    next.sendMessage = [refuse(403, 'Forbidden: bot was blocked by the user')];
    const bot = telegram();
    const waits = await skipWaits(bot);
    await bot.start();
    push(message(20, 'hi'));
    await confirmed(21);
    await idle(bot);
    expect([waits, sent().length]).toEqual([[], 1]);
    expect(logged).toEqual([expect.stringContaining('blocked by the user')]);
  });

  it('splits an answer of more than 4096 characters without losing any', async () => {
    const words = Array.from({ length: 2000 }, (_, i) => `wort${i}`).join(' ');
    think = () => words;
    const bot = telegram();
    await bot.start();
    push({ ...load('telegram', 'mention-group').body, update_id: 20 });
    await confirmed(21);
    await idle(bot);
    const texts = sent().map((body) => body.text);
    expect(texts.length).toBe(Math.ceil(words.length / 4096));
    expect(Math.max(...texts.map((text) => text.length))).toBeLessThanOrEqual(4096);
    expect(texts.join(' ')).toBe(words);
    // Only the first part is shown as a reply.
    expect(sent().map((body) => 'reply_parameters' in body)).toEqual(texts.map((_, i) => i === 0));
  });

  it('counts the length without tags, as Telegram does', async () => {
    think = () => '**a** '.repeat(682).trim(); // 4091 characters of markdown, more than 5000 with tags.
    const bot = telegram();
    await bot.start();
    push(message(20, 'hi'));
    await confirmed(21);
    await idle(bot);
    expect(sent()).toHaveLength(1);
    expect(sent()[0].text.length).toBeGreaterThan(4096);
  });

  it('shows a code block that is cut in two as plain text with its fences', async () => {
    const lines = Array.from({ length: 400 }, (_, i) => `const value${i} = ${i};`);
    think = () => ['```js', ...lines, '```'].join('\n');
    const bot = telegram();
    await bot.start();
    push(message(20, 'hi'));
    await confirmed(21);
    await idle(bot);
    const texts = sent().map((body) => body.text);
    expect(texts.length).toBeGreaterThan(1);
    expect(texts[0]).toMatch(/^```js\n/);
    expect(texts.join('')).not.toContain('<pre>');
    expect(texts.join('\n')).toBe(['```js', ...lines, '```'].join('\n'));
  });

  it('sends the text as it is when Telegram refuses the formatting', async () => {
    think = () => '**bold and *both** italic*';
    const bot = telegram();
    await bot.start();
    push(message(20, 'hi'));
    await confirmed(21);
    await idle(bot);
    expect(sent()).toEqual([
      { chat_id: PRIVATE, text: '<b>bold and <i>both</b> italic</i>', parse_mode: 'HTML' },
      { chat_id: PRIVATE, text: '**bold and *both** italic*' },
    ]);
    expect(logged).toEqual([]);
  });
});

describe('Slack', () => {
  const SECRET = 'made-up-signing-secret';
  const BOT = 'U0LAN0Z89';
  let next: Record<string, unknown[]>;
  beforeEach(async () => {
    next = {};
    let ts = 0;
    api = await startPlatformApi(({ path: p, body }) => {
      const instead = next[p.slice(1)]?.shift();
      if (instead) return instead;
      if (p === '/auth.test') return { ok: true, url: 'https://example.slack.example/', team: 'Example', user: 'helper', team_id: 'T123ABC456', user_id: BOT, bot_id: 'B0HELPER01', is_enterprise_install: false };
      if (p === '/apps.connections.open') return { ok: true, url: `${ws!.url}/link/?ticket=${api.to(p).length}` };
      if (p === '/chat.postMessage') return { ok: true, channel: body.channel, ts: `1766800000.00000${++ts}`, message: { type: 'message', text: body.text, bot_id: 'B0HELPER01' } };
      return { ok: false, error: 'unknown_method' };
    });
  });
  const posted = () => api.to('/chat.postMessage').map((call) => call.body);
  const now = () => Math.floor(Date.now() / 1000);
  const sign = (body: string, at: number | string = now(), secret = SECRET) => ({
    'x-slack-request-timestamp': String(at),
    'x-slack-signature': `v0=${createHmac('sha256', secret).update(`v0:${at}:${body}`).digest('hex')}`,
  });
  const byWebhook = async (options: Record<string, unknown> = {}) => {
    const bot = make('slack', { token: 'xoxb-made-up', signingSecret: SECRET, mode: 'webhook', ...options });
    await bot.start();
    return bot;
  };
  const post = (bot: Bot, body: string, headers: Record<string, string> = sign(body)) =>
    fetch(`http://127.0.0.1:${bot.port}/webhook`, { method: 'POST', body, headers: { 'content-type': 'application/json', ...headers } });

  const bySocket = async (options: Record<string, unknown> = {}) => {
    ws = await startMinimalWsServer({
      onConnection: (connection) => connection.send({
        type: 'hello', num_connections: 1, connection_info: { app_id: 'A123ABC456' },
        debug_info: { host: 'applink-1', build_number: 54, approximate_connection_time: 3600 },
      }),
    });
    const bot = make('slack', { token: 'xoxb-made-up', appToken: 'xapp-made-up', ...options });
    await bot.start();
    return bot;
  };
  const connection = () => ws!.connections.at(-1)!;
  let envelopes = 0;
  /** Send something over the socket the way Slack wraps it, and wait until the bot confirmed it. */
  const envelope = async (payload: any, type = 'events_api', extra: object = { retry_attempt: 0, retry_reason: '' }) => {
    const id = `dbdd0ef3-1543-4f94-bfb4-${String(++envelopes).padStart(12, '0')}`;
    const socket = connection();
    socket.send({ envelope_id: id, type, accepts_response_payload: type !== 'events_api', payload, ...extra });
    await until(() => socket.received.some((m) => m.envelope_id === id), `confirmation of ${type}`);
    return id;
  };

  const CHANNEL = 'C123ABC456';
  const DIRECT = 'D024BE91L';
  const cases: Array<[file: string, text: string | null, answer: object | null]> = [
    // Slack's escapes are undone; its own way to write a link is passed on as it is.
    ['app-mention', 'is a < b in <https://example.com/a?x=1&y=2|this page>?', { channel: CHANNEL, text: 'heard: is a < b in <https://example.com/a?x=1&y=2|this page>?' }],
    ['direct-message', 'Hello hello can you hear me?', { channel: DIRECT, text: 'heard: Hello hello can you hear me?' }],
    ['thread-reply', 'one island', { channel: CHANNEL, thread_ts: '1766600000.003543', text: 'heard: one island' }],
    // Only the text: the agent is not told that there was a file.
    ['file-share', 'We got one!', { channel: DIRECT, text: 'heard: We got one!' }],
    ['file-share-no-text', null, { channel: DIRECT, text: ONLY_TEXT }],
    // The first delivery did not arrive, so this is the first time that the bot sees it.
    ['event-retry', 'Are you there?', { channel: DIRECT, text: 'heard: Are you there?' }],
    // Quiet from here on.
    ['message-changed', null, null],
    ['message-deleted', null, null],
    ['bot-message', null, null],
    ['bot-message-without-subtype', null, null],
    ['channel-chatter', null, null],
    ['channel-join', null, null],
  ];
  /** Not events, and only ever sent to a webhook. */
  const NOTICES = ['app-rate-limited', 'url-verification'];

  it('has a row for every file, and every file names its page', () => {
    expect([...cases.map(([name]) => name), ...NOTICES].sort()).toEqual(names('slack'));
    for (const name of names('slack')) {
      expect(load('slack', name).source).toEqual(expect.arrayContaining([expect.stringMatching(/^https:\/\/docs\.slack\.dev\//)]));
    }
  });

  describe.each(['a signed webhook', 'Socket Mode'])('by %s', (way) => {
    async function deliver(options: Record<string, unknown>, ...files: string[]): Promise<void> {
      const bot = await (way === 'Socket Mode' ? bySocket : byWebhook)(options);
      for (const { body, headers } of files.map((name) => load('slack', name))) {
        if (way === 'Socket Mode') {
          await envelope(body, 'events_api', { retry_attempt: Number(headers['x-slack-retry-num'] ?? 0), retry_reason: headers['x-slack-retry-reason'] ?? '' });
        } else {
          const text = JSON.stringify(body);
          expect((await post(bot, text, { ...sign(text), ...headers })).status).toBe(200);
        }
      }
      await idle(bot);
    }

    it.each(cases)('%s', async (name, text, answer) => {
      await deliver({}, name);
      expect(asked).toEqual(text === null ? [] : [text]);
      expect(posted()).toEqual(answer ? [answer] : []);
      expect(logged).toEqual([]);
    });

    it('stays quiet for edits, notices and other bots when it answers everything in a channel', async () => {
      await deliver({ groupPolicy: 'respond_all' }, ...cases.filter(([, , answer]) => !answer).map(([name]) => name));
      expect(asked).toEqual(['Hello world']); // channel-chatter, which a person wrote.
      expect(posted()).toHaveLength(1);
    });
  });

  it('opens a thread for a mention when replyInThread is set', async () => {
    const bot = await bySocket({ replyInThread: true });
    await envelope(load('slack', 'app-mention').body);
    await idle(bot);
    expect(posted()[0]).toMatchObject({ channel: CHANNEL, thread_ts: '1766700001.000016' });
  });

  describe('webhook', () => {
    const event = () => JSON.stringify(load('slack', 'direct-message').body);

    it('answers the address check with the challenge, but only when it is signed', async () => {
      const bot = await byWebhook();
      const { body } = load('slack', 'url-verification');
      const response = await post(bot, JSON.stringify(body));
      expect([response.status, response.headers.get('content-type'), await response.text()]).toEqual([200, 'text/plain', body.challenge]);
      expect((await post(bot, JSON.stringify(body), {})).status).toBe(401);
    });

    it('confirms the notice that events were held back', async () => {
      const bot = await byWebhook();
      expect((await post(bot, JSON.stringify(load('slack', 'app-rate-limited').body))).status).toBe(200);
      await idle(bot);
      expect([asked, posted()]).toEqual([[], []]);
    });

    it.each<[string, (body: string) => Record<string, string>]>([
      ['no signature', () => ({})],
      ['no time', (body) => ({ 'x-slack-signature': sign(body)['x-slack-signature'] })],
      ['another secret', (body) => sign(body, now(), 'another')],
      ['a signature of another text', (body) => sign(`${body} `)],
      ['another time than the signed one', (body) => ({ ...sign(body), 'x-slack-request-timestamp': String(now() - 5) })],
      ['a signature that is six minutes old', (body) => sign(body, now() - 360)],
      ['a time six minutes ahead', (body) => sign(body, now() + 360)],
      ['a time that is no number', (body) => sign(body, 'soon')],
      ['a shortened signature', (body) => ({ ...sign(body), 'x-slack-signature': sign(body)['x-slack-signature'].slice(0, 20) })],
    ])('refuses %s', async (_what, headers) => {
      const bot = await byWebhook();
      expect((await post(bot, event(), headers(event()))).status).toBe(401);
      await idle(bot);
      expect(asked).toEqual([]);
    });

    it('accepts a signature that is four minutes old, and text in any script', async () => {
      const { body } = load('slack', 'direct-message');
      const text = JSON.stringify({ ...body, event: { ...body.event, text: 'வணக்கம் 👋🏽 – naïve' } });
      const bot = await byWebhook();
      expect((await post(bot, text, sign(text, now() - 240))).status).toBe(200);
      await idle(bot);
      expect(asked).toEqual(['வணக்கம் 👋🏽 – naïve']);
    });

    it('refuses other methods and a body that is no JSON', async () => {
      const bot = await byWebhook();
      expect((await fetch(`http://127.0.0.1:${bot.port}/webhook`)).status).toBe(405);
      expect((await post(bot, 'payload=1')).status).toBe(400);
    });

    it('confirms before the agent is done, and answers a repeated delivery only once', async () => {
      let finish!: (text: string) => void;
      think = () => new Promise((resolve) => { finish = resolve; });
      const bot = await byWebhook();
      const events: string[] = [];
      ((await bot.adapter()) as SlackChatBot).onEvent = async (seen) => void events.push(seen.type);
      // Slack waits three seconds. This comes back although the agent is not done.
      expect((await post(bot, event())).status).toBe(200);
      for (const [num, reason] of [['1', 'http_timeout'], ['2', 'connection_failed'], ['3', 'http_error']]) {
        const again = await post(bot, event(), { ...sign(event()), 'x-slack-retry-num': num, 'x-slack-retry-reason': reason });
        expect(again.status).toBe(200);
      }
      await until(() => asked.length, 'the agent');
      finish('done');
      await idle(bot);
      expect(events).toEqual(['message']);
      expect(asked).toHaveLength(1);
      expect(posted()).toEqual([{ channel: DIRECT, text: 'done' }]);
    });

    it('answers the retry of an event that it could not take the first time', async () => {
      // A bot in a route of your own app asks who it is when the first event arrives.
      next['auth.test'] = [reply({ status: 503, json: { ok: false, error: 'service_unavailable' } })];
      const bot = make('slack', { token: 'xoxb-made-up', signingSecret: SECRET, mode: 'webhook' });
      const { body, headers } = load('slack', 'event-retry');
      const request = (extra: object) => {
        const text = JSON.stringify(body);
        return new Request('https://app.example/slack', { method: 'POST', body: text, headers: { ...sign(text), ...extra } });
      };
      const waiting: Array<Promise<unknown>> = [];
      const context = { waitUntil: (work: Promise<unknown>) => void waiting.push(work) };
      // The error goes to the app, which answers 500, and Slack sends the event again.
      await expect(bot.webhook(request({}), context)).rejects.toThrow('service_unavailable');
      expect((await bot.webhook(request(headers), context)).status).toBe(200);
      await Promise.all(waiting);
      expect(asked).toEqual(['Are you there?']);
      expect(posted()).toHaveLength(1);
    });
  });

  describe('Socket Mode', () => {
    it('confirms an event before the agent is done, with nothing but its id', async () => {
      let finish!: (text: string) => void;
      think = () => new Promise((resolve) => { finish = resolve; });
      const bot = await bySocket();
      const id = await envelope(load('slack', 'direct-message').body);
      await until(() => asked.length, 'the agent');
      expect(connection().received).toEqual([{ envelope_id: id }]);
      expect(posted()).toEqual([]);
      finish('done');
      await idle(bot);
      expect(posted()).toEqual([{ channel: DIRECT, text: 'done' }]);
    });

    it('confirms slash commands and buttons, and does nothing with them', async () => {
      const bot = await bySocket();
      await envelope({
        token: 'made-up', team_id: 'T123ABC456', team_domain: 'example', channel_id: CHANNEL, channel_name: 'general', user_id: 'U123ABC456',
        user_name: 'ann', command: '/ask', text: 'what is up', response_url: 'https://hooks.slack.example/commands/1', trigger_id: '1.2.3',
      }, 'slash_commands', {});
      await envelope({
        type: 'block_actions', team: { id: 'T123ABC456', domain: 'example' }, user: { id: 'U123ABC456', username: 'ann', team_id: 'T123ABC456' },
        channel: { id: CHANNEL, name: 'general' }, response_url: 'https://hooks.slack.example/actions/1',
        actions: [{ action_id: 'WaXA', block_id: '=qXel', text: { type: 'plain_text', text: 'View', emoji: true }, value: 'click_me_123', type: 'button', action_ts: '1766700000.840180' }],
      }, 'interactive', {});
      await idle(bot);
      expect([asked, posted(), logged]).toEqual([[], [], []]);
    });

    it.each<[string, () => void]>([
      ['Slack warns that the connection ends soon', () => connection().send({ type: 'disconnect', reason: 'warning', debug_info: { host: 'wss-111.slack.example' } })],
      ['Slack wants a fresh connection', () => connection().send({ type: 'disconnect', reason: 'refresh_requested', debug_info: { host: 'wss-111.slack.example' } })],
      ['the connection breaks', () => connection().close(1011)],
    ])('connects again when %s, and does not answer a repeated event twice', async (_when, end) => {
      const bot = await bySocket();
      const { body } = load('slack', 'direct-message');
      await envelope(body);
      end();
      await until(() => ws!.connections.length === 2, 'a second connection');
      // Each connection has an address of its own.
      expect(ws!.connections.map((c) => c.url.split('?')[1])).toEqual(['ticket=1', 'ticket=2']);
      await envelope(body, 'events_api', { retry_attempt: 1, retry_reason: 'timeout' });
      await envelope(load('slack', 'app-mention').body);
      await idle(bot);
      expect(asked).toHaveLength(2);
      expect(posted().map((message) => message.channel).sort()).toEqual([CHANNEL, DIRECT]);
      expect(bot.isRunning).toBe(true);
    });

    it('stops when Socket Mode is switched off in the settings of the app', async () => {
      await bySocket();
      const [bot] = running as Bot[];
      const run = bot.run();
      connection().send({ type: 'disconnect', reason: 'link_disabled', debug_info: { host: 'wss-111.slack.example' } });
      await expect(run).rejects.toThrow('Socket Mode was turned off');
      expect(bot.isRunning).toBe(false);
      expect(ws!.connections).toHaveLength(1);
    });
  });

  it('splits an answer of more than 4000 characters, and keeps all parts in the thread', async () => {
    const words = Array.from({ length: 2000 }, (_, i) => `wort${i}`).join(' ');
    think = () => words;
    const bot = await bySocket();
    await envelope(load('slack', 'thread-reply').body);
    await idle(bot);
    const texts = posted().map((message) => message.text);
    expect(texts.length).toBe(Math.ceil(words.length / 4000));
    expect(Math.max(...texts.map((text) => text.length))).toBeLessThanOrEqual(4000);
    expect(texts.join(' ')).toBe(words);
    expect(new Set(posted().map((message) => message.thread_ts))).toEqual(new Set(['1766600000.003543']));
  });

  it('sends an answer again after the time in Retry-After', async () => {
    next['chat.postMessage'] = [reply({ status: 429, headers: { 'retry-after': '30' }, json: { ok: false, error: 'ratelimited' } })];
    const bot = await bySocket();
    const waits = await skipWaits(bot);
    await envelope(load('slack', 'direct-message').body);
    await idle(bot);
    expect(waits).toEqual([30]);
    expect(posted()).toHaveLength(2);
    expect(logged).toEqual([]);
  });

  it('does not repeat an answer that Slack refuses for good', async () => {
    next['chat.postMessage'] = [{ ok: false, error: 'not_in_channel' }];
    const bot = await bySocket();
    const waits = await skipWaits(bot);
    await envelope(load('slack', 'app-mention').body);
    await idle(bot);
    expect([waits, posted().length]).toEqual([[], 1]);
    expect(logged).toEqual([expect.stringContaining('not_in_channel')]);
  });
});
