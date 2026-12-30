/**
 * Every built-in bot against a local server that speaks the platform's own
 * protocol, with a real Agent over a real (local) model server. Nothing of the
 * SDK is replaced.
 */
import { createHmac } from 'crypto';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { Agent, AgentTeam, ApprovalManager, Bot, BotOS } from '../../../src/index';
import { PairingStore } from '../../../src/bots/pairing';
import { until } from '../../helpers/wait';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { startMinimalWsServer, type MinimalWsServer } from '../../helpers/minimal-ws-server';
import { reply, startPlatformApi, type PlatformApi } from '../../helpers/platform-api';
import { reportUnhandledRejections } from '../../helpers/unhandled-rejections';

let model: ModelServer;
let api: PlatformApi;
let ws: MinimalWsServer | undefined;
let dir: string;
const running: Array<{ stop(): Promise<void> }> = [];

const pairingStore = () => new PairingStore({ storeDir: dir });
/** Repeats every user message of the conversation, which shows what the agent remembers. */
const makeAgent = () => new Agent({ instructions: 'You repeat.', llm: 'openai/gpt-6-luna', baseURL: model.url, apiKey: 'dummy', verbose: false } as any);
const keep = <T extends { stop(): Promise<void> }>(bot: T): T => (running.push(bot), bot);

beforeEach(async () => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bots-'));
  model = await startModelServer((request) => ({
    text: `heard: ${request.messages.filter((m) => m.role === 'user').map((m) => m.content).join(' | ')}`,
  }));
});
afterEach(async () => {
  await Promise.all(running.splice(0).map((bot) => bot.stop()));
  await api?.close();
  await ws?.close();
  ws = undefined;
  await model.close();
  fs.rmSync(dir, { recursive: true, force: true });
});

describe('Telegram', () => {
  let queue: any[];
  let release: (() => void) | undefined;
  const push = (...messages: any[]) => {
    for (const message of messages) queue.push({ update_id: queue.length + 1, message: { message_id: queue.length + 1, ...message } });
    release?.();
  };
  const from = (id: number, chat: any = { id, type: 'private' }) => ({ from: { id, username: `u${id}`, is_bot: false }, chat });

  beforeEach(async () => {
    queue = [];
    let sent = 100;
    api = await startPlatformApi(async ({ path: p, body }) => {
      if (!p.startsWith('/botTG-TOKEN/')) return reply({ status: 401, json: { ok: false, error_code: 401, description: 'Unauthorized' } });
      const ok = (result: unknown) => ({ ok: true, result });
      if (p.endsWith('/getMe')) return ok({ id: 7, is_bot: true, username: 'helper_bot' });
      if (p.endsWith('/getUpdates')) {
        const pending = () => queue.filter((u) => u.update_id >= body.offset);
        if (!pending().length && body.timeout) await new Promise<void>((resolve) => { release = resolve; setTimeout(resolve, 200).unref(); });
        return ok(pending());
      }
      if (p.endsWith('/sendMessage')) return ok({ message_id: sent++ });
      return ok(true);
    });
  });
  const bot = (options: any = {}) => keep(new Bot('telegram', {
    token: 'TG-TOKEN', apiUrl: api.url, agent: makeAgent(), pairingStore: pairingStore(), unknownUserPolicy: 'allow', ...options,
  }));
  const answers = () => api.to('/sendMessage').map((c) => [c.body.chat_id, c.body.text]);

  it('answers by long polling, and each chat has its own conversation', async () => {
    const telegram = bot();
    await telegram.start();
    push({ ...from(1), text: 'I am Ann' }, { ...from(2), text: 'I am Bob' });
    await api.waitFor('/sendMessage', 2);
    push({ ...from(1), text: 'who am I' });
    await api.waitFor('/sendMessage', 3);
    expect(answers().slice(0, 2).sort()).toEqual([['1', 'heard: I am Ann'], ['2', 'heard: I am Bob']]);
    expect(answers()[2]).toEqual(['1', 'heard: I am Ann | who am I']);
    expect(api.to('/sendChatAction').length).toBeGreaterThan(0);

    await telegram.stop();
    // What was read is confirmed, so the next start does not answer it again.
    expect(api.to('/getUpdates').at(-1)!.body).toMatchObject({ offset: 4, timeout: 0 });
    expect(api.to('/getUpdates')[0].body.allowed_updates).toEqual(['message', 'callback_query']);
  });

  it('stays quiet in a group until it is named, and removes the mention', async () => {
    await bot().start();
    const group = { id: -5, type: 'supergroup' };
    push({ ...from(1, group), text: 'hello all' }, { ...from(1, group), text: '@helper_bot hi' });
    await api.waitFor('/sendMessage');
    push({ ...from(1, group), text: 'yes', reply_to_message: { from: { id: 7 } } });
    await api.waitFor('/sendMessage', 2);
    expect(answers()).toEqual([['-5', 'heard: hi'], ['-5', 'heard: hi | yes']]);
    expect(api.to('/sendMessage')[0].body.reply_parameters.message_id).toBe(2);
  });

  it('lets nobody in by default, and says so', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    await bot({ unknownUserPolicy: undefined }).start();
    push({ ...from(1), text: 'hi' });
    await until(() => warn.mock.calls.flat().join(' ').includes('user 1 in chat 1'), 'the warning');
    expect(warn.mock.calls.flat().join(' ')).toContain('nobody may write to it yet');
    expect(model.requests).toHaveLength(0);
    expect(answers()).toEqual([]);
    warn.mockRestore();
  });

  it('pairs an unknown user once the owner approves', async () => {
    await bot({ unknownUserPolicy: 'pair', ownerUserId: '9' }).start();
    push({ ...from(1), text: 'let me in' });
    await api.waitFor('/sendMessage', 2);
    const [toOwner, toUser] = answers();
    expect(toOwner[0]).toBe('9');
    expect(toUser).toEqual(['1', 'Your request has been sent to the owner for approval.']);
    const code = /approve (\w{8})/.exec(toOwner[1])![1];

    push({ ...from(1), text: `/approve ${code}` }); // Not the owner.
    await until(() => answers().length === 3 || api.to('/sendMessage').length === 3);
    expect(pairingStore().isPaired('1', 'telegram')).toBe(false);

    push({ ...from(9), text: `/approve ${code}` });
    await api.waitFor('/sendMessage', 5);
    push({ ...from(1), text: 'thanks' });
    await api.waitFor('/sendMessage', 6);
    expect(answers()[5]).toEqual(['1', 'heard: thanks']);
    expect(JSON.stringify(pairingStore().listPaired())).toContain('"channelId":"1"');
    expect(fs.readFileSync(path.join(dir, 'pairing.json'), 'utf8')).not.toContain(code);
  });

  it('runs commands, forgets on /new and cancels on /stop', async () => {
    const telegram = bot();
    telegram.registerCommand('ping', (_message, args) => `pong ${args}`, 'Check the bot');
    await telegram.start();
    push({ ...from(1), text: 'one' });
    await api.waitFor('/sendMessage', 1);
    push({ ...from(1), text: '/ping now' });
    await api.waitFor('/sendMessage', 2);
    push({ ...from(1), text: '/new' });
    await api.waitFor('/sendMessage', 3);
    push({ ...from(1), text: 'two' });
    await api.waitFor('/sendMessage', 4);
    expect(answers().map((a) => a[1])).toEqual(['heard: one', 'pong now', 'Started a new conversation.', 'heard: two']);
    expect(api.to('/setMyCommands')[0].body.commands).toContainEqual({ command: 'ping', description: 'Check the bot' });

    model.setScript([{ hang: true }]);
    push({ ...from(1), text: 'slow' });
    await model.waitForRequests(3);
    push({ ...from(1), text: '/stop' });
    await model.waitForAborts(1);
    await api.waitFor('/sendMessage', 5);
    expect(answers()[4][1]).toBe('Current task cancelled.');
  });

  it('cancels a team on /stop', async () => {
    await bot({ agent: new AgentTeam({ agents: [makeAgent()], verbose: false }) as any }).start();
    model.setScript([{ hang: true }]);
    push({ ...from(1), text: 'slow' });
    await model.waitForRequests(1);
    push({ ...from(1), text: '/stop' });
    await model.waitForAborts(1);
    await api.waitFor('/sendMessage', 1);
    expect(answers().map((a) => a[1])).toEqual(['Current task cancelled.']);
  });

  it('with autoApproveTools: false, an agent that got a tool later does not answer', async () => {
    const errors = jest.spyOn(console, 'error').mockImplementation(() => undefined);
    const plain = makeAgent();
    await bot({ agent: plain, autoApproveTools: false }).start();
    push({ ...from(1), text: 'hi' });
    await api.waitFor('/sendMessage', 1);
    plain.registerToolFunction('clock', () => 'noon');
    push({ ...from(1), text: 'time' });
    await api.waitFor('/sendMessage', 2);
    expect(answers().map((a) => a[1])).toEqual(['heard: hi', 'Sorry, something went wrong. Please try again.']);
    expect(errors.mock.calls.flat().join(' ')).toContain('autoApproveTools: false needs an agent that asks');
    expect(model.requests).toHaveLength(1);
    errors.mockRestore();
  });

  it('with autoApproveTools: false, the approval of the agent decides about each call', async () => {
    const ran: string[] = [];
    const clock = { name: 'clock', description: 'The time', parameters: { type: 'object', properties: {} }, execute: async () => (ran.push('clock'), 'noon') };
    let answer = false;
    const approval = new ApprovalManager();
    approval.onApprovalRequest(async () => answer);
    await bot({ agent: new Agent({ llm: 'openai/gpt-6-luna', baseURL: model.url, apiKey: 'dummy', verbose: false, tools: [clock], approval }), autoApproveTools: false }).start();
    for (const [i, expected] of [[], ['clock']].entries()) {
      answer = i === 1;
      model.setScript([{ tools: [{ name: 'clock', args: {} }] }, { text: 'done' }]);
      push({ ...from(1), text: 'time' });
      await api.waitFor('/sendMessage', 1 + i);
      expect(ran).toEqual(expected);
    }
  });

  it('sends markdown as HTML, and splits a long answer', async () => {
    model.setScript([{ text: `**bold** <b> \`a<b\`\n\n${'x'.repeat(5000)}` }]);
    await bot().start();
    push({ ...from(1), text: 'hi' });
    const sent = await api.waitFor('/sendMessage', 3);
    expect(sent[0].body).toMatchObject({ parse_mode: 'HTML', text: '<b>bold</b> &lt;b&gt; <code>a&lt;b</code>' });
    expect(sent.slice(1).map((c) => c.body.text.length)).toEqual([4096, 904]);
  });

  it('refuses a wrong token at start, without showing it', async () => {
    const error = await bot({ token: 'WRONG' }).start().catch((e: Error) => e) as Error;
    expect(error.message).toContain('Unauthorized');
    expect(error.message).not.toContain('WRONG');
    expect(JSON.stringify(bot())).not.toContain('TG-TOKEN');
  });

  it('serves a webhook, and refuses a request without the secret', async () => {
    const telegram = bot({ mode: 'webhook', webhookUrl: 'https://bot.example/webhook', webhookPort: 0 });
    await telegram.start();
    const { url, secret_token: secret, allowed_updates: updates } = api.to('/setWebhook')[0].body;
    expect(updates).toEqual(['message', 'callback_query']);
    expect(url).toBe('https://bot.example/webhook');
    const post = (headers: Record<string, string>) => fetch(`http://127.0.0.1:${telegram.port}/webhook`, {
      method: 'POST', headers, body: JSON.stringify({ update_id: 1, message: { message_id: 1, ...from(1), text: 'hi' } }),
    });
    expect((await post({})).status).toBe(401);
    expect((await post({ 'x-telegram-bot-api-secret-token': secret })).status).toBe(200);
    expect((await post({ 'x-telegram-bot-api-secret-token': secret })).status).toBe(200); // Delivered twice.
    await api.waitFor('/sendMessage');
    await (await telegram.adapter()).idle();
    expect(answers()).toEqual([['1', 'heard: hi']]);
  });
});

describe('Discord', () => {
  const start = async (options: any = {}, onIdentify?: (connection: any) => void) => {
    ws = await startMinimalWsServer({
      onConnection: (c) => {
        c.send({ op: 10, d: { heartbeat_interval: options.heartbeat ?? 40_000 } });
        void until(() => c.received.some((m) => m.op === 2 || m.op === 6)).then(() => {
          const hello = c.received.find((m) => m.op === 2 || m.op === 6);
          if (onIdentify) return onIdentify(c);
          c.send(hello.op === 2
            ? { op: 0, s: 1, t: 'READY', d: { session_id: 'S1', resume_gateway_url: ws!.url } }
            : { op: 0, s: 9, t: 'RESUMED', d: {} });
        }, () => undefined);
      },
    });
    let failures = options.rateLimit ?? 0;
    api = await startPlatformApi(({ method, path: p }) => {
      if (p === '/users/@me') return { id: '777', username: 'helper' };
      if (p === '/gateway/bot') return { url: ws!.url };
      if (p === '/users/@me/channels') return { id: 'dm-owner' };
      if (method === 'POST' && p.endsWith('/messages') && failures-- > 0) return reply({ status: 429, json: { message: 'slow down', retry_after: 0.01 } });
      return { id: 'm1' };
    });
    const bot = keep(new Bot('discord', {
      token: 'DC-TOKEN', apiUrl: api.url, agent: makeAgent(), pairingStore: pairingStore(), unknownUserPolicy: 'allow', ...options,
    }));
    return bot;
  };
  let sequence = 2;
  const say = (content: string, extra: any = {}) => ws!.connections.at(-1)!.send({
    op: 0, s: ++sequence, t: 'MESSAGE_CREATE',
    d: { id: `d${sequence}`, type: 0, channel_id: 'c1', author: { id: '5', username: 'ann' }, mentions: [], content, ...extra },
  });

  it('identifies, answers a mention and a direct message, and waits when it is told to', async () => {
    const bot = await start({ rateLimit: 1 });
    await bot.start();
    expect(ws!.connections[0].url).toContain('v=10&encoding=json');
    expect(ws!.connections[0].received[0]).toMatchObject({ op: 2, d: { token: 'DC-TOKEN', intents: 512 + 4096 + 32768 } });
    say('chatter', { guild_id: 'g' });
    say('from a bot', { author: { id: '6', bot: true } });
    say('<@777> hello', { guild_id: 'g', mentions: [{ id: '777' }] });
    say('direct', { channel_id: 'dm' });
    await api.waitFor('/channels/c1/messages', 1);
    await api.waitFor('/channels/dm/messages', 1);
    await until(() => api.calls.filter((c) => c.path.endsWith('/messages')).length === 3, 'the retry');
    const bodies = api.calls.filter((c) => c.path.endsWith('/messages')).map((c) => c.body.content);
    expect([...new Set(bodies)].sort()).toEqual(['heard: direct', 'heard: hello']);
    expect(api.to('/messages')[0].body.allowed_mentions.parse).toEqual([]);
    expect(api.to('/messages')[0].headers.authorization).toBe('Bot DC-TOKEN');
  });

  it('continues the session after a dropped connection', async () => {
    const bot = await start();
    await bot.start();
    ws!.connections[0].send({ op: 0, s: 8, t: 'TYPING_START', d: {} });
    ws!.connections[0].send({ op: 7, d: null });
    await until(() => ws!.connections[1]?.received.length, 'a second connection');
    expect(ws!.connections[1].received[0]).toMatchObject({ op: 6, d: { session_id: 'S1', seq: 8 } });
    say('back', { channel_id: 'dm' });
    expect((await api.waitFor('/channels/dm/messages'))[0].body.content).toBe('heard: back');
  });

  it('connects again when heartbeats are not answered', async () => {
    const bot = await start({ heartbeat: 30 });
    await bot.start();
    await until(() => ws!.connections.length > 1, 'a second connection');
    expect(ws!.connections[0].received.some((m) => m.op === 1)).toBe(true);
  });

  it('says which setting is missing when Discord refuses the intents', async () => {
    const bot = await start({}, (connection) => connection.close(4014));
    await expect(bot.start()).rejects.toThrow('"Message Content" intent is off');
  });

  it('asks the owner in a direct message', async () => {
    const bot = await start({ unknownUserPolicy: 'pair', ownerUserId: '99' });
    await bot.start();
    say('hi', { channel_id: 'dm' });
    const [request] = await api.waitFor('/channels/dm-owner/messages');
    expect(request.body.content).toMatch(/^ann \(5\) wants to use this bot\. Reply \/approve \w{8}/);
    expect(api.to('/users/@me/channels')[0].body).toEqual({ recipient_id: '99' });
  });
});

describe('WhatsApp', () => {
  const options = () => ({
    token: 'WA-TOKEN', phoneNumberId: '100', appSecret: 'shh', verifyToken: 'verify-me', apiUrl: `${api.url}/v27.0`,
    agent: makeAgent(), pairingStore: pairingStore(), webhookPort: 0,
  });
  const event = (id: string, from: string, text: string, number = '100') => JSON.stringify({
    object: 'whatsapp_business_account',
    entry: [{ changes: [{ field: 'messages', value: {
      metadata: { phone_number_id: number }, contacts: [{ wa_id: from, profile: { name: 'Zoë' } }],
      messages: [{ id, from, type: 'text', text: { body: text } }],
    } }] }],
  });
  const sign = (body: string) => ({ 'x-hub-signature-256': `sha256=${createHmac('sha256', 'shh').update(body).digest('hex')}` });
  beforeEach(async () => {
    api = await startPlatformApi(({ path: p }) => (p.includes('/messages') ? { messages: [{ id: 'out' }] } : { display_phone_number: '+1 555', verified_name: 'Shop' }));
  });
  const sent = () => api.to('/100/messages').filter((c) => c.body.type === 'text').map((c) => [c.body.to, c.body.text.body]);

  it('answers a signed webhook once, and refuses any other', async () => {
    const bot = keep(new Bot('whatsapp', options()));
    await bot.start();
    const url = `http://127.0.0.1:${bot.port}/webhook`;
    const challenge = (token: string) => fetch(`${url}?hub.mode=subscribe&hub.verify_token=${token}&hub.challenge=4711`);
    expect(await (await challenge('verify-me')).text()).toBe('4711');
    expect((await challenge('wrong')).status).toBe(403);

    const body = event('w1', '447700900123', 'hello');
    const post = (text: string, headers: any = {}) => fetch(url, { method: 'POST', body: text, headers }).then((r) => r.status);
    expect(await post(body)).toBe(401);
    expect(await post(body.replace('hello', 'other'), sign(body))).toBe(401);
    expect(await post(body, sign(body))).toBe(200);
    expect(await post(body, sign(body))).toBe(200);
    const elsewhere = event('w2', '447700900123', 'not mine', '200');
    expect(await post(elsewhere, sign(elsewhere))).toBe(200);
    await (await bot.adapter()).idle();
    expect(sent()).toEqual([['447700900123', 'heard: hello']]);
    expect(api.to('/100/messages').find((c) => c.body.typing_indicator)!.body).toMatchObject({ status: 'read', message_id: 'w1' });
  });

  it('works as a route of your own app, and compares numbers by their digits', async () => {
    const bot = keep(new Bot('whatsapp', { ...options(), allowedUsers: ['+44 7700 900-123'] }));
    const waiting: Array<Promise<unknown>> = [];
    for (const [id, from] of [['a', '447700900123'], ['b', '15550001']]) {
      const body = event(id, from, 'hi');
      const response = await bot.webhook(new Request('https://shop.example/api/bot', { method: 'POST', body, headers: sign(body) }), { waitUntil: (p) => waiting.push(p) });
      expect(response.status).toBe(200);
    }
    await Promise.all(waiting);
    expect(sent()).toEqual([['447700900123', 'heard: hi']]);
  });

  it('names a missing setting', async () => {
    await expect(new Bot('whatsapp', { ...options(), appSecret: undefined }).start()).rejects.toThrow('WHATSAPP_APP_SECRET');
    await expect(new Bot('whatsapp', { ...options(), mode: 'web' }).start()).rejects.toThrow('not available in JavaScript');
    await expect(new Bot('whatsapp', { ...options(), webhookHost: '0.0.0.0', appSecret: '' }).start()).rejects.toThrow('WHATSAPP_APP_SECRET');
  });
});

describe('Slack', () => {
  const slackApi = () => startPlatformApi(({ path: p, headers }) => {
    if (p === '/apps.connections.open') return headers.authorization === 'Bearer xapp-1' ? { ok: true, url: ws!.url } : { ok: false, error: 'invalid_auth' };
    if (p === '/auth.test') return { ok: true, user_id: 'UBOT', user: 'helper' };
    if (p === '/chat.postMessage') return { ok: true, ts: '9.9', channel: 'C1' };
    return { ok: false, error: 'unknown_method' };
  });
  const make = (options: any = {}) => keep(new Bot('slack', {
    token: 'xoxb-1', apiUrl: api.url, agent: makeAgent(), pairingStore: pairingStore(), unknownUserPolicy: 'allow', ...options,
  }));
  const posted = () => api.to('/chat.postMessage').map((c) => c.body);

  it('confirms Socket Mode events, answers a mention once and keeps threads apart', async () => {
    ws = await startMinimalWsServer({ onConnection: (c) => c.send({ type: 'hello', num_connections: 1 }) });
    api = await slackApi();
    await make({ appToken: 'xapp-1' }).start();
    let n = 0;
    const send = (event: any) => ws!.connections.at(-1)!.send({ type: 'events_api', envelope_id: `e${++n}`, payload: { type: 'event_callback', event } });
    const mention = { user: 'U1', text: '<@UBOT> one &lt;3', channel: 'C1', ts: '1.1' };
    send({ type: 'message', channel_type: 'channel', ...mention });
    send({ type: 'app_mention', ...mention });
    send({ type: 'message', channel_type: 'channel', user: 'U1', text: 'chatter', channel: 'C1', ts: '1.2' });
    send({ type: 'message', channel_type: 'im', bot_id: 'B1', user: 'UBOT', text: 'me', channel: 'D1', ts: '1.3' });
    await api.waitFor('/chat.postMessage');
    send({ type: 'app_mention', user: 'U1', text: '<@UBOT> two', channel: 'C1', ts: '1.4', thread_ts: '1.0' });
    await api.waitFor('/chat.postMessage', 2);
    expect(posted()).toEqual([{ channel: 'C1', text: 'heard: one <3' }, { channel: 'C1', thread_ts: '1.0', text: 'heard: two' }]);
    expect(ws!.connections[0].received).toEqual(['e1', 'e2', 'e3', 'e4', 'e5'].map((envelope_id) => ({ envelope_id })));

    ws!.connections[0].send({ type: 'disconnect', reason: 'refresh_requested' });
    await until(() => ws!.connections.length === 2, 'a new connection');
  });

  it('checks the signature of the webhook and answers the address check', async () => {
    api = await slackApi();
    model.setScript([{ text: 'see <!channel>' }]);
    const bot = make({ signingSecret: 'sig', mode: 'webhook', webhookPort: 0 });
    await bot.start();
    const post = (body: string, secret = 'sig', at = Math.floor(Date.now() / 1000)) => fetch(`http://127.0.0.1:${bot.port}/webhook`, {
      method: 'POST', body,
      headers: { 'x-slack-request-timestamp': String(at), 'x-slack-signature': `v0=${createHmac('sha256', secret).update(`v0:${at}:${body}`).digest('hex')}` },
    });
    expect(await (await post('{"type":"url_verification","challenge":"abc"}')).text()).toBe('abc');
    const body = JSON.stringify({ type: 'event_callback', event: { type: 'message', channel_type: 'im', user: 'U1', text: 'hi', channel: 'D1', ts: '2.1' } });
    expect((await post(body, 'wrong')).status).toBe(401);
    expect((await post(body, 'sig', Math.floor(Date.now() / 1000) - 600)).status).toBe(401);
    expect((await post(body)).status).toBe(200);
    expect((await api.waitFor('/chat.postMessage'))[0].body.text).toBe('see &lt;!channel>');
  });

  it('says what is wrong when the app token is refused', async () => {
    api = await slackApi();
    await expect(make({ appToken: 'xapp-bad' }).start()).rejects.toThrow('invalid_auth');
  });
});

it('BotOS starts the bots that can start and names the one that cannot', async () => {
  api = await startPlatformApi(({ path: p }) => (p.includes('/messages') ? {} : { display_phone_number: '1' }));
  const good = new Bot('whatsapp', { token: 't', phoneNumberId: '1', appSecret: 's', apiUrl: api.url, webhookPort: 0 });
  const os = keep(new BotOS({ agent: makeAgent(), bots: [good, new Bot('discord', { mode: 'webhook' })] }));
  await expect(os.start()).rejects.toThrow(/1 of 2 bots did not start\. discord: Discord sends/);
  expect([os.isRunning, good.isRunning, good.hasAgent, os.listBots()]).toEqual([true, true, true, ['whatsapp', 'discord']]);
  expect(() => new Bot('myspace')).toThrow('Available: discord, slack, telegram, whatsapp');
});

describe('An address that no connection can be opened to', () => {

  it.each([
    ['slack', { token: 'xoxb-1', appToken: 'xapp-1' }],
    ['discord', { token: 'DC-TOKEN' }],
  ])('makes start() of the %s bot fail, instead of waiting for ever', async (platform, options) => {
    api = await startPlatformApi(({ path: p }) => (p === '/users/@me' ? { id: '777', username: 'helper' } : { ok: true, user_id: 'UBOT', url: 'no address' }));
    const bot = keep(new Bot(platform, { ...options, apiUrl: api.url, agent: makeAgent(), pairingStore: pairingStore() } as any));
    let waiting: ReturnType<typeof setTimeout> | undefined;
    const forEver = new Promise((_, reject) => { waiting = setTimeout(() => reject(new Error('still waiting')), 2000); });
    await expect(Promise.race([bot.start(), forEver])).rejects.toThrow(/URL/i);
    clearTimeout(waiting);
    await reportUnhandledRejections();
    expect(bot.isRunning).toBe(false);
  });
});
