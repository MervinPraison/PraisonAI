/** A running gateway takes a changed configuration: real sockets, a local model server and a local Telegram. */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { gatewayFromConfig, makeGateway, readGatewayConfig } from '../../../src/gateway/config';
import { GatewayClient } from '../../../src/gateway/client';
import { changedPaths, classifyReload } from '../../../src/gateway/reload';
import { WebSocketGateway } from '../../../src/gateway/server';
import { TelegramBot } from '../../../src/bots/telegram';
import { reply, startPlatformApi, type PlatformApi } from '../../helpers/platform-api';

const TOKENS = { a: '111:aaaaaaaaaaaaaaa', b: '222:bbbbbbbbbbbbbbb', bad: '999:refused-token-xyz' };
const env = { ...process.env };
const clients: GatewayClient[] = [];
let model: ModelServer;
let api: PlatformApi;
let gateway: WebSocketGateway;
/** Messages waiting at the platform, by token. */
let inbox: Record<string, any[]>;
/** How often a bot went online while another one read with the same token. */
let clashes: number;
let nextId: number;
/** Holds up the answer of the platform to `getMe`, when set. */
let getMe: Promise<unknown> | undefined;

const tokenOf = (path: string) => decodeURIComponent(/\/bot([^/]+)\//.exec(path)?.[1] ?? '');
const say = (token: string, text: string, user = 9) => {
  const id = nextId++;
  (inbox[token] ??= []).push({ update_id: id, message: { message_id: id, from: { id: user, first_name: 'Ann' }, chat: { id: user, type: 'private' }, text } });
};
const sent = () => api.to('sendMessage').map(({ path, body }) => [tokenOf(path), body.text]);
const until = async (done: () => unknown) => {
  for (const end = Date.now() + 5000; !done();) {
    if (Date.now() > end) throw new Error('timed out');
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
};

type Settings = Record<string, any>;
const agent = (word: string, more: Settings = {}) => ({ instructions: `You say ${word}.`, model: 'openai/gpt-6-luna', base_url: model.url, api_key: 'model-key-123456', ...more });
const telegram = (more: Settings = {}) => ({ platform: 'telegram', token: TOKENS.a, api_url: api.url, allowed_users: ['9'], routes: { default: 'helper' }, ...more });
const file = (more: Settings = {}) => ({ gateway: { port: 0 }, agents: { helper: agent('one'), other: agent('two') }, ...more });
const run = async (settings: Settings) => {
  gateway = await gatewayFromConfig(settings);
  await gateway.start();
};
const reload = (settings: Settings) => gateway.reload(() => readGatewayConfig(settings));
const connect = async (agentId = 'helper') => {
  const client = new GatewayClient({ url: gateway.url, agentId, maxReconnectAttempts: 0 } as any);
  clients.push(client);
  await client.connect();
  return client;
};

beforeEach(async () => {
  for (const name of Object.keys(process.env)) if (/^(TELEGRAM|GATEWAY)_/.test(name)) delete process.env[name];
  const box: typeof inbox = inbox = {};
  clashes = 0;
  nextId = 1;
  getMe = undefined;
  const online = new Set<string>();
  const { connect: goOnline, disconnect: goOffline } = TelegramBot.prototype;
  jest.spyOn(TelegramBot.prototype, 'connect').mockImplementation(async function (this: any) {
    if (online.has(this.token)) clashes++;
    online.add(this.token);
    return goOnline.call(this);
  });
  jest.spyOn(TelegramBot.prototype, 'disconnect').mockImplementation(async function (this: any) {
    await goOffline.call(this);
    online.delete(this.token);
  });
  model = await startModelServer((request) => {
    const all = JSON.stringify(request.messages);
    return { text: `${/You say (\w+)/.exec(all)![1]}: ${request.messages.filter((m) => m.role === 'user').map((m) => m.content).join(' and ')}` };
  });
  api = await startPlatformApi(async ({ path, body }) => {
    const token = tokenOf(path);
    if (token === TOKENS.bad) return reply({ status: 401, json: { ok: false, error_code: 401, description: `Unauthorized: ${token}` } });
    if (path.includes('getMe')) {
      await getMe;
      return { ok: true, result: { id: 1, username: 'test_bot' } };
    }
    if (!path.includes('getUpdates')) return { ok: true, result: { message_id: 5 } };
    // As at Telegram: an update is there until a later offset confirms it, so none is lost with a dropped request.
    const waiting = () => (box[token] ?? []).filter((update) => update.update_id >= body.offset);
    box[token] = waiting();
    if (!box[token].length) await new Promise((resolve) => setTimeout(resolve, 5));
    return { ok: true, result: waiting() };
  });
});
afterEach(async () => {
  clients.splice(0).forEach((client) => client.close());
  await gateway?.stop();
  await model.close();
  await api.close();
  process.env = { ...env };
  jest.restoreAllMocks();
});

it('names what differs, and what it needs', () => {
  expect(changedPaths({ a: { b: 1, c: [1, 2] }, d: 1 }, { a: { b: 2, c: [1, 2] }, e: { f: 1 } })).toEqual(['a.b', 'd', 'e']);
  expect(changedPaths({ a: [1, { b: 1 }], c: undefined }, { a: [1, { b: 2 }] })).toEqual(['a']);
  expect(changedPaths(Object.assign(Object.create(null), { a: { b: 1 } }), { a: { b: 1 } })).toEqual([]);
  // Python: praisonaiagents.gateway.config.classify_reload. Hooks need no restart here.
  expect(['agents.a.model', 'provider.model', 'guardrails', 'channels.x.token', 'hooks.x', 'channels', 'channels.', 'gateway.port', 'rooms', ''].map(classifyReload))
    .toEqual(['agents', 'agents', 'agents', 'channel', 'channel', 'full', 'full', 'full', 'full', 'full']);
});

it('uses a changed instruction, while the connection stays and the unchanged agent remembers', async () => {
  await run(file());
  expect(gateway.health().reload).toEqual({ watcher: 'disabled', last_result: 'never', last_at: null, changed_paths: [], error: null });
  const [helper, other] = [await connect('helper'), await connect('other')];
  expect(await Promise.all([helper.send('Ann'), other.send('Bob')])).toEqual(['one: Ann', 'two: Bob']);

  expect(await reload(file({ agents: { helper: agent('three'), other: agent('two') } }))).toMatchObject({ last_result: 'ok', changed_paths: ['agents.helper.instructions'], error: null });
  expect(await Promise.all([helper.send('again'), other.send('again')])).toEqual(['three: again', 'two: Bob and again']);
  expect([helper.isConnected, other.isConnected]).toEqual([true, true]);
  expect(gateway.health().reload).toMatchObject({ last_result: 'ok', last_at: expect.any(Number) });
  expect(await reload(file({ agents: { helper: agent('three'), other: agent('two') } }))).toMatchObject({ last_result: 'no_changes', changed_paths: [] });
});

it('answers every message of a client through ten reloads', async () => {
  await run(file());
  const client = await connect();
  for (let i = 0; i < 10; i++) {
    const answer = client.send(`q${i}`);
    const status = await reload(file({ agents: { helper: agent(`v${i}`), other: agent('two') } }));
    expect(status.last_result).toBe('ok');
    expect(await answer).toContain(`q${i}`);
    expect(await client.send('now')).toMatch(new RegExp(`^v${i}: `));
  }
  expect(await (await connect('other')).send('x')).toBe('two: x');
});

it('ends a running turn with the agent it began with, and gives the next message to the new one', async () => {
  let release = () => {};
  const held = new Promise<void>((resolve) => (release = resolve));
  model.setScript((request) => {
    const word = /You say (\w+)/.exec(JSON.stringify(request.messages))![1];
    return word === 'one' ? { text: 'old answer', waitFor: held } : { text: `${word} answers` };
  });
  await run(file());
  const client = await connect();
  const answers = [client.send('first'), client.send('second')];
  await model.waitForRequests(1);
  expect((await reload(file({ agents: { helper: agent('three') } }))).last_result).toBe('ok');
  release();
  expect(await Promise.all(answers)).toEqual(['old answer', 'three answers']);
});

it('takes agents in and out, and leaves alone what the program added itself', async () => {
  await run(file());
  gateway.registerAgent({ name: 'mine', chat: async () => 'by hand' });
  const client = await connect('other');
  const status = await reload(file({ agents: { fresh: agent('new'), helper: agent('one') } }));
  expect(status.changed_paths).toEqual(['agents.fresh', 'agents.other']);
  expect(gateway.listAgents()).toEqual(['fresh', 'helper', 'mine']);
  await expect(client.send('hi')).rejects.toThrow(/not available/);
  await expect(connect('other')).rejects.toMatchObject({ code: 'agent_not_found' });
  expect(await (await connect('fresh')).send('hi')).toBe('new: hi');
});

it('changes agents of a bot without a restart of the bot', async () => {
  await run(file({ channels: { tg: telegram({ routes: { default: 'other', dm: 'helper' } }) } }));
  say(TOKENS.a, 'hi');
  await until(() => sent().length === 1);
  const status = await reload(file({ agents: { helper: agent('three'), other: agent('two') }, channels: { tg: telegram({ routes: { default: 'other', dm: 'helper' } }) } }));
  expect(status.changed_paths).toEqual(['agents.helper.instructions']);
  say(TOKENS.a, 'hi');
  await until(() => sent().length === 2);
  expect((await reload(file({ agents: { helper: agent('three'), other: agent('two') }, channels: { tg: telegram({ routes: { default: 'other' } }) } }))).changed_paths).toEqual(['channels.tg.routes.dm']);
  say(TOKENS.a, 'hi');
  await until(() => sent().length === 3);
  expect(sent().map(([, text]) => text)).toEqual(['one: hi', 'three: hi', 'two: hi']);
  expect(api.to('getMe')).toHaveLength(1);
  expect(gateway.metrics.render()).toContain('messages_inbound_total{channel="tg"} 3');
});

it('adds, changes, renames and removes bots, never two at a time with one token', async () => {
  await run(file());
  expect((await reload(file({ channels: { tg: telegram() } }))).changed_paths).toEqual(['channels.tg']);
  say(TOKENS.a, 'hi');
  await until(() => sent().length === 1);
  expect((await reload(file({ channels: { tg: telegram({ allowed_users: ['9', '10'] }) } }))).changed_paths).toEqual(['channels.tg.allowed_users']);
  say(TOKENS.a, 'me too', 10);
  await until(() => sent().length === 2);
  expect((await reload(file({ channels: { renamed: telegram({ allowed_users: ['9', '10'] }) } }))).changed_paths).toEqual(['channels.renamed', 'channels.tg']);
  say(TOKENS.a, 'hi');
  await until(() => sent().length === 3);
  expect(gateway.health().channels).toEqual({ renamed: { running: true } });
  const metrics = (gateway as any).renderMetrics();
  expect(metrics).toContain('channel_running{channel="renamed"} 1');
  expect(metrics).not.toContain('channel_running{channel="tg"}');
  expect((await reload(file({ channels: { renamed: telegram({ enabled: false }) } }))).changed_paths).toEqual(['channels.renamed']);
  expect(gateway.health().channels).toEqual({});
  const polls = api.to('getUpdates').length;
  await new Promise((resolve) => setTimeout(resolve, 40));
  expect(api.to('getUpdates')).toHaveLength(polls);
  expect(clashes).toBe(0);
});

it('lets a bot that is replaced send the answer it was writing, unless who may write changed', async () => {
  const releases: Array<() => void> = [];
  model.setScript(() => ({ text: 'slow answer', waitFor: new Promise<void>((resolve) => releases.push(resolve)) }));
  await run(file({ channels: { tg: telegram() } }));
  say(TOKENS.a, 'hi');
  await model.waitForRequests(1);
  expect((await reload(file({ channels: { tg: telegram({ allow_silence: true }) } }))).last_result).toBe('ok');
  expect(gateway.health().channels).toEqual({ tg: { running: true } });
  // Somebody more may write: that stops nobody.
  expect((await reload(file({ channels: { tg: telegram({ allow_silence: true, allowed_users: ['9', '10'] }) } }))).last_result).toBe('ok');
  releases[0]();
  await until(() => sent().length === 1);

  say(TOKENS.a, 'again');
  await model.waitForRequests(2);
  expect((await reload(file({ channels: { tg: telegram({ allow_silence: true, blocklist: ['9'] }) } }))).last_result).toBe('ok');
  await model.waitForAborts(1);
  expect(sent()).toEqual([[TOKENS.a, 'slow answer']]);
});

it('keeps the bot from before when the platform refuses the new one, and says no token', async () => {
  await run(file({ channels: { tg: telegram() } }));
  await api.waitFor('getUpdates');
  const more = { fresh: telegram({ token: TOKENS.b }), wrong: telegram({ token: TOKENS.bad }) };
  const status = await reload(file({ agents: { helper: agent('three') }, channels: { tg: telegram({ token: TOKENS.bad }), ...more } }));
  expect(status).toMatchObject({ last_result: 'failed', changed_paths: ['agents.helper.instructions', 'agents.other', 'channels.fresh'] });
  expect(status.error).toMatch(/channels\.tg: the new bot was refused, so the one from before runs on: .*Unauthorized/);
  expect(status.error).toMatch(/channels\.wrong: the new bot was refused: /);
  for (const token of [...Object.values(TOKENS), 'refused-token-xyz']) expect(status.error).not.toContain(token);
  expect(gateway.health().channels).toEqual({ tg: { running: true }, fresh: { running: true } });
  say(TOKENS.a, 'hi');
  say(TOKENS.b, 'ho');
  await until(() => sent().length === 2);
  expect(sent().sort()).toEqual([[TOKENS.a, 'three: hi'], [TOKENS.b, 'three: ho']]);

  // The same file is tried again: what is not in use counts as a change.
  expect((await reload(file({ agents: { helper: agent('three') }, channels: { tg: telegram({ token: TOKENS.bad }), fresh: more.fresh } }))).last_result).toBe('failed');
  expect(await reload(file({ agents: { helper: agent('three') }, channels: { tg: telegram(), fresh: more.fresh } }))).toMatchObject({ last_result: 'no_changes', error: null });
});

it('starts the bot from before again when the new one passes the check and still does not start', async () => {
  await run(file({ channels: { tg: telegram() } }));
  await api.waitFor('getUpdates');
  const next = await readGatewayConfig(file({ channels: { tg: telegram({ allow_silence: true }) } }));
  (await next.channels.tg.adapter() as any).connect = async () => { throw new Error(`no route with ${TOKENS.a}`); };
  const status = await gateway.reload(next);
  expect(status.error).toBe('channels.tg: the new bot did not start, so the one from before runs again: no route with [REDACTED]');
  say(TOKENS.a, 'hi');
  await until(() => sent().length === 1);
  expect(gateway.metrics.render()).toContain('messages_inbound_total{channel="tg"} 1');
  expect(clashes).toBe(0);
});

it('changes nothing for a configuration that cannot be used', async () => {
  await run(file({ channels: { tg: telegram() } }));
  const client = await connect();
  const changed = { helper: agent('three') };
  for (const [settings, reason] of [
    [{ agents: {} }, /no agents/],
    [file({ agents: changed, channels: { tg: { platform: 'telegram' } } }), /has no token/],
    [file({ agents: changed, channels: { tg: telegram({ token: '${NOT_SET_ANYWHERE}' }) } }), /its token is empty/],
    [file({ agents: changed, hooks: [{ path: 'x', action: 'dance' }] }), /action must be/],
    [file({ agents: changed, gateway: { ssl_cert: 'x' } }), /ssl_cert is not supported/],
  ] as Array<[Settings, RegExp]>) {
    expect(await reload(settings)).toMatchObject({ last_result: 'failed', changed_paths: [], error: expect.stringMatching(reason) });
  }
  expect(await gateway.reload({} as any)).toMatchObject({ last_result: 'failed', error: expect.stringContaining('readGatewayConfig') });
  expect(await client.send('hi')).toBe('one: hi');
  expect(gateway.health()).toMatchObject({ agents: 2, channels: { tg: { running: true } } });
  expect(gateway.listHooks()).toEqual([]);
});

it('swaps hooks, also for a new secret', async () => {
  const hook = (more: Settings = {}) => ({ path: '/news/', agent: 'helper', auth: 'hook-token-1', message: 'News', ...more });
  const post = async (path: string, token: string) => (await fetch(`http://127.0.0.1:${gateway.port}/hooks/${path}`, { method: 'POST', headers: { authorization: `Bearer ${token}` }, body: `{"n":${nextId++}}` })).status;
  await run(file({ hooks: [hook()] }));
  expect(await post('news', 'hook-token-1')).toBe(200);
  expect((await reload(file({ hooks: [hook({ auth: 'hook-token-2' }), hook({ path: 'more' })] }))).changed_paths).toEqual(['hooks.more', 'hooks.news.auth']);
  expect([await post('news', 'hook-token-1'), await post('news', 'hook-token-2'), await post('more', 'hook-token-1')]).toEqual([401, 200, 200]);
  expect((await reload(file({ hooks: [hook({ auth: 'hook-token-2' })] }))).changed_paths).toEqual(['hooks.more']);
  expect(gateway.listHooks()).toEqual(['news']);
});

it('names the settings that need a restart, without a value, and applies the rest', async () => {
  await run(file({ gateway: { port: 0, auth_scopes: { 'ops-token-1': ['admin'] } } }));
  const status = await reload(file({ gateway: { port: 7777, auth_token: 'shared-token-9', auth_scopes: { 'ops-token-2': ['admin'] } }, agents: { helper: agent('three') } }));
  expect(status).toMatchObject({
    last_result: 'failed', changed_paths: ['agents.helper.instructions', 'agents.other'],
    error: 'Restart the gateway to use the new gateway.auth_scopes, gateway.auth_token, gateway.port.',
  });
  // Without the times: one of them can hold 7777 by chance.
  const said = JSON.stringify([status, gateway.health()], (key, value) => (key === 'last_at' || key === 'uptime' ? undefined : value));
  expect(said).not.toMatch(/ops-token|shared-token|7777/);
});

it('sees what acts through another part: a secret file, an access group, the default model', async () => {
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'gateway-reload-'));
  const secret = path.join(folder, 'token');
  fs.writeFileSync(secret, TOKENS.a);
  const own = agent('one');
  const settings = (more: Settings = {}) => file({
    agents: { helper: { ...own, model: undefined }, other: agent('two') }, provider: { model: 'openai/gpt-6-luna' }, access_groups: { staff: ['9'], spare: ['1'] },
    channels: { tg: telegram({ token: { source: 'file', id: secret }, allowed_users: ['group:staff'] }), second: telegram({ token: TOKENS.b }) }, ...more,
  });
  try {
    await run(settings());
    fs.writeFileSync(secret, '333:ccccccccccccccc');
    expect((await reload(settings())).changed_paths).toEqual(['channels.tg.token']);
    expect((await reload(settings({ access_groups: { staff: ['9', '10'], spare: ['2'] } }))).changed_paths).toEqual(['channels.tg.allowed_users']);
    expect((await reload(settings({ access_groups: { staff: ['9', '10'] }, provider: { model: 'openai/gpt-6-nano' } }))).changed_paths).toEqual(['agents.helper.model']);
    expect(clashes).toBe(0);

    // A file that was saved in the middle of a token. The parser would quote the line.
    const yaml = path.join(folder, 'gateway.yaml');
    for (const text of [`agents:\n  helper:\n    model: x\n${TOKENS.b}`, `agents: x\n- ${TOKENS.b}`, `agents: x\ntoken: &bbbb`]) {
      fs.writeFileSync(yaml, text);
      const { error } = await gateway.reload(() => readGatewayConfig(yaml));
      expect(error).toMatch(/gateway\.yaml cannot be read: YAML parse error at line \d: \w/);
      expect(error).not.toContain('bbbb');
    }
  } finally {
    fs.rmSync(folder, { recursive: true, force: true });
  }
});

it('does one reload after the other', async () => {
  await run(file());
  let release = () => {};
  let began = false;
  const first = gateway.reload(async () => {
    began = true;
    await new Promise<void>((resolve) => (release = resolve));
    return readGatewayConfig(file({ agents: { helper: agent('three') } }));
  });
  const read: string[] = [];
  const second = gateway.reload(async () => { read.push('second'); return readGatewayConfig(file({ agents: { helper: agent('four') } })); });
  await until(() => began);
  await new Promise((resolve) => setTimeout(resolve, 20));
  expect(read).toEqual([]); // It reads the file when its turn comes, so the last one has what was saved last.
  release();
  expect((await first).changed_paths).toEqual(['agents.helper.instructions', 'agents.other']);
  expect((await second).changed_paths).toEqual(['agents.helper.instructions']);
  expect(await (await connect()).send('hi')).toBe('four: hi');
});

it('waits for a start that goes on, and leaves no bot online after a stop', async () => {
  gateway = await gatewayFromConfig(file({ channels: { tg: telegram() } }));
  const changed = await readGatewayConfig(file({ agents: { helper: agent('three') }, channels: { tg: telegram({ allow_silence: true }) } }));
  const starting = gateway.start();
  const status = gateway.reload(changed);
  await starting;
  expect(await status).toMatchObject({ last_result: 'ok' });
  expect(gateway.health().channels).toEqual({ tg: { running: true } });

  // Now a stop while the platform is asked about the new bot, which never answers.
  let release = () => {};
  getMe = new Promise<void>((resolve) => (release = resolve));
  const asked = api.to('getMe').length;
  const late = reload(file({ agents: { helper: agent('four') }, channels: { tg: telegram({ token: TOKENS.b }) } }));
  await api.waitFor('getMe', asked + 1);
  await gateway.stop();
  await late;
  release();
  const polls = api.to('getUpdates').length;
  await new Promise((resolve) => setTimeout(resolve, 40));
  expect(api.to('getUpdates')).toHaveLength(polls);
  expect(clashes).toBe(0);

  // The next start uses what was taken last. A reload before it starts nothing.
  getMe = undefined;
  expect((await reload(file({ agents: { helper: agent('five') }, channels: { tg: telegram({ token: TOKENS.b }) } }))).last_result).toBe('ok');
  expect(api.to('getUpdates')).toHaveLength(polls);
  await gateway.start();
  say(TOKENS.b, 'hi');
  await until(() => sent().length === 1);
  expect(sent()).toEqual([[TOKENS.b, 'five: hi']]);
});

it('stops a bot that was connecting when the gateway stopped', async () => {
  await run(file());
  let release = () => {};
  const next = await readGatewayConfig(file({ channels: { tg: telegram() } }));
  const adapter = await next.channels.tg.adapter() as any;
  const connectNow = adapter.connect.bind(adapter);
  let connecting = () => {};
  const began = new Promise<void>((resolve) => (connecting = resolve));
  adapter.connect = async () => {
    connecting();
    await new Promise<void>((resolve) => (release = resolve));
    return connectNow();
  };
  const status = gateway.reload(next);
  await began;
  await gateway.stop();
  await status;
  release();
  await api.waitFor('deleteWebhook');
  await new Promise((resolve) => setTimeout(resolve, 60));
  const polls = api.to('getUpdates').length;
  await new Promise((resolve) => setTimeout(resolve, 40));
  expect(api.to('getUpdates')).toHaveLength(polls);
  expect(adapter.isRunning).toBe(false);
});

it('stops the gateway while a removed bot is still disconnecting', async () => {
  const loaded = await readGatewayConfig(file({ channels: { tg: telegram() } }));
  gateway = makeGateway(loaded);
  await gateway.start();
  const bot = loaded.channels.tg;
  const adapter = await bot.adapter() as any;
  const disconnect = adapter.disconnect.bind(adapter);
  let begin = () => {};
  let release = () => {};
  const began = new Promise<void>((resolve) => (begin = resolve));
  const drain = new Promise<void>((resolve) => (release = resolve));
  let disconnected: Promise<void> | undefined;
  adapter.disconnect = () => {
    begin();
    return (disconnected = drain.then(disconnect));
  };
  const stoppingBot = jest.spyOn(bot, 'stop');

  const reloading = reload(file({ channels: {} }));
  await began;
  const stopping = gateway.stop();
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    const deadline = new Promise<boolean>((resolve) => (timer = setTimeout(() => resolve(false), 1000)));
    expect(await Promise.race([stopping.then(() => true), deadline])).toBe(true);
    expect(stoppingBot.mock.calls).toEqual([[{ answers: 'finish' }], []]);
    expect(gateway.health().channels).toEqual({});
    expect(await reloading).toMatchObject({ last_result: 'ok', changed_paths: ['channels.tg'] });
  } finally {
    clearTimeout(timer);
    release();
    await Promise.all([stopping, reloading, disconnected]);
  }
});

it('removes a channel by hand', async () => {
  await run(file({ channels: { tg: telegram() } }));
  expect(await gateway.removeChannel('tg')).toBe(true);
  expect(await gateway.removeChannel('tg')).toBe(false);
  expect(gateway.health().channels).toEqual({});
  // What the program took out stays out until its settings change.
  await reload(file({ agents: { helper: agent('three') }, channels: { tg: telegram() } }));
  expect(gateway.health().channels).toEqual({});
});

describe('auto_approve_tools: false', () => {
  const asking = (more: Settings = {}) => file({ channels: { tg: telegram({ auto_approve_tools: false, ...more }) } });
  const free = (more: Settings = {}): Settings => file({ agents: { helper: agent('three', { tools: ['read_file'] }), other: agent('two') }, channels: { tg: telegram(more) } });
  const setting = async () => (await (gateway as any).channels.get('tg').adapter()).config.autoApproveTools;

  it('comes and goes with a new bot, and the agent may have tools only without it', async () => {
    await run(asking());
    expect(await reload(free())).toMatchObject({ error: null, changed_paths: ['agents.helper.instructions', 'agents.helper.tools', 'channels.tg.auto_approve_tools'] });
    expect(await setting()).toBe(true);
    say(TOKENS.a, 'hi');
    await until(() => sent().length === 1);
    expect(sent()).toEqual([[TOKENS.a, 'three: hi']]);

    const both = free();
    both.channels.tg.auto_approve_tools = false;
    expect(await reload(both)).toMatchObject({ last_result: 'failed', changed_paths: [], error: expect.stringContaining('auto_approve_tools') });
    expect(await reload(asking())).toMatchObject({ error: null, changed_paths: expect.arrayContaining(['channels.tg.auto_approve_tools']) });
    expect(await setting()).toBe(false);
    // Written in another way it is the same setting.
    expect((await reload(asking({ auto_approve_tools: 'no' }))).last_result).toBe('no_changes');
  });

  it('keeps the bot and its agent when the bot without it is refused', async () => {
    await run(asking());
    const more = { fresh: telegram({ token: TOKENS.b }) };
    const next = free({ token: TOKENS.bad });
    const status = await reload({ ...next, channels: { ...next.channels, ...more } });
    expect(status.error).toMatch(/^channels\.tg: the new bot was refused, so the one from before runs on: [^.]*Unauthorized/);
    expect(status.changed_paths).toContain('channels.fresh');
    say(TOKENS.a, 'hi');
    say(TOKENS.b, 'ho');
    await until(() => sent().length === 2);
    expect(sent().sort()).toEqual([[TOKENS.a, 'one: hi'], [TOKENS.b, 'three: ho']]);
    expect(await reload(free())).toMatchObject({ error: null });
    say(TOKENS.a, 'hi');
    await until(() => sent().length === 3);
    expect(sent()[2]).toEqual([TOKENS.a, 'three: hi']);
  });
});

describe('who may write changes in a save whose bot cannot take over', () => {
  const both = { allowed_users: ['9', '10'] };

  it.each([
    ['another list', { allowed_users: ['9'] }],
    ['a block list', { ...both, blocklist: ['10'] }],
    ['a setting that no bot can have', { allowed_users: ['9'], group_policy: 'nonsense' }],
  ])('%s holds for the bot from before', async (_, access) => {
    await run(file({ channels: { tg: telegram(both) } }));
    const releases: Record<string, () => void> = {};
    model.setScript((request) => {
      const text = String(request.messages.at(-1)!.content);
      return { text: `to ${text}`, waitFor: new Promise<void>((resolve) => (releases[text] = resolve)) };
    });
    say(TOKENS.a, 'nine');
    say(TOKENS.a, 'ten', 10);
    await model.waitForRequests(2);
    const status = await reload(file({ channels: { tg: telegram({ ...access, token: TOKENS.bad }) } }));
    expect(status.error).toMatch(/channels\.tg: the new bot was refused, so the one from before runs on, for those whom both let in: /);
    await model.waitForAborts(1);
    releases.nine();
    await until(() => sent().length === 1);
    model.setScript(() => ({ text: 'answer' }));
    say(TOKENS.a, 'again', 10);
    say(TOKENS.a, 'again');
    await until(() => sent().length === 2);
    expect(api.to('sendMessage').map(({ body }) => String(body.chat_id))).toEqual(['9', '9']);

    // The file from before gives it back.
    expect(await reload(file({ channels: { tg: telegram(both) } }))).toMatchObject({ last_result: 'no_changes', error: null });
    say(TOKENS.a, 'back', 10);
    await until(() => sent().length === 3);
    expect(api.to('sendMessage')[2].body.chat_id).toEqual(expect.anything());
    expect(String(api.to('sendMessage')[2].body.chat_id)).toBe('10');
  });

  it('a person who may no longer approve cannot, also through a group', async () => {
    const asks = (more: Settings): Settings => ({
      ...file({ channels: { tg: telegram({ auto_approve_tools: false, ...more }) } }), access_groups: { bosses },
    });
    let bosses = ['9'];
    await run(asks({ approval_users: ['9', '10'] }));
    const approvals = await (await (gateway as any).channels.get('tg').adapter()).approvals();
    const may = () => ['9', '10'].map((id) => approvals.settings.mayStill(id));
    expect(may()).toEqual([true, true]);
    expect((await reload(asks({ approval_users: ['group:bosses'], token: TOKENS.bad }))).error).toContain('for those whom both let in');
    expect(may()).toEqual([true, false]);

    // Only the members of the group change.
    expect((await reload(asks({ approval_users: ['group:bosses'] }))).error).toBeNull();
    bosses = ['10'];
    expect((await reload(asks({ approval_users: ['group:bosses'] }))).changed_paths).toEqual(['channels.tg.approval_users']);
  });

  it('ends when a later file lets them in again, also when its bot is refused', async () => {
    await run(file({ channels: { tg: telegram(both) } }));
    await reload(file({ channels: { tg: telegram({ token: TOKENS.bad }) } }));
    expect((await reload(file({ channels: { tg: telegram({ ...both, token: TOKENS.bad }) } }))).last_result).toBe('failed');
    say(TOKENS.a, 'ten', 10);
    await until(() => sent().length === 1);
  });

  it('a channel and a hook that are taken out wait for no platform', async () => {
    const hooks = [{ path: 'news', agent: 'helper', secret: 's'.repeat(16) }];
    await run(file({ channels: { tg: telegram() }, hooks }));
    let release = () => {};
    getMe = new Promise<void>((resolve) => (release = resolve));
    const status = reload(file({ channels: { other: telegram({ token: TOKENS.b }) } }));
    await until(() => !('tg' in (gateway.health().channels as object)) && !gateway.listHooks().length);
    release();
    expect((await status).changed_paths).toEqual(['channels.other', 'channels.tg', 'hooks.news']);
  });

  it('holds while the platform is asked, and after a new bot that did not start', async () => {
    await run(file({ channels: { tg: telegram(both) } }));
    let release = () => {};
    getMe = new Promise<void>((resolve) => (release = resolve));
    const asked = api.to('getMe').length;
    const next = await readGatewayConfig(file({ channels: { tg: telegram() } }));
    (await next.channels.tg.adapter() as any).connect = async () => { throw new Error('no route'); };
    const status = gateway.reload(next);
    await api.waitFor('getMe', asked + 1);
    say(TOKENS.a, 'one', 10);
    say(TOKENS.a, 'two');
    await until(() => sent().length === 1);
    release();
    expect((await status).error).toBe('channels.tg: the new bot did not start, so the one from before runs again, for those whom both let in: no route');
    say(TOKENS.a, 'three', 10);
    say(TOKENS.a, 'four');
    await until(() => sent().length === 2);
    expect(api.to('sendMessage').map(({ body }) => String(body.chat_id))).toEqual(['9', '9']);
  });

  it('asks nobody to pair who is no longer let in', async () => {
    await run(file({ channels: { tg: telegram({ unknown_user_policy: 'pair' }) } }));
    await reload(file({ channels: { tg: telegram({ unknown_user_policy: 'deny', token: TOKENS.bad }) } }));
    say(TOKENS.a, 'hello?', 11);
    say(TOKENS.a, 'hi');
    await until(() => sent().length === 1);
    expect(sent()).toEqual([[TOKENS.a, 'one: hi']]);
  });
});

it('gives the bot from before the agents of the file, when the new one is refused', async () => {
  await run(file({ channels: { tg: telegram({ routes: { default: 'other', dm: 'helper' } }) } }));
  const status = await reload(file({ channels: { tg: telegram({ token: TOKENS.bad, routes: { default: 'other' } }) } }));
  expect(status).toMatchObject({ last_result: 'failed', changed_paths: ['channels.tg.routes.dm'] });
  say(TOKENS.a, 'hi');
  await until(() => sent().length === 1);
  expect(sent()).toEqual([[TOKENS.a, 'two: hi']]);
});

it('leaves a bot out of it whose agent got a tool by hand, and applies the rest', async () => {
  const asking = (id: string) => telegram({ auto_approve_tools: false, routes: { default: id } });
  await run(file({ channels: { tg: asking('helper') } }));
  const { toolFunctions } = (gateway as any).agents.get('other');
  toolFunctions.remove = () => 'gone';
  const next = file({ channels: { tg: asking('other'), fresh: { ...asking('helper'), token: TOKENS.b } } });
  expect(await reload(next)).toMatchObject({ changed_paths: ['channels.fresh'], error: expect.stringMatching(/^channels\.tg: autoApproveTools.*'remove'/) });
  say(TOKENS.a, 'hi');
  await until(() => sent().length === 1);
  expect(sent()).toEqual([[TOKENS.a, 'one: hi']]);
  delete toolFunctions.remove; // It is tried again.
  expect(await reload(next)).toMatchObject({ changed_paths: ['channels.tg.routes.default'], error: null });
});

it('takes a configuration again that it had before, while its bot writes the last answers', async () => {
  let release = () => {};
  model.setScript(() => ({ text: 'slow', waitFor: new Promise<void>((resolve) => (release = resolve)) }));
  const [day, night] = await Promise.all([telegram(), telegram({ blocklist: ['8'] })].map((tg) => readGatewayConfig(file({ channels: { tg } }))));
  gateway = await gatewayFromConfig(file());
  await gateway.start();
  await gateway.reload(day);
  say(TOKENS.a, 'hi');
  await model.waitForRequests(1);
  await Promise.all([gateway.reload(night), gateway.reload(day)]);
  await new Promise((resolve) => setTimeout(resolve, 40));
  release();
  expect(gateway.health().channels).toEqual({ tg: { running: true } });
  model.setScript(() => ({ text: 'fast' }));
  say(TOKENS.a, 'one more', 8); // Listed in neither.
  say(TOKENS.a, 'again');
  await until(() => sent().some(([, text]) => text === 'fast'));
  expect(clashes).toBe(0);
});

it('has one connection of a bot that is stopped and started again while the platform is slow', async () => {
  let release = () => {};
  getMe = new Promise<void>((resolve) => (release = resolve));
  gateway = await gatewayFromConfig(file({ channels: { tg: telegram() } }));
  const first = gateway.start();
  await api.waitFor('getMe');
  await gateway.stop();
  const second = gateway.start();
  release();
  await Promise.all([first, second]);
  expect(gateway.health()).toMatchObject({ status: 'healthy', channels: { tg: { running: true } } });
  expect(clashes).toBe(0);
  // Its first poll may still be on the way, and would be counted after the stop.
  await api.waitFor('getUpdates');
  await gateway.stop();
  const polls = api.to('getUpdates').length;
  await new Promise((resolve) => setTimeout(resolve, 60));
  expect(api.to('getUpdates')).toHaveLength(polls);
});
