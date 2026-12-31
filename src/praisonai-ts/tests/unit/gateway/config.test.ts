/** A `gateway.yaml` of the Python gateway, read and run here. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { gatewayFromConfig, readGatewayConfig } from '../../../src/gateway/config';
import type { WebSocketGateway } from '../../../src/gateway/server';
import { startPlatformApi, type PlatformApi } from '../../helpers/platform-api';
import { printed, runCli, runMain } from '../../helpers/run-cli';
import { until } from '../../helpers/wait';

const FIXTURES = path.join(__dirname, '../../fixtures/gateway');
const env = { ...process.env };
let folder: string;
const write = (name: string, text: string) => {
  const file = path.join(folder, name);
  fs.writeFileSync(file, text);
  return file;
};
const agents = { helper: { instructions: 'You help.', model: 'openai/gpt-6-luna' } };
const channel = async (settings: Record<string, unknown>, more: Record<string, unknown> = {}) => {
  const { channels, notes } = await readGatewayConfig({ agents, channels: { telegram: { token: '1:a', ...settings } }, ...more });
  return { bot: channels.telegram && await channels.telegram.adapter() as any, notes };
};

beforeEach(() => {
  folder = fs.mkdtempSync(path.join(os.tmpdir(), 'gateway-config-'));
  for (const name of Object.keys(process.env)) if (/^(TELEGRAM|DISCORD|SLACK|WHATSAPP|TG|GATEWAY|PRAISONAI_(HOME|BOT))_?/.test(name)) delete process.env[name];
  process.env.HOME = folder;
  process.env.PRAISONAI_HOME = folder;
});
afterEach(() => {
  jest.restoreAllMocks();
  process.env = { ...env };
  fs.rmSync(folder, { recursive: true, force: true });
});

describe('the example files of the Python gateway', () => {
  it('gateway.yaml', async () => {
    Object.assign(process.env, { TELEGRAM_BOT_TOKEN: '1:a', SLACK_BOT_TOKEN: 'xoxb', SLACK_APP_TOKEN: 'xapp', DISCORD_BOT_TOKEN: 'd' });
    const { options, channels, notes } = await readGatewayConfig(path.join(FIXTURES, 'gateway.yaml'));
    expect(options).toMatchObject({ host: '127.0.0.1', port: 8765 });
    expect(Object.keys(options.agents!)).toEqual(['personal', 'support']);
    expect(Object.keys(channels)).toEqual(['telegram', 'discord', 'slack']);
    const { options: telegram } = await channels.telegram.adapter() as any;
    expect([telegram.agent.name, telegram.routes.dm.name, telegram.routes.group.name]).toEqual(['Personal Assistant', 'Personal Assistant', 'Support Agent']);
    expect(notes).toEqual([
      ...['WHATSAPP_ACCESS_TOKEN', 'WHATSAPP_PHONE_NUMBER_ID', 'WHATSAPP_VERIFY_TOKEN'].map((name) => `The environment variable ${name} is not set, so it is empty.`),
      'channels.discord.routes.channel has no effect in JavaScript. A bot knows dm, group and default.',
      'channels.slack.allow_shell has no effect in JavaScript.',
      'channels.slack.auto_approve_shell has no effect in JavaScript.',
      'channels.slack.routes.channel has no effect in JavaScript. A bot knows dm, group and default.',
      'channels.whatsapp is left out: its token is empty.',
    ]);
  });

  it('several bots of one platform, with the blocks of older programs', async () => {
    Object.assign(process.env, { TELEGRAM_CFO_BOT_TOKEN: '1:a', TELEGRAM_OPS_BOT_TOKEN: '2:a', TELEGRAM_ALLOWED_USERS: '11, 22' });
    const { channels } = await readGatewayConfig(path.join(FIXTURES, 'multi-telegram-hermes-workforce.yaml'));
    expect(Object.entries(channels).map(([name, bot]) => [name, bot.platform])).toEqual([['telegram_cfo', 'telegram'], ['telegram_ops', 'telegram']]);
    expect((await channels.telegram_ops.adapter() as any).options).toMatchObject({ agent: { name: 'ops' }, allowedUsers: ['11', '22'], groupPolicy: 'mention_only' });
  });

  it('team-chat.yaml: limits are used, rooms and schedules are named', async () => {
    Object.assign(process.env, { TG_LEAD: '1:a', TELEGRAM_ALLOWED_USERS: '11' });
    const { options, notes } = await readGatewayConfig(path.join(FIXTURES, 'team-chat.yaml'));
    expect((options.agents as any).lead).toMatchObject({ maxExecutionTime: 120, _budget: { maxBudget: 0.5 } });
    expect(notes).toEqual(expect.arrayContaining([
      'rooms has no effect in JavaScript.', 'schedules has no effect in JavaScript.',
      "channels.lead.routes.group: there is no agent 'room:team', so 'lead' answers.",
    ]));
  });

  it('a file in layers, and one with a single agent', async () => {
    const layered = await readGatewayConfig(path.join(FIXTURES, 'layered/gateway.yaml'));
    expect(Object.keys(layered.options.agents!)).toEqual(['default']);
    expect(layered.notes).toEqual(['gateway.drain_timeout has no effect in JavaScript.', 'channels.local is left out: there is no local bot in JavaScript.']);
    expect(Object.keys((await readGatewayConfig(path.join(FIXTURES, 'agentmail-bot.yaml'))).options.agents!)).toEqual(['default']);
  });
});

describe('who may write', () => {
  const said = (userId: string) => ({ id: '1', chatId: userId, userId, text: 'hi', isGroup: false, mentioned: false });

  it('expands access groups, and keeps large ids exact', async () => {
    const { bot } = await channel({ allowed_users: ['group:staff', 5], blocklist: '7,8' }, { access_groups: { staff: ['group:ops', '1'], ops: 2 } });
    expect(['1', '2', '5', '7'].map((id) => bot.mayWrite(said(id)))).toEqual([true, true, true, false]);
    const file = write('ids.yaml', 'agents: {a: {instructions: hi}}\nchannels:\n  discord:\n    token: d\n    allowed_users: [123456789012345678]\n');
    expect((await (await readGatewayConfig(file)).channels.discord.adapter() as any).options.allowedUsers).toEqual(['123456789012345678']);
    await expect(channel({ allowed_users: 'group:none' })).rejects.toThrow("there is no access group 'none'");
    await expect(channel({ allowed_users: 'group:a' }, { access_groups: { a: 'group:b', b: 'group:a' } })).rejects.toThrow('a -> b -> a');
  });

  it('answers nobody when the list is empty because a variable is not set', async () => {
    const whatsapp = { platform: 'whatsapp', phone_number_id: 1, app_secret: 's', verify_token: 'v' };
    expect((await channel(whatsapp)).bot.mayWrite(said('44'))).toBe(true);
    const { bot, notes } = await channel({ ...whatsapp, allowed_users: '${NOT_SET_ANYWHERE}' });
    expect(bot.mayWrite(said('44'))).toBe(false);
    expect(notes).toContain('channels.telegram: allowed_users names nobody, so unknown users get no answer.');
    await expect(channel({ allowed_channels: ['${NOT_SET_ANYWHERE}'] })).rejects.toThrow(/allowed_channels is there but names nothing/);
  });
});

it('passes on where a bot asks before it runs a tool', async () => {
  const { bot, notes } = await channel(
    { auto_approve_tools: 'false', approval_channel: -100123, approval_users: 'group:staff' },
    { access_groups: { staff: [1, 2] }, agents: { helper: { tools: ['read_file'] } } },
  );
  expect(bot.config.autoApproveTools).toBe(false);
  expect(bot.options.approvals).toEqual({ chatId: '-100123', allowedApprovers: ['1', '2'] });
  expect(notes.join()).not.toMatch(/approv/);
});

it('does not start without what a setting protects', async () => {
  const load = (more: Record<string, unknown>) => readGatewayConfig({ agents, ...more });
  await expect(load({ gateway: { ssl_cert: 'a.pem' } })).rejects.toThrow(/ssl_cert is not supported/);
  await expect(load({ gateway: { auth_scopes: { '${NOT_SET_ANYWHERE}': ['read'] } } })).rejects.toThrow(/every token with scopes is empty/);
  await expect(load({ gateway: { auth_token: '${NOT_SET_ANYWHERE}' } })).rejects.toThrow(/auth_token is there but empty/);
  await expect(channel({ bindings: [{ agent: 'helper' }] })).rejects.toThrow(/bindings is not supported/);
  const tools = { agents: { helper: { tools: ['read_file'] } } };
  // Nobody may approve, or the platform has no buttons.
  await expect(channel({ auto_approve_tools: false }, tools)).rejects.toThrow(/auto_approve_tools: false: .*somebody who may approve/);
  await expect(channel({ platform: 'whatsapp', auto_approve_tools: false, owner_user_id: 1 }, tools)).rejects.toThrow(/auto_approve_tools: false: the whatsapp bot/);
  await expect(channel({ platform: 'whatsapp', approval_users: ['1'] }, tools)).rejects.toThrow(/approval_users and approval_channel: the whatsapp bot/);
  await expect(channel({ approval_channel: -100 }, tools)).rejects.toThrow(/somebody who may approve/);
  await expect(channel({ approval_users: '${NOT_SET_ANYWHERE}' }, tools)).rejects.toThrow(/approval_users is there but names nothing/);
  // The bot keeps the setting for an agent it gets later.
  expect((await channel({ auto_approve_tools: false })).bot.config.autoApproveTools).toBe(false);
  expect((await channel({})).bot.config.autoApproveTools).toBe(true);
  await expect(channel({ platform: 'telegrm' })).rejects.toThrow(/unknown platform 'telegrm'/);
  await expect(load({ channels: { slack: {} } })).rejects.toThrow(/has no token/);
  await expect(load({ agents: undefined })).rejects.toThrow(/no agents/);
});

it('reads both forms of tokens with scopes', async () => {
  process.env.OPS_TOKEN = 'ops';
  const scopes = async (gateway: Record<string, unknown>) => (await readGatewayConfig({ agents, gateway })).options.authScopes;
  expect(await scopes({ auth_scopes: { '${OPS_TOKEN}': ['read'], '${NOT_SET_ANYWHERE}': ['admin'] } })).toEqual({ ops: ['read'] });
  expect(await scopes({ auth: { tokens: [{ token: '${OPS_TOKEN}', scopes: ['write'], agents: ['helper'] }] } })).toEqual({ ops: { scopes: ['write'], agents: ['helper'] } });
});

it('names what it does not know, and finds tools', async () => {
  const clock = () => 'now';
  const { notes, options } = await readGatewayConfig({
    agents: { helper: { ...agents.helper, temprature: 1, web_search: true, tools: ['read_file', 'clock', 'nosuch'] } }, gateway: { drain_timeout: 5, max_connection: 3 },
  }, { tools: { clock } });
  expect(notes.map((note) => note.split(':')[0])).toEqual([
    'gateway.drain_timeout has no effect in JavaScript.',
    'gateway.max_connection has no effect in JavaScript. Did you mean max_connections?',
    'agents.helper.temprature has no effect in JavaScript. Did you mean temperature?',
    'agents.helper.web_search has no effect in JavaScript.',
    'agents.helper.tools',
  ]);
  expect(notes.at(-1)).toContain("'nosuch' was not found");
  expect((options.agents as any).helper.tools.map((tool: any) => tool.function.name)).toEqual(['read_file', 'clock']);
});

it('reads numbers as names, and says what cannot work', async () => {
  const load = (more: Record<string, unknown>) => readGatewayConfig({ agents: { 1: agents.helper }, ...more });
  const { options, notes } = await load({ hooks: [{ path: 'a', message: 'first' }, { path: '/a/', agent: 1, message: 5, session_key: 7 }] });
  expect(options.hooks![1]).toMatchObject({ agent: '1', message: '5', sessionKey: '7' });
  expect(notes).toEqual(['hooks./a/ is there more than once. Only the last one counts.']);
  await expect(load({ gateway: { port: 87650 } })).rejects.toThrow('The port must be a whole number from 0 to 65535, not 87650.');
});

it('keeps $include inside the folder, and out of circles', async () => {
  const inner = path.join(folder, 'conf');
  fs.mkdirSync(inner);
  write('outside.yaml', 'agents: {}');
  write('conf/up.yaml', '$include: ../outside.yaml');
  write('conf/a.yaml', '$include: [b.yaml]');
  write('conf/b.yaml', '$include: a.yaml');
  await expect(readGatewayConfig(path.join(inner, 'up.yaml'))).rejects.toThrow(/is outside of/);
  await expect(readGatewayConfig(path.join(inner, 'a.yaml'))).rejects.toThrow(/goes in a circle/);
  await expect(readGatewayConfig(path.join(inner, 'none.yaml'))).rejects.toThrow(/There is no file/);
});

it('does not show secrets when it is printed', async () => {
  process.env.HOOK_TOKEN = 'hook-secret';
  const config = await readGatewayConfig({ agents, gateway: { auth_token: 'gateway-secret' }, hooks: [{ path: 'a', auth: { source: 'env', id: 'HOOK_TOKEN' } }], channels: { telegram: { token: 'bot-secret' } } });
  expect(config.options.authToken).toBe('gateway-secret');
  expect(config.options.hooks![0].auth).toBe('hook-secret');
  expect(require('util').inspect(config, { depth: 9 }) + JSON.stringify(config)).not.toMatch(/-secret/);
});

describe('running', () => {
  let model: ModelServer;
  let api: PlatformApi;
  let gateway: WebSocketGateway | undefined;
  let updates: any[];
  const yaml = () => `
gateway: {host: 127.0.0.1, port: 0, auth_token: "\${GATEWAY_AUTH_TOKEN}"}
agents:
  first: {instructions: You are first., model: openai/gpt-6-luna, base_url: ${model.url}, api_key: dummy}
  second: {instructions: You are second., model: openai/gpt-6-luna, base_url: ${model.url}, api_key: dummy, temperature: 0.3}
channels:
  ours:
    platform: telegram
    token: "1:a"
    api_url: ${api.url}
    allowed_users: 9
    group_policy: respond_all
    routes: {default: first, group: second}
hooks:
  - {path: news, agent: second, auth: hook-token, message: "News: {{ payload.title }}", deliver_to: "ours:9", idempotency_key: "{id}"}
`;

  beforeEach(async () => {
    process.env.GATEWAY_AUTH_TOKEN = 'gateway-token';
    updates = [];
    model = await startModelServer((request) => ({ text: `${/You are (\w+)/.exec(JSON.stringify(request.messages))![1]} heard it` }));
    api = await startPlatformApi(async ({ path: p }) => {
      if (p.includes('getMe')) return { ok: true, result: { id: 1, username: 'ours_bot' } };
      if (!p.includes('getUpdates')) return { ok: true, result: { message_id: 5 } };
      const result = updates.splice(0);
      if (!result.length) await new Promise((resolve) => setTimeout(resolve, 20));
      return { ok: true, result };
    });
  });
  afterEach(async () => {
    await gateway?.stop();
    gateway = undefined;
    await model.close();
    await api.close();
  });

  it('answers people with the agent of their chat, and a hook with its own', async () => {
    gateway = await gatewayFromConfig(write('gateway.yaml', yaml()));
    await gateway.start();
    const from = { id: 9, first_name: 'Ann' };
    updates.push({ update_id: 1, message: { message_id: 1, from, chat: { id: 9, type: 'private' }, text: 'hi' } });
    await api.waitFor('sendMessage', 1);
    updates.push({ update_id: 2, message: { message_id: 2, from, chat: { id: -7, type: 'group' }, text: 'hi all' } });
    await api.waitFor('sendMessage', 2);
    const response = await fetch(`http://127.0.0.1:${gateway.port}/hooks/news`, { method: 'POST', headers: { authorization: 'Bearer hook-token' }, body: '{"id":1,"title":"rain"}' });
    expect(await response.json()).toMatchObject({ ok: true, agent: 'second', delivered: true });
    expect(api.to('sendMessage').map(({ body }) => [String(body.chat_id), body.text])).toEqual([['9', 'first heard it'], ['-7', 'second heard it'], ['9', 'second heard it']]);
    expect(model.requests[1].body).toMatchObject({ temperature: 0.3 });
    const metrics = await (await fetch(`http://127.0.0.1:${gateway.port}/metrics`, { headers: { authorization: 'Bearer gateway-token' } })).text();
    expect(metrics).toContain('messages_inbound_total{channel="ours"} 2');
  });

  it('praisonai-ts gateway doctor checks the file and the tokens', async () => {
    const file = write('gateway.yaml', yaml());
    const good = await runCli('gateway', 'doctor', '--config', file, '--json');
    expect(good.json).toEqual({
      success: true, file, agents: ['first', 'second'], channels: [{ name: 'ours', platform: 'telegram', ok: true, account: 'ours_bot' }], hooks: ['news'], problems: [], notes: [],
    });
    expect(good.code).toBe(0);
    expect(api.to('getUpdates')).toHaveLength(0);

    delete process.env.GATEWAY_AUTH_TOKEN;
    const open = write('open.yaml', yaml().replace('127.0.0.1', '0.0.0.0').replace(/, auth_token[^}]*}"/, '').replace(api.url, `${model.url}/none`));
    const bad = await runCli('gateway', 'doctor', '--config', open);
    expect(bad.code).toBe(1);
    expect(bad.out).toMatch(/✗ ours \(telegram\)/);
    expect(bad.out).toMatch(/refuses to bind non-loopback host/);
    expect((await runCli('gateway', 'doctor', '--config', write('no.yaml', 'channels: {}'))).err).toMatch(/no agents/);
    const empty = await runCli('gateway', 'doctor', '--json', '--config', write('empty.yaml', 'agents: { a: { instructions: x } }\nchannels: { telegram: { token: "${NO_SUCH_TOKEN}" } }'));
    expect(empty).toMatchObject({ code: 1, json: { success: false, channels: [], problems: expect.arrayContaining(['channels.telegram is left out: its token is empty.']) } });
    expect((await runCli('gateway', 'begin')).code).toBe(2);
  });

  it('praisonai-ts gateway start runs until it is stopped', async () => {
    write('bot.yaml', yaml()); // Found without --config, in PRAISONAI_HOME.
    const listeners = process.listenerCount('SIGTERM');
    const running = runCli('gateway', 'start', '--port', '0', '--json');
    await api.waitFor('getUpdates');
    await until(() => process.listenerCount('SIGTERM') > listeners);
    process.emit('SIGTERM');
    const { code, json } = await running;
    expect(code).toBe(0);
    expect(json).toMatchObject({ success: true, url: expect.stringMatching(/^http:\/\/127\.0\.0\.1:\d+$/), agents: ['first', 'second'], channels: { ours: true }, hooks: ['news'] });
    await expect(fetch(`${json.url}/health`)).rejects.toThrow();
  });

  it('praisonai-ts gateway start says why a bot did not start', async () => {
    const running = runMain('gateway', 'start', '--port', '0', '--config', write('gateway.yaml', yaml().replace(api.url, `${model.url}/none`)));
    await until(() => printed.includes('Press Ctrl+C'));
    process.emit('SIGTERM');
    const { out, err } = await running;
    expect(out).toContain('✗ ours did not start');
    expect(err).toMatch(/the ours bot did not start: Telegram getMe: \S/);
    expect(err).not.toContain('    at ');
  });
});
