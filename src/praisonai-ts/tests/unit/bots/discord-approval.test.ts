/** Approvals in Discord, against a local server that speaks the REST API and the Gateway. Nothing of the SDK is replaced. */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { Bot, DiscordApproval, setApprovalBackend } from '../../../src/index';
import { PairingStore } from '../../../src/bots/pairing';
import { approvalCases, deletingAgent, NOT_OPEN, request, type ApprovalHarness, type AskedQuestion } from '../../helpers/approval-cases';
import { startMinimalWsServer, type MinimalWsServer } from '../../helpers/minimal-ws-server';
import { reply, startPlatformApi, type PlatformApi } from '../../helpers/platform-api';

let api: PlatformApi;
let ws: MinimalWsServer;
let dir: string;
let sendFails: boolean;
let sequence: number;
const running: Bot[] = [];
let starting: Promise<unknown> | undefined;
const ENV = ['DISCORD_BOT_TOKEN', 'DISCORD_CHANNEL_ID', 'DISCORD_APPROVERS'];
const APPROVER = '99';

const until = async <T>(value: () => T, enough: (value: T) => unknown): Promise<T> => {
  for (const end = Date.now() + 5000; !enough(value());) {
    if (Date.now() > end) throw new Error(`timed out; calls: ${api.calls.map((c) => c.path).join(' ')}`);
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  return value();
};

beforeEach(async () => {
  for (const name of ENV) delete process.env[name];
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'approvals-'));
  sendFails = false;
  sequence = 1;
  pressed.clear();
  let sent = 0;
  ws = await startMinimalWsServer({
    onConnection: (c) => {
      c.send({ op: 10, d: { heartbeat_interval: 40_000 } });
      void until(() => c.received, (all) => all.some((m) => m.op === 2) || c.closed).then(() => {
        if (!c.closed) c.send({ op: 0, s: ++sequence, t: 'READY', d: { session_id: 'S', resume_gateway_url: ws.url } });
      }, () => undefined);
    },
  });
  api = await startPlatformApi(({ method, path: p }) => {
    if (p === '/users/@me') return { id: '777', username: 'helper' };
    if (p === '/gateway/bot') return { url: ws.url };
    if (p === '/users/@me/channels') return { id: 'dm' };
    if (method === 'POST' && p.endsWith('/messages')) return sendFails ? reply({ status: 403, json: { message: 'Missing Access', code: 50001 } }) : { id: `m${++sent}` };
    if (p.endsWith('/callback')) return reply({ status: 200, json: {} });
    return {};
  });
});
afterEach(async () => {
  setApprovalBackend(null);
  await starting;
  starting = undefined;
  // Discord shows "This interaction failed" for a press that is not confirmed.
  await until(callbacks, (all) => new Set(all.map((c) => c.path)).size === pressed.size);
  await new Promise((resolve) => setImmediate(resolve));
  await Promise.all(running.splice(0).map((bot) => bot.stop()));
  await api.close();
  await ws.close();
  fs.rmSync(dir, { recursive: true, force: true });
});

const makeBot = (options: any = {}) => {
  const bot = new Bot('discord', { token: 'D', apiUrl: api.url, pairingStore: new PairingStore({ storeDir: dir }), unknownUserPolicy: 'allow', ...options });
  running.push(bot);
  return bot;
};
const asked = (): AskedQuestion[] => api.calls.filter((c) => c.method === 'POST' && c.path.endsWith('/messages') && c.body.components).map(({ body, path: p }, i) => {
  expect(body).toMatchObject({ flags: 32768, allowed_mentions: { parse: [] } });
  expect([body.content, body.embeds]).toEqual([undefined, undefined]);
  const [text, row] = body.components;
  expect([text.type, row.type]).toEqual([10, 1]);
  expect(text.content.length).toBeLessThanOrEqual(4000);
  const find = (style: number) => row.components.find((b: any) => b.type === 2 && b.style === style)?.custom_id;
  return { text: text.content, approve: find(3), deny: find(4), messageId: `m${i + 1}`, chatId: p.split('/')[2] };
});
let presses = 0;
const pressed = new Set<string>();
const press: ApprovalHarness['press'] = async ({ chatId, messageId }, data, userId = APPROVER, more = {}) => {
  const [socket] = (await until(() => ws.connections.filter((c) => !c.closed && c.received.some((m) => m.op === 2)), (all) => all.length)).slice(-1);
  const id = more.pressId ?? `i${++presses}`;
  pressed.add(id);
  socket.send({ op: 0, s: ++sequence, t: 'INTERACTION_CREATE', d: {
    id, token: `tok-${id}`, type: 3, version: 1, application_id: '1', channel_id: chatId, guild_id: 'g',
    member: { user: { id: userId, username: `u${userId}` } }, message: { id: more.messageId ?? messageId, channel_id: chatId },
    data: { component_type: 2, custom_id: data },
  } });
};
const callbacks = () => api.to('/interactions/');
const common = {
  approver: APPROVER, stranger: '66', press,
  questions: (count = 1) => until(asked, (all) => all.length >= count),
  told: (count = 1) => until(() => callbacks().filter((c) => c.body.type === 4).map((c) => {
    expect(c.body.data.flags).toBe(64);
    return c.body.data.content;
  }), (all) => all.length >= count),
  edits: (count = 1) => until(() => api.calls.filter((c) => c.method === 'PATCH').map((c) => {
    expect(c.body.components).toHaveLength(1);
    return c.body.components[0].content;
  }), (all) => all.length >= count),
  failToSend: () => { sendFails = true; },
};

describe('with a token of its own', () => {
  const backend = (options?: any) => new DiscordApproval({ token: 'D', channelId: 'c1', allowedApprovers: [APPROVER], apiUrl: api.url, ...options });
  approvalCases((): ApprovalHarness => ({ ...common, backend }));

  it('is online only while a question is open, and confirms each press', async () => {
    const own = backend();
    for (const round of [1, 2]) {
      const decision = own.requestApproval(request());
      const question = (await common.questions(round))[round - 1];
      await press(question, question.approve, APPROVER, { pressId: `r${round}` });
      expect((await decision).approved).toBe(true);
      await until(() => ws.connections, (all) => all.length === round && all.every((c) => c.closed));
    }
    await until(callbacks, (all) => all.length === 2);
    expect(callbacks().map((c) => [c.method, c.path, c.body])).toEqual([1, 2].map((round) => ['POST', `/interactions/r${round}/tok-r${round}/callback`, { type: 6 }]));
  });
});

describe('with the bot that runs already', () => {
  approvalCases((): ApprovalHarness => {
    const bot = makeBot();
    const started = starting = bot.start();
    return {
      ...common,
      press: async (...args) => { await started; await press(...args); },
      backend: (options) => new DiscordApproval({ bot, channelId: 'c1', allowedApprovers: [APPROVER], ...options }),
    };
  });
});

it('always needs a list', () => {
  const make = (options: any) => () => new DiscordApproval({ token: 'x', ...options });
  expect(make({ channelId: '1' })).toThrow('DiscordApproval needs allowedApprovers: every member of the channel could approve.');
  expect(make({ allowedApprovers: ['1'] })).toThrow('set DISCORD_CHANNEL_ID');
  process.env.DISCORD_APPROVERS = '1,2';
  expect(make({ channelId: '1' })).not.toThrow();
});

it('a bot asks its owner in a direct message, and leaves slash commands alone', async () => {
  const { agent, ran } = deletingAgent();
  const bot = makeBot({ agent, autoApproveTools: false, ownerUserId: APPROVER });
  await bot.start();
  const [socket] = ws.connections;
  socket.send({ op: 0, s: ++sequence, t: 'INTERACTION_CREATE', d: { id: 'slash', token: 't', type: 2, data: { name: 'ask' }, user: { id: APPROVER } } });
  socket.send({ op: 0, s: ++sequence, t: 'MESSAGE_CREATE', d: { id: 'd1', type: 0, channel_id: 'private-5', author: { id: '5', username: 'ann' }, mentions: [], content: 'go' } });
  const [question] = await common.questions();
  expect(question.chatId).toBe('dm');
  expect(api.to('/users/@me/channels')[0].body).toEqual({ recipient_id: APPROVER });
  await press(question, question.deny);
  await until(() => api.calls.filter((c) => c.path === '/channels/private-5/messages'), (all) => all.length === 1);
  expect(ran).toEqual([]);
  await press(question, question.approve);
  expect(await common.told()).toEqual([NOT_OPEN]);
  expect(callbacks().some((c) => c.path.includes('slash'))).toBe(false);
});

it('nothing from a model ends the code it stands in', async () => {
  const { DiscordQuestions } = await import('../../../src/bots/discord-approval');
  const shows = (part: any) => new DiscordQuestions({} as any).render([part]);
  expect(shows({ block: '``` **a**' })).toBe('```\n\\u0060\\u0060` **a**\n```');
  expect(shows({ code: 'a` **b**' })).toBe('`a\\u0060 **b**`');
});
