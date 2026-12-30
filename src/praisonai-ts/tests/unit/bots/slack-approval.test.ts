/** Approvals in Slack, against a local server that speaks the Web API and Socket Mode. Nothing of the SDK is replaced. */
import { createHmac } from 'crypto';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { Bot, setApprovalBackend, SlackApproval } from '../../../src/index';
import { PairingStore } from '../../../src/bots/pairing';
import { approvalCases, deletingAgent, request, type ApprovalHarness, type AskedQuestion } from '../../helpers/approval-cases';
import { startMinimalWsServer, type MinimalWsServer } from '../../helpers/minimal-ws-server';
import { startPlatformApi, type PlatformApi } from '../../helpers/platform-api';

let api: PlatformApi;
let ws: MinimalWsServer;
let dir: string;
let sendFails: boolean;
const running: Bot[] = [];
let starting: Promise<unknown> | undefined;
const ENV = ['SLACK_BOT_TOKEN', 'SLACK_APP_TOKEN', 'SLACK_CHANNEL', 'SLACK_APPROVERS'];
const APPROVER = 'U9';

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
  let sent = 0;
  ws = await startMinimalWsServer({ onConnection: (c) => c.send({ type: 'hello', num_connections: 1 }) });
  api = await startPlatformApi(({ path: p }) => {
    if (p === '/apps.connections.open') return { ok: true, url: ws.url };
    if (p === '/auth.test') return { ok: true, user_id: 'UBOT', user: 'helper' };
    // A name or a user id is answered with the id of the channel.
    if (p === '/chat.postMessage') return sendFails ? { ok: false, error: 'not_in_channel' } : { ok: true, ts: `1.${++sent}`, channel: 'C1' };
    return { ok: true };
  });
});
afterEach(async () => {
  setApprovalBackend(null);
  await starting;
  starting = undefined;
  await Promise.all(running.splice(0).map((bot) => bot.stop()));
  await api.close();
  await ws.close();
  fs.rmSync(dir, { recursive: true, force: true });
});

const makeBot = (options: any = {}) => {
  const bot = new Bot('slack', { token: 'xoxb-1', apiUrl: api.url, pairingStore: new PairingStore({ storeDir: dir }), unknownUserPolicy: 'allow', ...options });
  running.push(bot);
  return bot;
};
const shown = (text: string) => text.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');
const asked = (): AskedQuestion[] => api.to('/chat.postMessage').filter((c) => c.body.blocks).map(({ body: { blocks: [section, actions] } }, i) => {
  expect(section).toMatchObject({ type: 'section', expand: true, text: { type: 'mrkdwn', verbatim: true } });
  expect(section.text.text.length).toBeLessThanOrEqual(3000);
  const find = (id: string) => actions.elements.find((e: any) => e.action_id === id)?.value;
  return { text: shown(section.text.text), approve: find('approve'), deny: find('deny'), messageId: `1.${i + 1}`, chatId: 'C1' };
});
let presses = 0;
/** As in the documentation of `block_actions`. */
const pressed = ({ chatId, messageId }: AskedQuestion, data: string | undefined, userId = APPROVER, more: any = {}) => ({
  type: 'block_actions', trigger_id: more.pressId ?? `t${++presses}`, user: { id: userId, username: 'ann', name: 'ann', team_id: 'T1' },
  container: { type: 'message', message_ts: more.messageId ?? messageId, channel_id: chatId, is_ephemeral: false },
  channel: { id: chatId, name: 'ops' }, message: { type: 'message', ts: more.messageId ?? messageId },
  actions: [{ type: 'button', action_id: data?.split(':')[0], block_id: 'b', value: data, action_ts: '2.1' }],
});
const common = {
  approver: APPROVER, stranger: 'U66',
  questions: (count = 1) => until(asked, (all) => all.length >= count),
  told: (count = 1) => until(() => api.to('/chat.postEphemeral').map((c) => {
    expect(c.body).toMatchObject({ channel: 'C1', user: expect.stringMatching(/^U/) });
    return c.body.text;
  }), (all) => all.length >= count),
  edits: (count = 1) => until(() => api.to('/chat.update').map((c) => {
    expect(c.body).toMatchObject({ channel: 'C1', ts: expect.stringMatching(/^1\./) });
    expect(c.body.blocks).toHaveLength(1);
    return shown(c.body.blocks[0].text.text);
  }), (all) => all.length >= count),
  failToSend: () => { sendFails = true; },
};
let envelopes = 0;
const press: ApprovalHarness['press'] = async (...args) => {
  const [socket] = (await until(() => ws.connections.filter((c) => !c.closed), (all) => all.length)).slice(-1);
  socket.send({ type: 'interactive', envelope_id: `e${++envelopes}`, accepts_response_payload: true, payload: pressed(...args) });
};

describe('with tokens of its own', () => {
  const backend = (options?: any) => new SlackApproval({ token: 'xoxb-1', appToken: 'xapp-1', channel: '#ops', allowedApprovers: [APPROVER], apiUrl: api.url, ...options });
  approvalCases((): ApprovalHarness => ({ ...common, press, backend }));

  it('is online only while a question is open, and confirms what it gets', async () => {
    const own = backend();
    for (const round of [1, 2]) {
      const decision = own.requestApproval(request());
      const question = (await common.questions(round))[round - 1];
      await press(question, question.approve);
      expect((await decision).approved).toBe(true);
      await until(() => ws.connections, (all) => all.length === round && all.every((c) => c.closed));
    }
    expect(ws.connections[0].received[0]).toEqual({ envelope_id: expect.stringMatching(/^e\d+$/) });
  });

  it('refuses when Slack does not take the app token', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    const refusing = await startPlatformApi(({ path: p }) => (p === '/apps.connections.open' ? { ok: false, error: 'invalid_auth' } : { ok: true, ts: '1.1', channel: 'C1' }));
    const decision = await backend({ apiUrl: refusing.url }).requestApproval(request());
    expect(decision).toMatchObject({ approved: false, reason: expect.stringContaining('invalid_auth') });
    await refusing.close();
    warn.mockRestore();
  });
});

describe('with the bot that runs already', () => {
  approvalCases((): ApprovalHarness => {
    const bot = makeBot({ appToken: 'xapp-1' });
    const started = starting = bot.start();
    return {
      ...common,
      press: async (...args) => { await started; await press(...args); },
      backend: (options) => new SlackApproval({ bot, channel: 'C1', allowedApprovers: [APPROVER], ...options }),
    };
  });
});

describe('with a bot that gets webhooks', () => {
  approvalCases((): ApprovalHarness => {
    const bot = makeBot({ signingSecret: 'sig', mode: 'webhook' });
    return {
      ...common,
      press: async (...args) => {
        const body = new URLSearchParams({ payload: JSON.stringify(pressed(...args)) }).toString();
        const send = (secret: string, at = Math.floor(Date.now() / 1000), sentBody = body) => bot.webhook(new Request('https://bot.example/hook', {
          method: 'POST', body: sentBody,
          headers: {
            'content-type': 'application/x-www-form-urlencoded', 'x-slack-request-timestamp': String(at),
            'x-slack-signature': `v0=${createHmac('sha256', secret).update(`v0:${at}:${body}`).digest('hex')}`,
          },
        }));
        expect((await send('wrong')).status).toBe(401);
        expect((await send('sig', Math.floor(Date.now() / 1000) - 600)).status).toBe(401);
        expect((await send('sig', undefined, body.replace('U', 'V'))).status).toBe(401);
        expect((await send('sig')).status).toBe(200);
      },
      backend: (options) => new SlackApproval({ bot, channel: 'C1', allowedApprovers: [APPROVER], ...options }),
    };
  });
});

it('needs a list for a channel; a direct message is answered by its user', () => {
  const make = (options: any) => () => new SlackApproval({ token: 'x', appToken: 'y', ...options });
  expect(make({ channel: 'C1' })).toThrow('SlackApproval needs allowedApprovers in a channel: every member could approve.');
  expect(make({ channel: 'D1' })).toThrow('needs allowedApprovers');
  expect(make({ channel: 'U1' })).not.toThrow();
  expect(make({})).toThrow('set SLACK_CHANNEL');
  expect(() => new SlackApproval({ channel: 'U1', token: 'x' })).toThrow('SlackApproval needs appToken or bot');
  process.env.SLACK_APPROVERS = '';
  expect(make({ channel: 'U1' })).toThrow('SLACK_APPROVERS is set but names nobody');
});

it('a bot asks in the thread the message came from', async () => {
  const { agent, ran } = deletingAgent();
  await makeBot({ agent, appToken: 'xapp-1', autoApproveTools: false, approvals: { allowedApprovers: [APPROVER] } }).start();
  ws.connections[0].send({ type: 'events_api', envelope_id: 'm', payload: { type: 'event_callback', event: { type: 'app_mention', user: 'U1', text: '<@UBOT> go', channel: 'C1', ts: '5.1', thread_ts: '5.0' } } });
  const [question] = await common.questions();
  expect(api.to('/chat.postMessage')[0].body).toMatchObject({ channel: 'C1', thread_ts: '5.0', text: expect.stringMatching(/delete_file[^]*HIGH[^]*\/tmp\/a/) });
  expect(ran).toEqual([]);
  await press(question, question.approve);
  await until(() => api.to('/chat.postMessage'), (all) => all.length === 2);
  expect(ran).toHaveLength(1);
});

it('nothing from a model ends the code it stands in, or is read by Slack', async () => {
  const { SlackQuestions } = await import('../../../src/bots/slack-approval');
  const shows = (part: any) => new SlackQuestions({} as any).render([part]);
  expect(shows({ block: '```` <!channel> &amp;' })).toBe('```\n\\u0060\\u0060\\u0060` &lt;!channel&gt; &amp;amp;\n```');
  expect(shows({ code: 'a` *b* <@U1>' })).toBe('`a\\u0060 *b* &lt;@U1&gt;`');
});
