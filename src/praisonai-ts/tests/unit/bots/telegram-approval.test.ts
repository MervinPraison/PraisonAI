/** Approvals in Telegram, against a local server that speaks the Bot API. Nothing of the SDK is replaced. */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { Agent, AgentTeam, ApprovalManager, Bot, getApprovalManager, handoff, setApprovalBackend, setApprovalManager, Task, TelegramApproval } from '../../../src/index';
import { approversOf } from '../../../src/bots/approvals';
import { BotConfig } from '../../../src/bots/config';
import { PairingStore } from '../../../src/bots/pairing';
import { TelegramBot } from '../../../src/bots/telegram';
import { mockModel, toolCall } from '../../../src/testing';
import { approvalCases, deletingAgent, NOT_AUTHORIZED, NOT_OPEN, request, type ApprovalHarness, type AskedQuestion } from '../../helpers/approval-cases';
import { reply, startPlatformApi, type PlatformApi } from '../../helpers/platform-api';

let api: PlatformApi;
let queue: any[];
let release: Set<() => void>;
let sendFails: any;
let updatesFail: any;
let dir: string;
const running: Bot[] = [];
let starting: Promise<unknown> | undefined;
const ENV = ['TELEGRAM_BOT_TOKEN', 'TELEGRAM_CHAT_ID', 'TELEGRAM_APPROVERS'];
const APPROVER = '9';

const push = (update: any) => {
  queue.push({ update_id: queue.length + 1, ...update });
  release.forEach((go) => go());
};
const say = (id: number, text: string, chat: any = { id, type: 'private' }) =>
  push({ message: { message_id: 1000 + queue.length, from: { id, username: `u${id}`, is_bot: false }, chat, text } });

beforeEach(async () => {
  for (const name of ENV) delete process.env[name];
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'approvals-'));
  queue = [];
  release = new Set();
  sendFails = updatesFail = undefined;
  let sent = 100;
  api = await startPlatformApi(async ({ path: p, body }) => {
    const ok = (result: unknown) => ({ ok: true, result });
    if (p.endsWith('/getMe')) return ok({ id: 7, is_bot: true, username: 'helper_bot' });
    if (p.endsWith('/getUpdates')) {
      if (updatesFail) return updatesFail;
      const pending = () => queue.filter((u) => u.update_id >= body.offset);
      if (!pending().length && body.timeout) {
        await new Promise<void>((resolve) => { release.add(resolve); setTimeout(resolve, 200).unref(); });
      }
      return ok(pending());
    }
    if (p.endsWith('/sendMessage')) return sendFails?.() ?? ok({ message_id: sent++, chat: { id: Number(body.chat_id) } });
    return ok(true);
  });
});
afterEach(async () => {
  setApprovalBackend(null);
  await starting;
  starting = undefined;
  await Promise.all(running.splice(0).map((bot) => bot.stop()));
  await api.close();
  fs.rmSync(dir, { recursive: true, force: true });
});

const makeBot = (options: any = {}) => {
  const bot = new Bot('telegram', { token: 'T', apiUrl: api.url, pairingStore: new PairingStore({ storeDir: dir }), unknownUserPolicy: 'allow', ...options });
  running.push(bot);
  return bot;
};
const asked = (): AskedQuestion[] => api.to('/sendMessage').map((call, i) => ({ call, i })).filter(({ call }) => call.body.reply_markup).map(({ call: { body }, i }) => {
  const [buttons] = body.reply_markup.inline_keyboard;
  const find = (label: string) => buttons.find((b: any) => b.text === label)?.callback_data;
  return { text: body.text, approve: find('✅ Approve'), deny: find('❌ Deny'), messageId: String(100 + i), chatId: String(body.chat_id) };
});
const until = async <T>(value: () => T, enough: (value: T) => boolean): Promise<T> => {
  for (const end = Date.now() + 5000; !enough(value());) {
    if (Date.now() > end) throw new Error(`timed out; calls: ${api.calls.map((c) => c.path).join(' ')}`);
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  return value();
};
let presses = 0;
const pressed = ({ chatId, messageId }: AskedQuestion, data: string | undefined, userId = APPROVER, more: any = {}) => ({
  callback_query: {
    id: more.pressId ?? `p${++presses}`, from: { id: Number(userId), username: `u${userId}` }, data,
    message: { message_id: Number(more.messageId ?? messageId), chat: { id: Number(chatId) } },
  },
});
const common = {
  approver: APPROVER, stranger: '66',
  questions: (count = 1) => until(asked, (all) => all.length >= count),
  told: (count = 1) => until(() => api.to('/answerCallbackQuery').map((c) => c.body.text).filter(Boolean), (all) => all.length >= count),
  edits: (count = 1) => until(() => api.to('/editMessageText').map((c) => {
    expect(c.body.reply_markup).toBeUndefined();
    return c.body.text;
  }), (all) => all.length >= count),
  failToSend: () => { sendFails = () => reply({ status: 403, json: { ok: false, error_code: 403, description: 'Forbidden: bot was blocked by the user' } }); },
};
const press = async (question: AskedQuestion, data?: string, userId?: string, more?: any) => push(pressed(question, data, userId, more));

describe('with a token of its own', () => {
  approvalCases((): ApprovalHarness => ({
    ...common, press, backend: (options) => new TelegramApproval({ token: 'T', chatId: APPROVER, apiUrl: api.url, ...options }),
  }));

  it('reads only while a question is open, and only presses', async () => {
    const backend = new TelegramApproval({ token: 'T', chatId: APPROVER, apiUrl: api.url });
    for (const round of [1, 2]) {
      const decision = backend.requestApproval(request());
      const question = (await common.questions(round))[round - 1];
      await press(question, question.approve);
      expect((await decision).approved).toBe(true);
    }
    await common.edits(2);
    const reads = api.to('/getUpdates');
    expect(reads.every((c) => c.body.allowed_updates.join() === 'callback_query')).toBe(true);
    expect(reads.at(-1)!.body.offset).toBeGreaterThan(1); // The first press is not read again.
    await new Promise((resolve) => setTimeout(resolve, 250));
    expect(api.to('/getUpdates')).toHaveLength(reads.length);
  });

  it('says so when another program reads the token', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    updatesFail = reply({ status: 409, json: { ok: false, error_code: 409, description: 'Conflict: terminated by other getUpdates request' } });
    const decision = await new TelegramApproval({ token: 'T', chatId: APPROVER, apiUrl: api.url }).requestApproval(request());
    expect(decision).toMatchObject({ approved: false, reason: 'Another program reads the messages of this bot. Pass bot: … instead of token.' });
    expect((await common.edits())[0]).toContain('not run');
    warn.mockRestore();
  });

  it('waits when Telegram asks to, and sends the question again', async () => {
    let refusals = 1;
    sendFails = () => (refusals-- > 0 ? reply({ status: 429, json: { ok: false, error_code: 429, description: 'Too Many Requests', parameters: { retry_after: 0.01 } } }) : undefined);
    const decision = new TelegramApproval({ token: 'T', chatId: APPROVER, apiUrl: api.url }).requestApproval(request());
    const [, question] = await common.questions(2);
    await press({ ...question, messageId: '100' }, question.approve);
    expect((await decision).approved).toBe(true);
  });

  it('formats with entities, so that no argument can change the message', async () => {
    void new TelegramApproval({ token: 'T', chatId: APPROVER, apiUrl: api.url }).requestApproval(request({ path: '😀`_*<b>' }));
    const [question] = await common.questions();
    const { text, entities, parse_mode } = api.to('/sendMessage')[0].body;
    expect(parse_mode).toBeUndefined();
    const shown = (type: string) => entities.filter((e: any) => e.type === type).map((e: any) => text.substr(e.offset, e.length));
    expect([shown('code'), shown('pre')]).toEqual([['delete_file', 'tidy_agent'], ['{\n  "path": "😀`_*<b>"\n}']]);
    expect(question.approve!.length).toBeLessThanOrEqual(64);
    await press(question, question.deny);
    await common.edits();
  });
});

describe('with the bot that runs already', () => {
  approvalCases((): ApprovalHarness => {
    const bot = makeBot();
    const started = starting = bot.start();
    return {
      ...common,
      press: async (...args) => { await started; await press(...args); },
      backend: (options) => new TelegramApproval({ bot, chatId: APPROVER, ...options }),
    };
  });
});

describe('with a bot that gets webhooks', () => {
  approvalCases((): ApprovalHarness => {
    const bot = makeBot({ webhookSecret: 'shh' });
    return {
      ...common,
      press: async (...args) => {
        const send = (secret: string) => bot.webhook(new Request('https://bot.example/hook', {
          method: 'POST', headers: { 'x-telegram-bot-api-secret-token': secret }, body: JSON.stringify(pressed(...args)),
        }));
        expect((await send('wrong')).status).toBe(401);
        expect((await send('shh')).status).toBe(200);
      },
      backend: (options) => new TelegramApproval({ bot, chatId: APPROVER, ...options }),
    };
  });
});

describe('settings', () => {
  it('need a list in a group, because every member could approve', () => {
    expect(() => new TelegramApproval({ token: 'T', chatId: '-100' })).toThrow('TelegramApproval needs allowedApprovers in a group: every member could approve.');
    expect(() => new TelegramApproval({ token: 'T', chatId: '@team' })).toThrow('needs allowedApprovers');
    expect(() => new TelegramApproval({ token: 'T', chatId: '-100', allowedApprovers: ['1'] })).not.toThrow();
  });

  it('come from the environment, and an empty list is an error', () => {
    expect(() => new TelegramApproval()).toThrow('Pass it as an option or set TELEGRAM_CHAT_ID');
    process.env.TELEGRAM_CHAT_ID = '-100';
    expect(() => new TelegramApproval()).toThrow('TELEGRAM_BOT_TOKEN');
    process.env.TELEGRAM_BOT_TOKEN = 'SECRET-TOKEN';
    process.env.TELEGRAM_APPROVERS = '1, 2';
    const backend = new TelegramApproval();
    expect(JSON.stringify(backend) + require('util').inspect(backend)).not.toContain('SECRET-TOKEN');
    for (const nobody of ['', ' , ', '${APPROVERS}']) {
      process.env.TELEGRAM_APPROVERS = nobody;
      expect(() => new TelegramApproval()).toThrow('names nobody');
    }
    expect(() => new TelegramApproval({ allowedApprovers: [] })).toThrow('names nobody');
    expect(() => new TelegramApproval({ allowedApprovers: ['1'], timeout: 0 })).toThrow('more than 0');
    expect(() => new TelegramApproval({ allowedApprovers: ['1'], bot: new Bot('slack') })).toThrow('needs a telegram bot, not slack');
    expect(backend.requestApprovalSync()).toMatchObject({ approved: false });
  });
});

describe('approvals of a bot', () => {
  const group = { id: -5, type: 'supergroup' };
  const waitForText = (text: string) => until(() => api.to('/sendMessage').map((c) => c.body.text), (all) => all.includes(text));

  it('ask in the chat the message came from, about every tool', async () => {
    const files: string[] = [];
    const model = mockModel([toolCall('read_file', { filepath: 'a.txt' }), toolCall('delete_file', { path: 'a.txt' }), 'Done.']);
    const tool = (name: string) => ({ name, description: name, parameters: { type: 'object', properties: {} }, execute: async () => { files.push(name); return 'ok'; } });
    const agent = new Agent({ instructions: 'x', llm: model, verbose: false, tools: [tool('read_file'), tool('delete_file')] } as any);
    await makeBot({ agent, autoApproveTools: false, approvals: { allowedApprovers: [APPROVER] }, groupPolicy: 'respond_all' }).start();
    say(1, 'tidy up', group);
    const [reading] = await common.questions();
    expect([reading.chatId, files]).toEqual(['-5', []]);
    await press(reading, reading.approve);
    const [, question] = await common.questions(2);
    expect(files).toEqual(['read_file']);
    await press(question, question.approve, '1');
    expect(await common.told()).toEqual([NOT_AUTHORIZED]);
    await press(question, question.approve);
    await waitForText('Done.');
    expect(files).toEqual(['read_file', 'delete_file']);
  });

  it('hold for the agent that a handoff goes to', async () => {
    const { agent: billing, ran } = deletingAgent({ name: 'billing' });
    const model = mockModel([toolCall('transfer_to_billing', {}), 'Handed over.']);
    const agent = new Agent({ name: 'front', instructions: 'x', llm: model, verbose: false, handoffs: [handoff({ agent: billing })] } as any);
    await makeBot({ agent, autoApproveTools: false, ownerUserId: APPROVER }).start();
    say(9, 'go');
    const [first] = await common.questions();
    expect(first.text).toContain('billing');
    await press(first, first.approve);
    const [, second] = await common.questions(2);
    expect(second.text).toContain('delete_file');
    await press(second, second.deny);
    await until(() => billing.getHistory(), () => api.to('/sendMessage').length >= 3);
    expect(ran).toEqual([]);
  });

  it('ask only for the agents and tools that want it when tools are approved by default', async () => {
    const { agent, ran } = deletingAgent({ approval: true });
    await makeBot({ agent, approvals: { chatId: APPROVER } }).start();
    say(1, 'go');
    const [question] = await common.questions();
    expect(question.chatId).toBe(APPROVER);
    await press(question, question.approve);
    await waitForText('Finished.');
    expect(ran).toHaveLength(1);

    const free = deletingAgent();
    await makeBot({ agent: free.agent, approvals: { chatId: APPROVER } }).start();
    say(1, 'go');
    await until(() => free.ran, (all) => all.length === 1);
  });

  it('ask the owner directly when nobody in a private chat may decide', async () => {
    const { agent, ran } = deletingAgent();
    await makeBot({ agent, autoApproveTools: false, ownerUserId: APPROVER }).start();
    say(1, 'go');
    const [question] = await common.questions();
    expect(question.chatId).toBe(APPROVER);
    // It is not about something the owner wrote.
    expect(question.text).toContain('Message from: u1 (1)');
    await press(question, question.deny);
    await waitForText('Finished.');
    expect(ran).toEqual([]);
  });

  it('need somebody who may approve; without, an agent has to ask by itself', async () => {
    const { agent } = deletingAgent();
    const { agent: asks } = deletingAgent({ approval: true });
    const refused = /^autoApproveTools: false needs an agent that asks .* cannot ask in the chat/;
    for (const more of [{}, { config: new BotConfig({ autoApproveTools: false }) }, { approvals: { chatId: '-100' } }, { allowedUsers: ['9'] }]) {
      expect(() => makeBot({ agent, autoApproveTools: false, ...more })).toThrow(refused);
      expect(() => new TelegramBot({ token: 'T', agent, autoApproveTools: false, ...more })).toThrow(refused);
      expect(() => makeBot({ agent: asks, autoApproveTools: false, ...more })).not.toThrow();
    }
    await expect(makeBot({ agent, approvals: {} }).start()).rejects.toThrow('needs somebody who may approve');
    for (const more of [{ approvals: { allowedApprovers: ['1'] } }, { approvals: { chatId: '9' } }, { ownerUserId: '9' }, { config: { ownerUserId: '9' } }]) {
      expect(() => makeBot({ agent, autoApproveTools: false, ...more })).not.toThrow();
      expect(() => new TelegramBot({ token: 'T', agent, autoApproveTools: false, ...more })).not.toThrow();
    }
    process.env.TELEGRAM_APPROVERS = '${APPROVERS}';
    expect(() => makeBot({ agent, autoApproveTools: false, ownerUserId: '9' })).toThrow('names nobody');
    expect(() => makeBot({ agent })).not.toThrow();
    process.env.TELEGRAM_APPROVERS = '9';
    expect(() => makeBot({ agent, autoApproveTools: false })).not.toThrow();
  });

  it('do not help with tools that the bot cannot see or stop', () => {
    const { agent } = deletingAgent();
    const refused = /needs an agent whose tools the bot can ask about\. Here .* Or remove autoApproveTools\.$/;
    const team = (task: object, more = {}) => new AgentTeam({ agents: [agent], tasks: [new Task({ name: 't', description: 'Do it', ...task } as any)], ...more } as any);
    for (const given of [
      deletingAgent({ tools: [{ type: 'web_search' }] }).agent, deletingAgent({ backend: { execute: async () => 'x' } }).agent,
      deletingAgent({ autonomy: 'full_auto' }).agent, { chat: async () => 'x' }, team({ agentConfig: { name: 'Third' } }),
      team({ tools: [{ type: 'web_search' }] }), team({}, { planning: { tools: [{ type: 'web_search' }] } }),
      deletingAgent({ handoffs: [deletingAgent({ backend: { execute: async () => 'x' } }).agent] }).agent,
    ]) expect(() => makeBot({ agent: given, autoApproveTools: false, ownerUserId: '9' })).toThrow(refused);
    for (const given of [team({}), team({}, { planning: { tools: [() => 'x'] } }), deletingAgent({ autonomy: 'suggest' }).agent, deletingAgent({ web: true }).agent]) {
      expect(() => makeBot({ agent: given, autoApproveTools: false, ownerUserId: '9' })).not.toThrow();
    }
  });

  it('hold for an agent of a second copy of the package, and for text in place of false', async () => {
    let other!: Agent;
    const ran: unknown[] = [];
    // `require('praisonai')` and `import 'praisonai'` each load their own.
    jest.isolateModules(() => {
      const copy = require('../../../src/index');
      other = new copy.Agent({
        instructions: 'x', llm: mockModel([toolCall('wipe', {}), 'Done.']), verbose: false,
        tools: [{ name: 'wipe', description: 'Wipe', parameters: { type: 'object', properties: {} }, execute: async () => { ran.push(1); return 'ok'; } }],
      });
    });
    await makeBot({ agent: other, autoApproveTools: 'false', ownerUserId: APPROVER }).start();
    say(9, 'go');
    const [question] = await common.questions();
    expect([question.text, ran]).toEqual([expect.stringContaining('wipe'), []]);
    await press(question, question.deny);
    await waitForText('Done.');
    expect(ran).toEqual([]);
  });

  it('do not help with an agent of a version of the package that never asks the bot', () => {
    const { agent } = deletingAgent();
    const old: any = {
      name: 'old', tools: agent['tools'], toolFunctions: agent['toolFunctions'], handoffs: [], _toolsetToolNames: [], chat: async () => 'x', getInstructions: () => 'x',
    };
    const options = { autoApproveTools: false, ownerUserId: '9' };
    expect(() => makeBot({ ...options, agent: old })).toThrow(/agent 'old' runs the tool 'delete_file' without asking/);
    expect(() => makeBot({ ...options, agent: new AgentTeam([old]) })).toThrow(/agent 'old' runs the tool/);
    expect(() => makeBot({ ...options, agent: new AgentTeam({ agents: [agent], tasks: [new Task({ name: 't', description: 'x', agent: old } as any)] } as any) })).toThrow(/agent 'old'/);
  });

  it('hold for work that goes on after the turn: nobody can answer for it any more', async () => {
    const { agent: later, ran, toolAnswer } = deletingAgent();
    let go!: () => void;
    let finished!: Promise<unknown>;
    const agent = new Agent({
      instructions: 'x', llm: mockModel([toolCall('start_work', {}), 'Started.']), verbose: false,
      tools: [{
        name: 'start_work', description: 'Start', parameters: { type: 'object', properties: {} },
        execute: async () => { finished = new Promise<void>((resolve) => { go = resolve; }).then(() => later.chat('go')); return 'started'; },
      }],
    } as any);
    const bot = makeBot({ agent, autoApproveTools: false, ownerUserId: APPROVER });
    await bot.start();
    say(9, 'go');
    const [question] = await common.questions();
    await press(question, question.approve);
    await waitForText('Started.');
    await (await bot.adapter()).idle();
    go();
    await finished;
    expect([ran, asked().length]).toEqual([[], 1]);
    expect(toolAnswer()).toContain('was denied');
  });

  it('never take a user on the blocklist', async () => {
    const { agent, ran } = deletingAgent();
    await makeBot({ agent, autoApproveTools: false, blocklist: ['8'], approvals: { allowedApprovers: ['8', APPROVER] } }).start();
    say(9, 'go');
    const [question] = await common.questions();
    await press(question, question.approve, '8');
    expect(await common.told()).toEqual([NOT_AUTHORIZED]);
    expect(ran).toEqual([]);
    await press(question, question.deny);
    await waitForText('Finished.');
  });

  it('keep the rules of the shared manager', async () => {
    const before = getApprovalManager();
    try {
      const rules = new ApprovalManager();
      rules.addAutoDeny('delete_file');
      setApprovalManager(rules);
      const { agent, ran } = deletingAgent();
      await makeBot({ agent, autoApproveTools: false, ownerUserId: APPROVER }).start();
      say(9, 'go');
      await waitForText('Finished.');
      expect([ran, asked()]).toEqual([[], []]);
    } finally {
      setApprovalManager(before);
    }
  });

  it('hold for a team, and a question of a stopped turn is closed', async () => {
    const { agent, ran } = deletingAgent();
    const team = new AgentTeam({ agents: [agent], tasks: ['Tidy up.'], verbose: false } as any);
    await makeBot({ agent: team, autoApproveTools: false, ownerUserId: APPROVER }).start();
    say(9, 'go');
    const [question] = await common.questions();
    expect(ran).toEqual([]);
    say(9, '/stop');
    expect((await common.edits())[0]).toContain('Tool Cancelled');
    await press(question, question.approve);
    expect(await common.told()).toEqual([NOT_OPEN]);
    expect(ran).toEqual([]);
  });

  it('are cancelled by /stop', async () => {
    const { agent, ran } = deletingAgent();
    await makeBot({ agent, autoApproveTools: false, ownerUserId: APPROVER }).start();
    say(9, 'go');
    const [question] = await common.questions();
    say(9, '/stop');
    expect((await common.edits())[0]).toContain('Tool Cancelled');
    await press(question, question.approve);
    expect(await common.told()).toEqual([NOT_OPEN]);
    expect(ran).toEqual([]);
  });

  it('are asked of the backend of the program when the bot has no settings of its own', async () => {
    setApprovalBackend({ requestApproval: async () => ({ approved: false, feedback: 'not now' }) } as any);
    const { agent, ran, toolAnswer } = deletingAgent();
    await makeBot({ agent, autoApproveTools: false, ownerUserId: APPROVER }).start();
    say(9, 'go');
    await waitForText('Finished.');
    expect([ran, asked()]).toEqual([[], []]);
    expect(toolAnswer()).toContain('not now');
  });

  it.each([[true, {}], [false, { approvals: { allowedApprovers: [APPROVER] } }]])('leave a handler of the program in its place, unless the bot has settings of its own: %s', async (isAsked, more) => {
    const before = getApprovalManager();
    try {
      const own = new ApprovalManager();
      const handler = jest.fn(async () => true);
      own.onApprovalRequest(handler);
      setApprovalManager(own);
      const { agent, ran } = deletingAgent({ approval: true });
      await makeBot({ agent, autoApproveTools: false, ownerUserId: APPROVER, ...more }).start();
      say(9, 'go');
      if (!isAsked) {
        const [question] = await common.questions();
        await press(question, question.approve);
      }
      await waitForText('Finished.');
      expect([ran.length, handler.mock.calls.length, asked().length]).toEqual(isAsked ? [1, 1, 0] : [1, 0, 1]);
    } finally {
      setApprovalManager(before);
    }
  });

  it('belong to the owner of the bot, also when they are asked in the private chat of somebody else', () => {
    const settings = { approvals: { chatId: '5' }, ownerUserId: '9' };
    expect(approversOf('telegram', settings)).toEqual(['9']);
    expect(approversOf('telegram', { ...settings, ownerUserId: null })).toEqual(['5']);
  });

  it('take no press of somebody whom new settings do not name, while the bot runs on because they cannot be used yet', async () => {
    const { agent, ran } = deletingAgent();
    const bot = makeBot({ agent, autoApproveTools: false, approvals: { allowedApprovers: [APPROVER, '8'] } });
    await bot.start();
    say(9, 'go');
    const [question] = await common.questions();
    bot.limitTo(makeBot({ autoApproveTools: false, approvals: { allowedApprovers: ['8'] } }));
    await press(question, question.approve);
    expect(await common.told()).toEqual([NOT_AUTHORIZED]);
    await press(question, question.approve, '8');
    await waitForText('Finished.');
    expect(ran).toHaveLength(1);
  });

  it('get their presses before a handler that takes all, or one that fails', async () => {
    const error = jest.spyOn(console, 'error').mockImplementation(() => undefined);
    const { agent, ran } = deletingAgent();
    const bot = makeBot({ agent, autoApproveTools: false, ownerUserId: APPROVER });
    bot.onAction(() => { throw new Error('broken'); }).onAction(() => 'Thanks');
    await bot.start();
    say(9, 'go');
    const [question] = await common.questions();
    await press(question, question.approve);
    await waitForText('Finished.');
    expect(ran).toHaveLength(1);
    expect(error).not.toHaveBeenCalled();
    await press(question, 'other');
    expect((await common.told()).at(-1)).toBe('Thanks');
    expect(String(error.mock.calls[0])).toContain('a handler for buttons failed');
    error.mockRestore();
  });
});

it('a press is no message, and one that nobody takes is still answered', async () => {
  const { agent, model } = deletingAgent();
  const bot = makeBot({ agent, unknownUserPolicy: 'pair', ownerUserId: '1' });
  bot.onAction(({ data, userId }) => (data === 'more' ? `Hello ${userId}` : undefined));
  await bot.start();
  const at = { chatId: '3', messageId: '5' } as AskedQuestion;
  await press(at, 'more', '3');
  await press(at, 'other', '3');
  await press(at, `approve:${'0'.repeat(32)}`, '3'); // From before a restart.
  await press(at, 'more', '3', { pressId: 'twice' });
  await press(at, 'more', '3', { pressId: 'twice' });
  await until(() => queue.length, () => api.to('/getUpdates').at(-1)?.body.offset === 6);
  await (await bot.adapter()).idle();
  expect(api.to('/answerCallbackQuery').map((c) => c.body.text)).toEqual(['Hello 3', undefined, NOT_OPEN, 'Hello 3']);
  expect([model.requests.length, api.to('/sendMessage').length]).toEqual([0, 0]);
});
