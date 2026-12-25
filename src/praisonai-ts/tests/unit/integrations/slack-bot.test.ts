/** `createSlackBot` against a local server that speaks Slack's Web API and signs like Slack. */
import { createHmac } from 'crypto';
import * as http from 'http';
import { Agent, createSlackBot } from '../../../src/index';
import { startModelServer } from '../../helpers/http-model-server';
import { startPlatformApi, type PlatformApi } from '../../helpers/platform-api';

let api: PlatformApi;
let log: jest.SpyInstance;
beforeEach(async () => {
  log = jest.spyOn(console, 'log').mockImplementation(() => undefined);
  api = await startPlatformApi(({ path }) => (path === '/auth.test' ? { ok: true, user_id: 'UBOT', user: 'helper' } : { ok: true, ts: '9.9', channel: 'C1' }));
});
afterEach(async () => {
  log.mockRestore();
  await api.close();
});

const post = (url: string, event: any, id?: string) => {
  const body = JSON.stringify({ type: 'event_callback', event_id: id, event: { user: 'U1', channel: 'C1', ...event } });
  const at = Math.floor(Date.now() / 1000);
  return fetch(url, { method: 'POST', body, headers: {
    'content-type': 'application/json', 'x-slack-request-timestamp': String(at),
    'x-slack-signature': `v0=${createHmac('sha256', 'sig').update(`v0:${at}:${body}`).digest('hex')}`,
  } }).then((r) => r.status);
};
const posted = () => api.to('/chat.postMessage').map((c) => c.body);
const config = () => ({ botToken: 'xoxb-1', signingSecret: 'sig', apiUrl: api.url, webhookHost: '127.0.0.1' });

it('calls the handlers for messages, mentions and reactions, without @slack/bolt', async () => {
  const reactions: string[] = [];
  const bot = createSlackBot(config())
    .onMessage(async (m) => ({ text: `you said ${m.text}` }))
    .onAppMention(async (m) => (m.text.includes('quiet') ? null : { text: 'yes?', threadTs: '0.1' }))
    .onReactionAdded(async (e) => void reactions.push(e.reaction));
  await bot.listen(0);
  const url = `http://127.0.0.1:${await bot.port()}/slack/events`;
  expect(await post(url, { type: 'message', text: 'hi', ts: '1.1' })).toBe(200);
  await post(url, { type: 'app_mention', text: '<@UBOT>', ts: '1.2' });
  await post(url, { type: 'app_mention', text: '<@UBOT> quiet', ts: '1.3' });
  await post(url, { type: 'reaction_added', reaction: 'eyes' });
  await post(url, { type: 'message', bot_id: 'B', text: 'loop', ts: '1.4' });
  await api.waitFor('/chat.postMessage', 2);
  await bot.sendMessage('C2', 'news', { threadTs: '5.5', unfurlLinks: false });
  await bot.stop();
  expect(posted().sort((a, b) => a.text.localeCompare(b.text))).toEqual([
    { channel: 'C2', text: 'news', thread_ts: '5.5', unfurl_links: false },
    { channel: 'C1', text: 'yes?', thread_ts: '0.1' },
    { channel: 'C1', text: 'you said hi', thread_ts: '1.1' },
  ].sort((a, b) => a.text.localeCompare(b.text)));
  expect(reactions).toEqual(['eyes']);
});

it('calls a handler once for an event that Slack delivers twice', async () => {
  const seen: string[] = [];
  const bot = createSlackBot(config()).onMessage(async (m) => (seen.push(m.text), null));
  await bot.listen(0);
  const url = `http://127.0.0.1:${await bot.port()}/slack/events`;
  for (const [text, id] of [['one', 'Ev1'], ['one', 'Ev1'], ['two', 'Ev2']]) {
    expect(await post(url, { type: 'message', text, ts: '1.1' }, id)).toBe(200);
  }
  await bot.stop();
  expect(seen).toEqual(['one', 'two']);
});

it('lets an agent answer, once per mention', async () => {
  const model = await startModelServer((r) => ({ text: `heard ${r.messages.at(-1).content}` }));
  const agent = new Agent({ instructions: 'Hi', llm: 'openai/gpt-6-luna', baseURL: model.url, apiKey: 'dummy', verbose: false } as any);
  const bot = createSlackBot({ ...config(), agent, unknownUserPolicy: 'allow', replyInThread: true });
  await bot.listen(0);
  const url = `http://127.0.0.1:${await bot.port()}/slack/events`;
  await post(url, { type: 'message', channel_type: 'channel', text: '<@UBOT> hello', ts: '1.1' });
  await post(url, { type: 'app_mention', text: '<@UBOT> hello', ts: '1.1' });
  await api.waitFor('/chat.postMessage');
  await bot.stop();
  expect(posted()).toEqual([{ channel: 'C1', text: 'heard hello', thread_ts: '1.1' }]);
  await model.close();
});

it('works as middleware of an Express app, and says why a parsed body cannot be checked', async () => {
  const seen: string[] = [];
  const bot = createSlackBot(config()).onMessage(async (m) => (seen.push(m.text), null));
  const middleware = bot.getExpressMiddleware();
  let parsed = false;
  const server = http.createServer(async (req: any, res) => {
    if (parsed) {
      let raw = '';
      for await (const part of req) raw += part;
      req.body = JSON.parse(raw);
    }
    void middleware(req, res, (error?: Error) => res.writeHead(error ? 500 : 404).end(error?.message));
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const base = `http://127.0.0.1:${(server.address() as any).port}`;
  expect(await post(`${base}/other`, { type: 'message', text: 'a', ts: '1' })).toBe(404);
  expect(await post(`${base}/slack/events`, { type: 'message', text: 'b', ts: '2' })).toBe(200);
  parsed = true;
  const answer = await fetch(`${base}/slack/events`, { method: 'POST', body: '{}' });
  expect([answer.status, await answer.text()]).toEqual([500, expect.stringContaining('before express.json()')]);
  expect(seen).toEqual(['b']);
  server.close();
});
