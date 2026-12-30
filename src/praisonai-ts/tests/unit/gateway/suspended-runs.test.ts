/** Turns of the gateway that end at an approval and go on after the answer, also after a restart. */
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { Agent } from '../../../src/agent/simple';
import { ApprovalStore } from '../../../src/approval/sqlite-store';
import { GatewayClient } from '../../../src/gateway/client';
import { WebSocketGateway, type WebSocketGatewayOptions } from '../../../src/gateway/server';
import { RunJournal } from '../../../src/runtime';
import { mockModel, toolCall } from '../../../src/testing';
import { tool } from '../../../src/tools/decorator';
import { Logger } from '../../../src/utils/logger';
import { childPrograms } from '../../helpers/child-program';

const programs = childPrograms();
let dir: string;
let paid: unknown[];
const stops: Array<() => unknown> = [];
const WAITS = 'This waits for an approval. The answer comes when somebody has decided.';
const authScopes: WebSocketGatewayOptions['authScopes'] = { boss: ['approvals'], ann: ['read', 'write'], bob: ['read', 'write', 'approvals'] };

const call = (id: string, n: number) => ({ ...toolCall('pay', { n }), id });
/** An agent that pays what `rounds` say, and then answers with what the last tool said. */
const shop = (rounds: Array<Array<ReturnType<typeof call>>> = [[call('c1', 5)]], pay = async (): Promise<string> => 'paid') => new Agent({
  name: 'Shop', instructions: 'x', verbose: false, durable: true, onApproval: 'suspend', journalPath: path.join(dir, 'journal.db'),
  llm: mockModel(Array.from({ length: 9 }, () => ({ messages }: any) => {
    const turn = messages.slice(messages.map((m: any) => m.role).lastIndexOf('user'));
    return rounds[turn.filter((m: any) => m.role === 'assistant').length] ?? `Said: ${turn.at(-1).content}`;
  })),
  tools: [tool({ name: 'pay', approval: true, description: 'x', parameters: { type: 'object', properties: { n: { type: 'number' } } }, execute: async (args) => { paid.push(args); return pay(); } })],
});
const store = () => new ApprovalStore(path.join(dir, 'approvals.sqlite'));
const serve = async (options: Partial<WebSocketGatewayOptions> = {}) => {
  const gateway = new WebSocketGateway({ port: 0, authScopes, agents: { shop: shop() }, approvalStore: store(), ...options });
  stops.push(() => gateway.stop());
  await gateway.start();
  return gateway;
};
const connect = async (gateway: WebSocketGateway, sessionId?: string, token = 'ann') => {
  const frames: any[] = [];
  const client = new GatewayClient({ url: gateway.url, agentId: 'shop', token, sessionId, onFrame: (frame) => frames.push(frame) });
  stops.push(() => client.close());
  await client.connect();
  return { client, frames, answers: () => frames.filter((frame) => frame.type === 'response' && frame.status === 'final').map((frame) => [frame.outcome.status, frame.content]) };
};
const http = async (gateway: WebSocketGateway, action: string, body?: unknown, token = 'boss') => {
  const response = await fetch(`http://127.0.0.1:${gateway.port}/api/approval/${action}`, {
    headers: { authorization: `Bearer ${token}`, 'content-type': 'application/json' }, ...(body ? { method: 'POST', body: JSON.stringify(body) } : {}),
  });
  return { status: response.status, body: await response.json() as any };
};
const open = async (gateway: WebSocketGateway) => (await http(gateway, 'pending')).body.pending as any[];
const answer = (gateway: WebSocketGateway, id: string, approved: boolean, reason?: string) => http(gateway, 'resolve', { request_id: id, approved, reason, allow_always: true });
const until = async <T>(find: () => T | undefined | false | Promise<T | undefined | false>): Promise<T> => {
  for (const end = performance.now() + 10_000; ;) {
    const found = await find();
    if (found) return found;
    if (performance.now() > end) throw new Error('timed out');
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
};
const interrupted = async () => {
  const journal = new RunJournal(path.join(dir, 'journal.db'));
  try {
    return await journal.interruptedRuns();
  } finally {
    await journal.close();
  }
};
const GOES_ON = (id: string, approved: boolean) => ({ status: 200, body: { resolved: true, request_id: id, approved, allow_always: false, message: 'The run goes on.' } });

beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'suspended-'));
  paid = [];
});
afterEach(async () => {
  for (const stop of stops.splice(0).reverse()) await stop();
  jest.restoreAllMocks();
  fs.rmSync(dir, { recursive: true, force: true });
});
afterAll(() => programs.close());

it.each([
  ['a yes', true, undefined, [{ n: 5 }], 'Said: paid'],
  ['a no', false, 'Too dear.', [], expect.stringMatching(/^Said: Error: .*Too dear\.$/)],
])('after %s the turn goes on in its session', async (_, approved, reason, done, said) => {
  const gateway = await serve();
  const { client, frames, answers } = await connect(gateway);
  await expect(client.send('Order it')).rejects.toThrow(WAITS);
  const [question] = await open(gateway);
  expect(question).toMatchObject({ tool_name: 'pay', arguments: { n: 5 }, agent_name: 'Shop', session_id: client.sessionId });
  expect(question).not.toHaveProperty('orphaned');
  expect(paid).toEqual([]);

  expect(await answer(gateway, question.request_id, approved, reason)).toEqual(GOES_ON(question.request_id, approved));
  await until(() => answers().length === 2);
  expect(answers()).toEqual([['suspended', WAITS], ['ok', said]]);
  const ids = frames.filter((frame) => frame.status === 'final').map((frame) => frame.request_id);
  expect(ids[0]).toEqual(expect.any(String));
  expect(ids[1]).toBe(ids[0]);
  expect(paid).toEqual(done);
  expect(await open(gateway)).toEqual([]);
  expect((await answer(gateway, question.request_id, true)).status).toBe(404);
  expect(await interrupted()).toEqual([]);
  expect((await store().get(question.request_id))?.decision?.metadata).toEqual({});
});

/** A gateway in a process of its own. Its tool never ends. */
const elsewhere = () => programs.start(`
    const { WebSocketGateway } = sdk('gateway/server');
    const { ApprovalStore } = sdk('approval/sqlite-store');
    const { Agent } = sdk('agent/simple');
    const { tool } = sdk('tools/decorator');
    const { mockModel, toolCall } = sdk('testing');
    const { join } = require('path');
    const { DIR } = process.env;
    const agent = new Agent({ name: 'Shop', instructions: 'x', verbose: false, durable: true, onApproval: 'suspend', journalPath: join(DIR, 'journal.db'),
      llm: mockModel([[{ ...toolCall('pay', { n: 5 }), id: 'c1' }]]), tools: [tool({ name: 'pay', approval: true, description: 'x', parameters: { type: 'object', properties: { n: { type: 'number' } } }, execute: () => { process.stdout.write('paying\\n'); return new Promise((done) => setTimeout(done, 1e6)); } })] });
    const gateway = new WebSocketGateway({ port: 0, authScopes: { ann: ['read', 'write'], boss: ['approvals'] }, agents: { shop: agent }, approvalStore: new ApprovalStore(join(DIR, 'approvals.sqlite')) });
    gateway.start().then(() => process.stdout.write('port ' + gateway.port + '\\n'));
  `, { DIR: dir });

it('goes on after the process was killed, with a session that is made again', async () => {
  const first = elsewhere();
  const port = await first.says('port');
  const before = await connect({ url: `ws://127.0.0.1:${port}/ws` } as WebSocketGateway, 'mine');
  await expect(before.client.send('Order it')).rejects.toThrow(WAITS);
  const seen = before.frames.at(-1).cursor;
  before.client.close();
  await first.kill();

  const gateway = await serve();
  const [question] = await until(async () => { const all = await open(gateway); return all.length > 0 && all; });
  expect(question).toMatchObject({ tool_name: 'pay', arguments: { n: 5 }, session_id: 'mine' });
  expect(await answer(gateway, question.request_id, true)).toEqual(GOES_ON(question.request_id, true));
  await until(async () => (await interrupted()).length === 0);
  expect(paid).toEqual([{ n: 5 }]);

  // Its client comes back, and knows the frames up to `seen`.
  const after = await connect(gateway, 'mine', 'bob').catch((error) => error);
  expect(String(after)).toContain('belongs to another operator');
  const frames: any[] = [];
  const back = new GatewayClient({ url: gateway.url, agentId: 'shop', token: 'ann', sessionId: 'mine', onFrame: (frame) => frames.push(frame) });
  stops.push(() => back.close());
  (back as any).cursor = seen;
  await back.connect();
  expect(await until(() => frames.find((frame) => frame.type === 'response'))).toMatchObject({ status: 'final', content: 'Said: paid', outcome: { status: 'ok' } });
}, 60_000);

it('waits until all questions of the run are answered, and asks again when a new one comes', async () => {
  const gateway = await serve({ agents: { shop: shop([[call('c1', 1), call('c2', 2)], [call('c3', 3)]]) } });
  const { client, answers } = await connect(gateway);
  await expect(client.send('Order it')).rejects.toThrow(WAITS);
  const [one, two] = await open(gateway);
  expect((await answer(gateway, one.request_id, true)).body.message).toBe('The run goes on when its other questions are answered.');
  expect(paid).toEqual([]);
  expect(await answer(gateway, two.request_id, false)).toEqual(GOES_ON(two.request_id, false));
  const [three] = await until(async () => { const all = await open(gateway); return all.length > 0 && all; });
  expect(three.arguments).toEqual({ n: 3 });
  expect(paid).toEqual([{ n: 1 }]);
  await answer(gateway, three.request_id, true);
  await until(() => answers().length === 3);
  expect(answers()).toEqual([['suspended', WAITS], ['suspended', WAITS], ['ok', 'Said: paid']]);
  expect(paid).toEqual([{ n: 1 }, { n: 3 }]);
});

it('goes on once when the two answers of a round come together', async () => {
  const gateway = await serve({ agents: { shop: shop([[call('c1', 1), call('c2', 2)]]) } });
  const { client, answers } = await connect(gateway);
  await expect(client.send('Order it')).rejects.toThrow(WAITS);
  const both = await Promise.all((await open(gateway)).map(({ request_id: id }) => answer(gateway, id, true)));
  expect(both.map(({ status }) => status)).toEqual([200, 200]);
  await until(() => answers().length === 2);
  await client.send('And now?').catch(() => undefined);
  expect(answers().map(([status]) => status)).toEqual(['suspended', 'ok', 'suspended']);
  expect(paid).toEqual([{ n: 1 }, { n: 2 }]);
});

it('of two gateways that show the question one goes on', async () => {
  const first = await serve();
  const { client } = await connect(first, 'mine');
  await expect(client.send('Order it')).rejects.toThrow(WAITS);
  await first.stop();
  const both = [await serve(), await serve()];
  for (const gateway of both) await until(async () => (await open(gateway)).length === 1);
  const [{ request_id: id }] = await open(both[0]);
  const answers = await Promise.all([true, false, true, false].map((approved, i) => answer(both[i % 2], id, approved)));
  expect(answers.filter(({ status }) => status === 200).length).toBe(1);
  await until(async () => (await interrupted()).length === 0);
  expect(paid).toEqual(answers.find(({ status }) => status === 200)!.body.approved ? [{ n: 5 }] : []);
});

it('goes on when each of two gateways has answered one question', async () => {
  const agents = () => ({ shop: shop([[call('c1', 1), call('c2', 2)]]) });
  const first = await serve({ agents: agents() });
  await expect((await connect(first, 'mine')).client.send('Order it')).rejects.toThrow(WAITS);
  await first.stop();
  const both = [await serve({ agents: agents() }), await serve({ agents: agents() })];
  for (const gateway of both) await until(async () => (await open(gateway)).length === 2);
  const [one, two] = await open(both[0]);
  expect((await answer(both[0], one.request_id, true)).body.message).toBe('The run goes on when its other questions are answered.');
  expect(await answer(both[1], two.request_id, true)).toEqual(GOES_ON(two.request_id, true));
  await until(async () => (await interrupted()).length === 0);
  expect(paid).toEqual([{ n: 1 }, { n: 2 }]);
});

it.each([[true, 200, [{ n: 5 }]], [false, 404, []]])('when the yes was written and the process killed before the run went on: %s', async (approved, status, done) => {
  const first = await serve();
  await expect((await connect(first, 'mine')).client.send('Order it')).rejects.toThrow(WAITS);
  const [{ request_id: id }] = await open(first);
  await first.stop();
  await shop().resolveApproval((await interrupted())[0], id, { approved: true });
  const gateway = await serve();
  await until(async () => (await open(gateway)).length === 1);
  expect((await answer(gateway, id, approved)).status).toBe(status);
  if (approved) await until(async () => (await interrupted()).length === 0);
  else expect(await interrupted()).toHaveLength(1);
  expect(paid).toEqual(done);
  expect(await open(gateway)).toEqual([]);
});

it('works without a store while the gateway runs', async () => {
  const gateway = await serve({ approvalStore: undefined });
  const { client, answers } = await connect(gateway);
  await expect(client.send('Order it')).rejects.toThrow(WAITS);
  const [{ request_id: id }] = await open(gateway);
  expect(await answer(gateway, id, true)).toEqual(GOES_ON(id, true));
  await until(() => answers().length === 2);
  expect(paid).toEqual([{ n: 5 }]);
  expect(fs.readdirSync(dir).filter((name) => name.startsWith('approvals'))).toEqual([]);
});

it('keeps the question open when the agent is not there, or the answer cannot be written', async () => {
  const logged = jest.spyOn(Logger, 'error').mockResolvedValue(undefined);
  const agent = shop();
  const gateway = await serve({ agents: { shop: agent } });
  const { client, answers } = await connect(gateway);
  await expect(client.send('Order it')).rejects.toThrow(WAITS);
  const [{ request_id: id }] = await open(gateway);
  gateway.unregisterAgent('shop');
  expect((await answer(gateway, id, true)).status).toBe(404);
  gateway.registerAgent(agent, 'shop');
  jest.spyOn(agent, 'resolveApproval').mockRejectedValueOnce(new Error('disk full'));
  expect((await answer(gateway, id, true)).status).toBe(404);
  expect(logged).toHaveBeenCalledTimes(2);
  expect(paid).toEqual([]);
  expect(await open(gateway)).toHaveLength(1);
  expect((await answer(gateway, id, true)).status).toBe(200);
  await until(() => answers().length === 2);
  expect(paid).toEqual([{ n: 5 }]);
});

it('goes on by itself when the process was killed after the answer, and does not pay again', async () => {
  const first = elsewhere();
  const port = Number(await first.says('port'));
  const there = { url: `ws://127.0.0.1:${port}/ws`, port } as WebSocketGateway;
  await expect((await connect(there, 'mine')).client.send('Order it')).rejects.toThrow(WAITS);
  const [{ request_id: id }] = await open(there);
  expect((await answer(there, id, true)).status).toBe(200);
  await first.says('paying');
  await first.kill();

  // Of several that start, one goes on.
  const all = [await serve(), await serve()];
  const clients = await Promise.all(all.map((gateway) => connect(gateway, 'mine')));
  const answers = () => clients.flatMap((one) => one.answers());
  await until(() => answers().length);
  expect(await open(all[0])).toEqual([]);
  // Whatever another one says of that turn comes before the answer to this.
  for (const { client } of clients) await expect(client.send('And now?')).rejects.toThrow(WAITS);
  expect(answers().filter(([status]) => status !== 'suspended')).toEqual([['ok', expect.stringContaining('NotSafelyResumable')]]);
  expect(paid).toEqual([]);
}, 60_000);

it.each(['stopped', 'cancelled'])('after the gateway stopped, a turn that went on and was %s', async (how) => {
  const gateway = await serve({ agents: { shop: shop(undefined, () => new Promise(() => undefined)) } });
  const { client, answers } = await connect(gateway, 'mine');
  await expect(client.send('Order it')).rejects.toThrow(WAITS);
  const [{ request_id: id }] = await open(gateway);
  await answer(gateway, id, true);
  await until(() => paid.length);
  if (how === 'cancelled') {
    client.abort();
    await until(() => answers().length === 2);
  }
  await gateway.stop();
  await until(async () => (await interrupted()).length === (how === 'stopped' ? 1 : 0));

  const next = await serve({ agents: { shop: shop([[call('c1', 5)], [call('c2', 6)]]) } });
  if (how === 'stopped') expect((await until(async () => (await open(next)).length > 0 && open(next)))[0].arguments).toEqual({ n: 6 });
  else await connect(next).then(({ client: other }) => expect(other.send('And now?')).rejects.toThrow(WAITS));
  expect(await open(next)).toHaveLength(1);
  expect(paid).toEqual([{ n: 5 }]);
});

it('does not start a turn again when its client sends the message again after a restart', async () => {
  const kept = store();
  const persist = kept.persist.bind(kept);
  let isWritten = false;
  let release = () => {};
  // The gateway ends before it can tell the client.
  kept.persist = async (...row) => { await persist(...row); isWritten = true; await new Promise<void>((done) => { release = done; }); };
  const first = await serve({ approvalStore: kept });
  const { client, answers } = await connect(first, 'mine');
  const sent = expect(client.send('Order it')).rejects.toThrow(WAITS);
  await until(() => isWritten);
  const { port } = first;
  const stopped = first.stop();
  const gateway = await until(() => serve({ port }).catch(() => undefined));
  await sent;
  release();
  await stopped;
  const questions = await open(gateway);
  expect(questions).toHaveLength(1);
  await answer(gateway, questions[0].request_id, true);
  await until(() => answers().length === 2);
  expect(paid).toEqual([{ n: 5 }]);
});

it('tells everybody in a shared session who had asked, also after a restart', async () => {
  const shared = { sessionVisibility: 'shared' as const };
  const first = await serve(shared);
  const ann = await connect(first);
  const frames: any[] = [];
  const bob = new GatewayClient({ url: first.url, agentId: 'shop', token: 'bob', sessionId: ann.client.sessionId, role: 'member', onFrame: (frame) => frames.push(frame) });
  stops.push(() => bob.close());
  await bob.connect();
  await expect(bob.send('Order it')).rejects.toThrow(WAITS);
  const { request_id: asked } = frames.find((frame) => frame.status === 'final');
  await first.stop();

  const second = await serve(shared);
  const again = await connect(second, ann.client.sessionId);
  const [question] = await until(async () => { const found = await open(second); return found.length > 0 && found; });
  expect((await answer(second, question.request_id, true)).status).toBe(200);
  await until(() => again.answers().length === 1);
  expect(again.frames.find((frame) => frame.status === 'final')).toMatchObject({ content: 'Said: paid', request_id: asked, sender: 'member-2' });
  // The question was asked before, so nobody reads it again.
  expect(again.frames.filter((frame) => frame.type === 'message')).toEqual([]);
  expect(paid).toEqual([{ n: 5 }]);
});
