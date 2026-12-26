/** Several people write in one session of the gateway: `sessionVisibility: 'shared'`. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import WebSocket from 'ws';
import { Agent } from '../../../src/index';
import { GatewayClient, type GatewayClientOptions } from '../../../src/gateway/client';
import { MAX_MEMBERS } from '../../../src/gateway/members';
import { WebSocketGateway, type WebSocketGatewayOptions } from '../../../src/gateway/server';

let model: ModelServer;
let gateway: WebSocketGateway;
const clients: Array<{ close(): void }> = [];
const authScopes: WebSocketGatewayOptions['authScopes'] = {
  ann: ['read', 'write'], bob: ['read', 'write'], cat: ['read'], dan: ['write'],
  eve: { scopes: ['read', 'write'], agents: ['spare'] },
};
const serve = async (options: Partial<WebSocketGatewayOptions> = {}) => {
  const agent = () => new Agent({ name: 'helper', instructions: 'You help.', llm: 'openai/gpt-6-luna', baseURL: model.url, apiKey: 'dummy', verbose: false } as any);
  gateway = new WebSocketGateway({ port: 0, authScopes, sessionVisibility: 'shared', agents: { helper: agent(), spare: agent() }, ...options });
  await gateway.start();
};
const connect = async (token: string | undefined, options: Partial<GatewayClientOptions> = {}) => {
  const frames: any[] = [];
  const client = new GatewayClient({ url: gateway.url, agentId: 'helper', token, onFrame: (frame) => frames.push(frame), ...options });
  clients.push(client);
  await client.connect();
  return Object.assign(client, { frames });
};
/** A client that is not ours. `next` waits for the first frame that fits. */
const raw = async (token: string, hello: object) => {
  const socket = new WebSocket(gateway.url, { headers: { authorization: `Bearer ${token}` } });
  const frames: any[] = [];
  socket.on('message', (data) => frames.push(JSON.parse(String(data))));
  await new Promise((resolve) => socket.once('open', resolve));
  clients.push(socket);
  const send = (frame: object) => socket.send(JSON.stringify(frame));
  const next = (fits: (frame: any) => boolean) => until(() => frames.find(fits));
  send({ type: 'hello', agent_id: 'helper', ...hello });
  return { socket, frames, send, next, hello: await next((frame) => /^hello_/.test(frame.type)) };
};
const until = async <T>(find: () => T | undefined | false): Promise<T> => {
  for (const end = Date.now() + 5000; ;) {
    const found = find();
    if (found) return found;
    if (Date.now() > end) throw new Error('timed out');
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
};
const final = (content: string) => (frame: any) => frame.status === 'final' && frame.content === content;
const talk = (frames: any[]) => frames.filter((frame) => frame.type === 'message' || frame.status === 'final')
  .map((frame) => (frame.type === 'message' ? `${frame.data.sender}: ${frame.data.content}` : frame.content));
/** Holds back the first answer of the model. */
const hold = () => {
  let release = () => {};
  const waitFor = new Promise<void>((resolve) => (release = resolve));
  model.setScript((request, index) => ({ text: `heard ${request.messages.at(-1)!.content}`, ...(index === 0 ? { waitFor } : {}) }));
  return () => release();
};
const caught = (error: Error) => error.message;

beforeEach(async () => {
  model = await startModelServer((request) => ({ text: `heard ${request.messages.filter((m) => m.role === 'user').map((m) => m.content).join(' and ')}` }));
});
afterEach(async () => {
  clients.splice(0).forEach((client) => client.close());
  await gateway?.stop();
  await model.close();
});

it('lets two people write in one conversation, and shows both each question and answer', async () => {
  await serve();
  const ann = await connect('ann');
  const bob = await connect('bob', { sessionId: ann.sessionId, role: 'member' });
  const cat = await connect('cat', { sessionId: ann.sessionId });
  expect([ann.sender, bob.sender, cat.sender]).toEqual(['owner', 'member-2', undefined]);
  expect(await ann.send('one')).toBe('heard one');
  const tokens: string[] = [];
  expect(await bob.send('two', (token) => tokens.push(token))).toBe('heard one and two');
  expect(tokens.join('')).toBe('heard one and two');
  const all = ['owner: one', 'heard one', 'member-2: two', 'heard one and two'];
  const numbered = (frames: any[]) => frames.filter((frame) => frame.cursor).map((frame) => frame.cursor);
  for (const { frames } of [ann, bob, cat]) {
    await until(() => frames.find(final('heard one and two')));
    expect(talk(frames)).toEqual(all);
    // No number is left out, or a client of Python would connect again to get it.
    expect(numbered(frames)).toEqual(numbered(frames).map((_, i) => i + 1));
    expect(frames.find(final('heard one and two')).sender).toBe('member-2');
  }
  // Who joins later gets what was said.
  const { frames } = await connect('cat', { sessionId: ann.sessionId });
  await until(() => frames.find(final('heard one and two')));
  expect(talk(frames)).toEqual(all);
  const late = await raw('bob', { session_id: ann.sessionId, role: 'member', since: 0 });
  await until(() => late.frames.filter((frame) => frame.type === 'replay').length === 4);
  expect(late.frames.filter((frame) => frame.type === 'replay').map(({ event }) => [event.type, event.source, event.data.sender, event.data.content]))
    .toEqual([['message', 'user', 'owner', 'one'], ['response', 'helper', 'owner', 'heard one'], ['message', 'user', 'member-2', 'two'], ['response', 'helper', 'member-2', 'heard one and two']]);
  expect(JSON.stringify([ann.frames, bob.frames, cat.frames])).not.toContain('token:');
});

it('answers in the order the messages came in', async () => {
  const release = hold();
  await serve();
  const ann = await connect('ann');
  const bob = await connect('bob', { sessionId: ann.sessionId, role: 'member' });
  const first = ann.send('1');
  await model.waitForRequests(1);
  const accepted = (frames: any[], n: number) => until(() => frames.filter((frame) => frame.status === 'accepted').length === n);
  const second = bob.send('2');
  await accepted(bob.frames, 1);
  const third = ann.send('3');
  await accepted(ann.frames, 2);
  const fourth = bob.send('4');
  await accepted(bob.frames, 2);
  release();
  expect(await Promise.all([first, second, third, fourth])).toEqual(['heard 1', 'heard 2', 'heard 3', 'heard 4']);
  await until(() => ann.frames.find(final('heard 4')));
  expect(talk(ann.frames).filter((line) => line.includes(':'))).toEqual(['owner: 1', 'member-2: 2', 'owner: 3', 'member-2: 4']);
});

it('says the same to all who may not join, whether there is such a session or not', async () => {
  await serve();
  const { sessionId } = await connect('ann');
  const refusal = async (token: string, options: Partial<GatewayClientOptions>) => {
    const { code, message, nextStep } = await connect(token, { role: 'member', ...options }).then(() => ({} as any), (error) => error);
    return { code, message, nextStep };
  };
  const no = { code: 'auth_unauthorized', message: expect.stringContaining('There is no session you may join under this id'), nextStep: 'do_not_retry' };
  expect(await refusal('bob', { sessionId: 'unknown' })).toEqual(no);
  expect(await refusal('bob', {})).toEqual(no);
  expect(await refusal('cat', { sessionId })).toEqual(no); // Only reads.
  expect(await refusal('dan', { sessionId })).toEqual(no); // Would see what it may not read.
  expect(await refusal('eve', { sessionId, agentId: 'spare' })).toEqual(no);
  expect(await refusal('eve', { sessionId })).toMatchObject({ code: 'agent_not_found' });
  // Who can write has to ask for it, and nobody takes the session over.
  expect(await refusal('bob', { sessionId, role: undefined })).toMatchObject({ message: expect.stringContaining('belongs to another operator') });
  expect(gateway.health().sessions).toBe(1);
});

it.each(['private', 'read_only', undefined] as const)('has no members with sessionVisibility %s', async (sessionVisibility) => {
  await serve({ sessionVisibility });
  const ann = await connect('ann');
  await expect(connect('bob', { sessionId: ann.sessionId, role: 'member' })).rejects.toMatchObject({ code: 'auth_unauthorized' });
  await expect(connect('ann', { sessionId: ann.sessionId, role: 'member' })).rejects.toMatchObject({ code: 'auth_unauthorized' });
  expect(await ann.send('hi')).toBe('heard hi');
  expect(ann.sender).toBeUndefined();
  expect(JSON.stringify(ann.frames)).not.toMatch(/sender|"message"/);
  expect(gateway['Members']).toBeUndefined();
});

it('a member stops the answer and takes back its own messages, the owner all', async () => {
  model.setScript([{ hang: true }, { hang: true }, { text: 'fresh' }]);
  await serve();
  const ann = await connect('ann');
  const bob = await connect('bob', { sessionId: ann.sessionId, role: 'member' });
  const waiting = (frames: any[], n: number) => until(() => frames.filter((frame) => frame.status === 'accepted').length === n);
  const one = ann.send('one').catch(caught);
  await model.waitForRequests(1);
  const mine = [bob.send('two').catch(caught), bob.send('three').catch(caught)];
  await waiting(bob.frames, 2);
  const four = ann.send('four').catch(caught);
  await waiting(ann.frames, 2);
  expect(await bob.send('/stop all')).toBe('Stopped.');
  expect(await Promise.all([one, ...mine])).toEqual(['Cancelled.', 'Cancelled.', 'Cancelled.']);
  // What the owner asked is still answered.
  await model.waitForRequests(2);
  const five = bob.send('five').catch(caught);
  await waiting(bob.frames, 3);
  expect(await ann.send('/stop all')).toBe('Stopped.');
  expect(await Promise.all([four, five])).toEqual(['Cancelled.', 'Cancelled.']);
  expect(await bob.send('six')).toBe('fresh');
  expect(model.requests).toHaveLength(3);
});

it('keeps the session while a member is there, and the owner comes back to it', async () => {
  await serve({ sessionTimeout: 0 });
  const ann = await connect('ann');
  const { sessionId } = ann;
  const bob = await connect('bob', { sessionId, role: 'member' });
  await ann.send('one');
  ann.close();
  const session = gateway['sessions'].get(sessionId!)!;
  /** The gateway looks for sessions that nobody needs. */
  const beat = async () => {
    await until(() => Date.now() > session.leftAt);
    gateway['clients'].forEach((client) => (client.alive = true));
    gateway['onBeat']();
    return gateway.health().sessions;
  };
  await until(() => !session.client);
  expect(await beat()).toBe(1);
  expect(await bob.send('two')).toBe('heard one and two');
  await expect(connect('bob', { sessionId })).rejects.toMatchObject({ code: 'auth_unauthorized' }); // A member does not inherit it.
  const back = await connect('ann', { sessionId });
  await until(() => back.frames.find(final('heard one and two')));
  expect(talk(back.frames)).toEqual(['owner: one', 'heard one', 'member-2: two', 'heard one and two']);
  expect(await back.send('three')).toBe('heard one and two and three');
  back.close();
  await until(() => !session.client);
  expect(await beat()).toBe(1);
  bob.close();
  await until(() => !session.members!.clients().length);
  expect(await beat()).toBe(0);
});

it('a member comes back to its place, gets what it missed, and nothing runs twice', async () => {
  const release = hold();
  await serve();
  const ann = await connect('ann');
  const bob = await connect('bob', { sessionId: ann.sessionId, role: 'member' });
  const answer = bob.send('slow');
  await model.waitForRequests(1);
  const next = ann.send('next');
  (bob as any).socket.close(); // The network goes away in the middle of the turn.
  await until(() => !bob.isConnected);
  release();
  expect(await answer).toBe('heard slow');
  expect(await next).toBe('heard next');
  await until(() => bob.frames.find(final('heard next')));
  expect(bob.sender).toBe('member-2');
  expect(talk(bob.frames)).toEqual(['member-2: slow', 'heard slow', 'owner: next', 'heard next']);
  expect(model.requests).toHaveLength(2);
});

it('gives the place only to who has its key, also when all use one token', async () => {
  await serve({ authScopes: undefined, authToken: 'one' });
  const { sessionId: session_id } = await connect('one');
  const bob = await raw('one', { session_id, role: 'member' });
  const other = await raw('one', { session_id, role: 'member' });
  expect([bob.hello, other.hello]).toMatchObject([{ role: 'member', sender: 'member-2', features: { methods: ['message', 'leave', 'abort'] } }, { sender: 'member-3' }]);
  expect(bob.hello.member_key).not.toBe(other.hello.member_key);
  // The gateway may not have noticed yet that the old connection is gone.
  const closed = new Promise((resolve) => bob.socket.once('close', resolve));
  const back = await raw('one', { session_id, role: 'member', member_key: bob.hello.member_key });
  expect(back.hello.sender).toBe('member-2');
  expect(await closed).toBe(4000);
  // Somebody new does not get the name of who left.
  other.send({ type: 'leave' });
  await other.next((frame) => frame.type === 'left');
  expect((await raw('one', { session_id, role: 'member' })).hello.sender).toBe('member-4');
  other.send({ type: 'message', content: 'hi' });
  await other.next((frame) => frame.message === 'Not joined to any session');
});

it('keeps the requests of two members apart, also with the same id', async () => {
  await serve();
  const ann = await raw('ann', {});
  const { session_id } = ann.hello;
  const bob = await raw('bob', { session_id, role: 'member' });
  ann.send({ type: 'message', content: 'a', request_id: '1' });
  await ann.next(final('heard a'));
  bob.send({ type: 'message', content: 'b', request_id: '1' });
  await bob.next(final('heard a and b'));
  bob.send({ type: 'message', content: 'b', request_id: '1' });
  await bob.next((frame) => frame.status === 'duplicate');
  expect(bob.frames.filter((frame) => frame.status === 'final').map((frame) => [frame.sender, frame.request_id])).toEqual([['owner', '1'], ['member-2', '1']]);
  expect(ann.frames.some((frame) => frame.status === 'duplicate')).toBe(false);
  // Neither asked for the steps in between, now or when it comes back.
  const again = await raw('bob', { session_id, role: 'member', since: 0 });
  await until(() => again.frames.filter((frame) => frame.type === 'replay').length === 4);
  expect(JSON.stringify([ann.frames, bob.frames, again.frames])).not.toContain('token_stream","data');
  expect(model.requests).toHaveLength(2);
});

it('leaves no number out for those who did not ask for the steps, and keeps what a long answer to another would push out', async () => {
  await serve();
  const ann = await raw('ann', {});
  const { session_id } = ann.hello;
  const bob = await raw('bob', { session_id, role: 'member' });
  const cat = await connect('cat', { sessionId: session_id });
  bob.send({ type: 'message', content: 'a', request_id: '1' });
  for (const { next } of [ann, bob]) await next(final('heard a'));
  await until(() => cat.frames.find((frame) => frame.type === 'token_stream'));
  for (const { frames } of [ann, bob, cat]) expect(frames.filter((frame) => frame.cursor && frame.type !== 'hello_ok').map((frame) => frame.cursor)).toEqual([1, 2]);

  bob.socket.close();
  const session = gateway['sessions'].get(session_id)!;
  for (let i = 0; i < 1100; i++) gateway['stream'](session, 'token_stream' as any, { content: 'x' });
  ann.send({ type: 'message', content: 'b' });
  await ann.next(final('heard a and b'));
  const back = await raw('bob', { session_id, role: 'member', member_key: bob.hello.member_key, since: 2 });
  expect(back.hello.resync_required).toBeUndefined();
  await until(() => back.frames.filter((frame) => frame.type === 'replay').length === 2);
  expect(back.frames.filter((frame) => frame.type === 'replay').map(({ event }) => event.data.content)).toEqual(['b', 'heard a and b']);
});

describe('when another window of the same person took the place in between', () => {
  const swap = async () => {
    await serve();
    const { sessionId } = await connect('ann');
    const bob = await connect('bob', { sessionId, role: 'member' });
    const answers = [bob.send('slow').catch(caught), bob.send('later').catch(caught)];
    await model.waitForRequests(1);
    await until(() => bob.frames.filter((frame) => frame.status === 'accepted').length === 2);
    (bob as any).socket.close();
    await until(() => !gateway['sessions'].get(sessionId!)!.members!.clients().length);
    const window = await connect('bob', { sessionId, role: 'member' });
    expect(window.sender).toBe('member-2');
    await until(() => bob.sender === 'member-3');
    return { bob, window, answers };
  };

  it('runs its messages once', async () => {
    const release = hold();
    const { window, answers } = await swap();
    release();
    expect(await Promise.all(answers)).toEqual(['heard slow', 'heard later']);
    expect(await window.send('next')).toBe('heard next');
    expect(model.requests).toHaveLength(3);
  });

  it('takes back what it asked before', async () => {
    model.setScript([{ hang: true }, { text: 'too much' }]);
    const { bob, answers } = await swap();
    expect(await bob.send('/stop all')).toBe('Stopped.');
    expect(await Promise.all(answers)).toEqual(['Cancelled.', 'Cancelled.']);
    expect(model.requests).toHaveLength(1);
  });
});

it('takes a limited number of messages of each person that wait, and the others can still ask', async () => {
  const MAX_WAITING = 50;
  const release = hold();
  await serve();
  const ann = await raw('ann', {});
  const { session_id } = ann.hello;
  const bob = await raw('bob', { session_id, role: 'member' });
  const ask = (from: typeof bob, n: number) => from.send({ type: 'message', content: `${n}`, request_id: `${n}` });
  // The first is being answered, so it does not wait.
  for (let n = 0; n <= MAX_WAITING; n++) ask(bob, n);
  await until(() => bob.frames.filter((frame) => frame.status === 'accepted').length === MAX_WAITING + 1);
  ask(bob, 1000);
  expect(await bob.next((frame) => frame.type === 'error')).toMatchObject({ code: 'queue_full', request_id: '1000' });
  // Neither a new place nor a message that is there already changes that.
  const again = await raw('bob', { session_id, role: 'member' });
  ask(again, 1000);
  await again.next((frame) => frame.code === 'queue_full');
  ask(again, 1);
  expect(await again.next((frame) => frame.request_id === '1')).toMatchObject({ status: 'duplicate' });
  ask(ann, 1000);
  await ann.next((frame) => frame.status === 'accepted');
  release();
  await ann.next((frame) => frame.status === 'final' && frame.sender === 'owner');
  // What was refused is not remembered, so it can be sent again.
  ask(bob, 1000);
  expect(await bob.next((frame) => frame.status === 'final' && frame.request_id === '1000' && frame.sender === 'member-2')).toMatchObject({ content: 'heard 1000' });
});

it('gives nobody the place of another token, or more than its own token may do', async () => {
  await serve({ authScopes: { ...authScopes, bot: ['read', 'write'] } });
  const { session_id } = (await raw('ann', {})).hello;
  const bob = await raw('bob', { session_id, role: 'member' });
  const thief = await raw('bot', { session_id, role: 'member', member_key: bob.hello.member_key });
  expect(thief.hello).toMatchObject({ sender: 'member-3' });
  expect(thief.hello.member_key).not.toBe(bob.hello.member_key);
  expect(bob.socket.readyState).toBe(WebSocket.OPEN);
  thief.send({ type: 'server_reply', request_id: 'x', value: 'allow' });
  await thief.next((frame) => frame.required_scope === 'approvals');
  // The key does not help who only reads either.
  expect((await raw('cat', { session_id, role: 'member', member_key: bob.hello.member_key })).hello.type).toBe('hello_error');
  // Who goes on as a viewer no longer writes.
  bob.send({ type: 'hello', agent_id: 'helper', session_id, role: 'viewer' });
  await bob.next((frame) => frame.role === 'viewer');
  bob.send({ type: 'message', content: 'hi' });
  await bob.next((frame) => frame.code === 'read_only');
  expect(model.requests).toHaveLength(0);
});

it('drops a member that does not read, and the others do not wait for it', async () => {
  await serve();
  const ann = await connect('ann');
  const slow = await connect('bob', { sessionId: ann.sessionId, role: 'member', reconnect: false });
  const { socket } = gateway['sessions'].get(ann.sessionId!)!.members!.clients()[0];
  Object.defineProperty(socket, 'bufferedAmount', { value: 1e9 });
  expect(await ann.send('hi')).toBe('heard hi');
  await until(() => !slow.isConnected);
  expect(slow.frames).toEqual([]);
  await until(() => gateway['sessions'].get(ann.sessionId!)!.members!.clients().length === 0);
  expect(await ann.send('more')).toBe('heard hi and more');
});

it('takes no more members than it can serve', async () => {
  await serve();
  const ann = await connect('ann');
  const session_id = ann.sessionId;
  const members = await Promise.all(Array.from({ length: MAX_MEMBERS }, () => raw('bob', { session_id, role: 'member' })));
  expect(new Set(members.map(({ hello }) => hello.sender)).size).toBe(MAX_MEMBERS);
  expect((await raw('bob', { session_id, role: 'member' })).hello).toMatchObject({ code: 'rate_limited', next_step: 'wait_then_retry' });
  // One that is there is let in again, and somebody may still watch.
  expect((await raw('bob', { session_id, role: 'member', member_key: members[0].hello.member_key })).hello.sender).toBe(members[0].hello.sender);
  expect((await raw('cat', { session_id })).hello.role).toBe('viewer');
  members[1].socket.close();
  await until(() => gateway['sessions'].get(session_id!)!.members!.clients().length < MAX_MEMBERS);
  expect((await raw('bob', { session_id, role: 'member' })).hello.role).toBe('member');
});

it('a client changes between owner and member without being both', async () => {
  await serve();
  const ann = await raw('ann', {});
  const { session_id } = ann.hello;
  const hello = async (more: object) => {
    ann.frames.length = 0;
    ann.send({ type: 'hello', agent_id: 'helper', session_id, ...more });
    return (await ann.next((frame) => frame.type === 'hello_ok')).sender;
  };
  const session = gateway['sessions'].get(session_id)!;
  expect(await hello({ role: 'member' })).toBe('member-2');
  expect([session.client, session.members!.clients().length]).toEqual([undefined, 1]);
  expect(await hello({ role: 'member' })).toBe('member-2');
  expect(await hello({})).toBe('owner');
  expect(session.members!.clients()).toEqual([]);
  ann.send({ type: 'message', content: 'hi' });
  await ann.next(final('heard hi'));
  expect(ann.frames.filter(final('heard hi'))).toHaveLength(1);
});
