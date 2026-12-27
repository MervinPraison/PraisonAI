/** How a run of a team is watched, stopped, read back and repeated. Real HTTP, no model. */
import { startModelServer, type ModelScript, type ModelServer } from '../../helpers/http-model-server';
import { until } from '../../helpers/wait';
import { types } from 'node:util';
import { Agent } from '../../../src/agent/simple';
import { AgentTeam } from '../../../src/agent/team';
import { Task } from '../../../src/agent/types';
import { tool } from '../../../src/tools/decorator';
import { MemoryObservabilityAdapter, noopAdapter, setObservabilityAdapter } from '../../../src/observability';

// Jest's own `Error` hides Node's from the openai client, which then retries a request that was cancelled.
Object.defineProperty(Error, Symbol.hasInstance, {
  configurable: true,
  value(this: unknown, value: unknown) {
    if (Function.prototype[Symbol.hasInstance].call(this, value)) return true;
    return this === Error && (types.isNativeError(value) || value instanceof DOMException);
  },
});

let server: ModelServer;
const serve = async (script: ModelScript) => (server = await startModelServer(script));
const member = (name: string, over: object = {}) => new Agent({
  name, instructions: name, llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, ...over,
});
const quiet = { verbose: false };
const who = (body: any): string => body.messages[0].content.split('\n')[0];
const read = async (events: AsyncIterable<any>) => {
  const seen: any[] = [];
  for await (const event of events) seen.push(event);
  return seen;
};
const refuse = (name: string) => serve(({ body }) =>
  (who(body) === name ? { status: 400, error: { message: `${name} failed` } } : { text: `${who(body)} result`, delayMs: 20 }));

beforeEach(() => jest.spyOn(console, 'error').mockImplementation(() => undefined));
afterEach(async () => {
  jest.restoreAllMocks();
  await server?.close();
});

describe('streamEvents', () => {
  it('says which agent and task every piece belongs to', async () => {
    await serve((request) => {
      if (who(request.body) === 'ANN' && !request.toolMessages.length) return { tools: [{ name: 'lookup', args: { q: 'tea' } }] };
      return { chunks: [`${who(request.body)}-1 `, `${who(request.body)}-2`], gapMs: 5 };
    });
    const lookup = tool({ name: 'lookup', description: 'Look up', parameters: { type: 'object', properties: { q: { type: 'string' } } }, execute: async () => 'leaves' });
    const team = new AgentTeam({
      agents: [member('ANN', { tools: [lookup] }), member('BEN')],
      tasks: [{ name: 'research', description: 'Find' }, { name: 'write', description: 'Write' }],
      process: 'parallel', ...quiet,
    });
    const events = await read(team.streamEvents());

    for (const [taskId, agent, task] of [[0, 'ANN', 'research'], [1, 'BEN', 'write']] as const) {
      const own = events.filter((event) => event.taskId === taskId);
      expect(own.every((event) => event.agent === agent && event.task === task)).toBe(true);
      expect(own[0].type).toBe('task_start');
      expect(own[own.length - 1]).toMatchObject({ type: 'task_finish', status: 'completed', text: `${agent}-1 ${agent}-2` });
      expect(own.filter((event) => event.type === 'text').map((event) => event.delta).join('')).toBe(`${agent}-1 ${agent}-2`);
    }
    expect(events.filter((event) => event.type.startsWith('tool_'))).toMatchObject([
      { type: 'tool_call', name: 'lookup', args: { q: 'tea' }, agent: 'ANN', task: 'research' },
      { type: 'tool_result', name: 'lookup', ok: true, output: 'leaves', agent: 'ANN', task: 'research' },
    ]);
    expect(events[events.length - 1]).toMatchObject({
      type: 'finish', text: 'BEN-1 BEN-2', result: { status: 'completed', tasks: [{ name: 'research' }, { name: 'write' }] },
    });
  });

  it('delivers the first text while the task still runs', async () => {
    let release!: () => void;
    const held = new Promise<void>((resolve) => { release = resolve; });
    await serve(() => ({ chunks: (async function* () { yield 'early '; await held; yield 'late'; })() }));
    const events = new AgentTeam({ agents: [member('ANN')], tasks: ['go'], ...quiet }).streamEvents()[Symbol.asyncIterator]();
    let event = await events.next();
    while (event.value.type !== 'text') event = await events.next();
    expect(event.value).toMatchObject({ delta: 'early ', agent: 'ANN', taskId: 0 });
    release();
    while (!event.done) event = await events.next();
  });

  it('reports an answer that is written again', async () => {
    await serve([{ text: 'bad' }, { text: 'good' }]);
    const task = { name: 'poem', description: 'Write', guardrails: (output: any) => (output.raw === 'good' ? [true, output] : [false, 'too bland']) as [boolean, any] };
    const events = await read(new AgentTeam({ agents: [member('ANN')], tasks: [task], ...quiet }).streamEvents());
    expect(events.filter((event) => event.type !== 'text').map((event) => event.type)).toEqual(['task_start', 'task_retry', 'task_finish', 'finish']);
    expect(events.find((event) => event.type === 'task_retry')).toMatchObject({ attempt: 2, reason: 'too bland', task: 'poem' });
  });

  it('marks text that a guardrail of the agent may still withdraw, as the agent itself does', async () => {
    await serve([{ text: 'bad' }, { text: 'good' }, { text: 'plain' }]);
    const strict = member('ANN', { guardrails: (answer: string) => [answer !== 'bad', answer === 'bad' ? 'too bland' : answer], maxGuardrailRetries: 1 });
    const events = await read(new AgentTeam({ agents: [strict, member('BEN')], tasks: ['a', 'b'], ...quiet }).streamEvents());
    expect(events.filter((event) => event.type === 'text' || event.type === 'retry').map(({ type, provisional }) => [type, provisional]))
      .toEqual([['text', true], ['retry', undefined], ['text', true], ['text', undefined]]);
  });

  it('ends with the error and the answers that were finished', async () => {
    await refuse('BEN');
    const events = await read(new AgentTeam({ agents: ['ANN', 'BEN', 'CAT'].map((n) => member(n)), tasks: ['a', 'b', 'c'], ...quiet }).streamEvents());
    expect(events.filter((event) => event.type === 'task_finish')).toMatchObject([
      { status: 'completed', text: 'ANN result' }, { status: 'failed', text: '', error: expect.stringContaining('BEN failed') },
    ]);
    const last = events[events.length - 1];
    expect(last.error).toBeInstanceOf(Error);
    expect(last).toMatchObject({ type: 'error', result: { status: 'failed', tasks: [{ status: 'completed' }, { status: 'failed' }, { status: 'not started' }] } });
  });

  it('stops the team when the reader stops', async () => {
    await serve(() => ({ hang: true }));
    for await (const event of new AgentTeam({ agents: [member('ANN'), member('BEN')], tasks: ['a', 'b'], process: 'parallel', ...quiet }).streamEvents()) {
      if (event.type !== 'task_start' || event.taskId === 0) continue;
      await server.waitForRequests(2);
      break;
    }
    await server.waitForAborts(2);
  });
});

describe('cancelling', () => {
  it('reaches every agent, tool and handler at once, and starts nothing more', async () => {
    await serve((request) => (who(request.body) === 'BEN' ? { tools: [{ name: 'slow', args: {} }] } : { hang: true }));
    let handlerStopped = false;
    let working = 0;
    let toolSignal: AbortSignal | undefined;
    const slow = tool({ name: 'slow', description: 'Slow', parameters: { type: 'object', properties: {} }, execute: (_args: any, context: any) => { working++; toolSignal = context?.signal; return new Promise(() => undefined); } });
    const tasks = [
      new Task({ name: 'model', description: 'a', agent: member('ANN') }),
      new Task({ name: 'tool', description: 'b', agent: member('BEN', { tools: [slow] }) }),
      new Task({ name: 'handler', description: 'c', handler: (context: any) => { working++; context.signal.addEventListener('abort', () => { handlerStopped = true; }); return new Promise(() => undefined); } }),
    ];
    const after = new Task({ name: 'after', description: 'd', agent: member('DAN'), dependencies: tasks });
    const stop = new AbortController();
    const run = new AgentTeam({ tasks: [...tasks, after], process: 'parallel', ...quiet }).start(undefined, { signal: stop.signal });
    run.catch(() => undefined);
    await server.waitForRequests(2);
    await until(() => working === 2);

    stop.abort();
    const error: any = await run.catch((e) => e);
    // The model, the tool and the handler never end: that the run ends is the proof.
    await server.waitForAborts(1);

    expect(handlerStopped).toBe(true);
    expect(toolSignal?.aborted).toBe(true);
    expect(error).toMatchObject({ name: 'AbortError', code: 'CANCELLED', teamResult: { status: 'cancelled' } });
    expect(error.teamResult.tasks.map((task: any) => task.status)).toEqual(['cancelled', 'cancelled', 'cancelled', 'not started']);
    expect(tasks.map((task) => task.status)).toEqual(['cancelled', 'cancelled', 'cancelled']);
    expect(server.requests).toHaveLength(2);
    // The caller asked for this, so no agent reports it as a failure.
    expect((console.error as jest.Mock).mock.calls).toEqual([]);
  });

  it('keeps the answers that were ready, and the team can run again', async () => {
    let open = false;
    await serve(({ body }) => (who(body) === 'BEN' && !open ? { hang: true } : { text: `${who(body)} result` }));
    const team = new AgentTeam({ agents: [member('ANN'), member('BEN')], tasks: ['a', 'b'], ...quiet });
    const stop = new AbortController();
    const run = team.start(undefined, { signal: stop.signal, returnResult: true });
    await server.waitForRequests(2);
    stop.abort();
    expect(await run).toEqual({
      status: 'cancelled', text: 'ANN result', error: 'The request was cancelled.',
      tasks: [
        { id: 0, name: 'task_1', agent: 'ANN', status: 'completed', result: 'ANN result' },
        { id: 1, name: 'task_2', agent: 'BEN', status: 'cancelled', result: '' },
      ],
    });
    open = true;
    expect(await team.start()).toEqual(['ANN result', 'BEN result']);
  });

  it('an answer that arrives after the cancel is dropped', async () => {
    await serve([]);
    let finish!: (answer: string) => void;
    const onTaskComplete = jest.fn();
    const task = new Task({ name: 'late', description: 'x', handler: () => new Promise<string>((resolve) => { finish = resolve; }) });
    const next = jest.fn(() => 'next');
    const stop = new AbortController();
    const run = new AgentTeam({ tasks: [task, { name: 'next', handler: next }], hooks: { onTaskComplete }, ...quiet }).start(undefined, { signal: stop.signal });
    await until(() => finish);
    stop.abort();
    await expect(run).rejects.toMatchObject({ code: 'CANCELLED' });
    finish('late answer');
    await new Promise((resolve) => setTimeout(resolve, 10));
    expect([task.status, task.result, onTaskComplete.mock.calls.length, next.mock.calls.length]).toEqual(['cancelled', null, 0, 0]);
  });

  it('ends the trace of the run, also when a handler or a reviewer does not stop', async () => {
    await serve(() => ({ text: 'an answer' }));
    const adapter = new MemoryObservabilityAdapter();
    setObservabilityAdapter(adapter);
    try {
      let begun = false;
      const never = () => { begun = true; return new Promise<any>(() => undefined); };
      for (const task of [{ description: 'a', handler: never }, { description: 'a', agent: member('ANN'), guardrails: never }]) {
        adapter.clear();
        begun = false;
        const stop = new AbortController();
        const run = new AgentTeam({ tasks: [task], ...quiet }).start(undefined, { signal: stop.signal });
        const cancelled = expect(run).rejects.toMatchObject({ code: 'CANCELLED' });
        await until(() => begun);
        stop.abort();
        await cancelled;
        await until(() => adapter.getAllTraces()[0].status !== 'running');
        const [trace] = adapter.getAllTraces();
        expect(trace.status).toBe('cancelled');
        expect(trace.spans.filter((span) => span.status === 'running')).toEqual([]);
      }
    } finally {
      setObservabilityAdapter(noopAdapter);
    }
  });

  it('does not start with a signal that was aborted before', async () => {
    await serve([{ text: 'x' }]);
    const team = new AgentTeam({ agents: [member('ANN')], tasks: ['a'], ...quiet });
    await expect(team.start(undefined, { signal: AbortSignal.abort() })).rejects.toMatchObject({ name: 'AbortError' });
    expect(server.requests).toHaveLength(0);
  });

  it("stops the wait before a retry, and a member's own signal still counts", async () => {
    await serve(() => ({ text: 'never good enough' }));
    const stop = new AbortController();
    const waiting = new AgentTeam({ tasks: [new Task({ description: 'a', agent: member('ANN'), retryDelay: 60 })], hooks: { completionChecker: () => false }, ...quiet });
    const run = waiting.start(undefined, { signal: stop.signal });
    await server.waitForRequests(1);
    setTimeout(() => stop.abort(), 20);
    await expect(run).rejects.toMatchObject({ code: 'CANCELLED' });

    server.setScript(() => ({ hang: true }));
    const own = new AbortController();
    const members = new AgentTeam({ agents: [member('ANN', { signal: own.signal })], tasks: ['a'], ...quiet });
    const other = members.start(undefined, { signal: new AbortController().signal });
    await server.waitForRequests(2);
    own.abort();
    await expect(other).rejects.toMatchObject({ code: 'CANCELLED' });
  });

  it('stops the manager and the planner too', async () => {
    await serve(() => ({ hang: true }));
    for (const config of [{ process: 'hierarchical', managerLlm: 'gpt-4o-mini' }, { planning: 'gpt-4o-mini' }] as const) {
      process.env.OPENAI_BASE_URL = server.url;
      process.env.OPENAI_API_KEY = 'test';
      const before = server.requests.length;
      const stop = new AbortController();
      const run = new AgentTeam({ agents: [member('ANN')], tasks: ['a'], ...config, ...quiet }).start(undefined, { signal: stop.signal });
      run.catch(() => undefined);
      await server.waitForRequests(before + 1);
      stop.abort();
      await expect(run).rejects.toMatchObject({ code: 'CANCELLED' });
      await server.waitForAborts(before + 1);
    }
  });
});

describe('a task that fails', () => {
  const names = ['ANN', 'BEN', 'CAT'];

  it('leaves the answers of the tasks beside it, on the original error', async () => {
    await refuse('BEN');
    const tasks = names.map((name) => new Task({ name, description: name, agent: member(name) }));
    const report = new Task({ name: 'report', description: 'report', agent: member('DAN'), dependencies: [tasks[1]] });
    const error: any = await new AgentTeam({ tasks: [...tasks, report], process: 'parallel', ...quiet }).start().catch((e) => e);
    expect(error.status).toBe(400);
    expect(error.teamResult.tasks).toMatchObject([
      { name: 'ANN', status: 'completed', result: 'ANN result' },
      { name: 'BEN', status: 'failed', result: '', error: expect.stringContaining('BEN failed') },
      { name: 'CAT', status: 'completed', result: 'CAT result' },
      { name: 'report', status: 'failed', error: expect.stringContaining('depends on') },
    ]);
    expect([...tasks, report].map((task) => task.status)).toEqual(['completed', 'failed', 'completed', 'failed']);
    // Loggers and error reporters turn errors into JSON.
    expect(() => JSON.stringify(error)).not.toThrow();
  });

  it.each(['sequential', 'parallel'] as const)('returnResult returns the state of every task (%s)', async (process) => {
    await refuse('BEN');
    const result = await new AgentTeam({ agents: names.map((n) => member(n)), tasks: names, process, ...quiet }).start(undefined, { returnResult: true });
    expect(result).toMatchObject({ status: 'failed', error: expect.stringContaining('BEN failed') });
    expect(result.tasks.map((task) => task.status)).toEqual(['completed', 'failed', process === 'parallel' ? 'completed' : 'not started']);
  });

  it('is visible in the result when the run was told to go on', async () => {
    await refuse('BEN');
    const tasks = names.map((name) => ({ description: name, agent: member(name), onError: 'continue' as const }));
    const result = await new AgentTeam({ tasks, ...quiet }).start(undefined, { returnResult: true });
    expect(result).toMatchObject({ status: 'failed', text: 'CAT result' });
    expect(result.error).toBeUndefined();
    expect(result.tasks[1]).toMatchObject({ status: 'failed', error: expect.stringContaining('BEN failed') });
  });
});

describe('an answer that does not fit the schema of its task', () => {
  const outputJson = { type: 'object', properties: { n: { type: 'integer' } }, required: ['n'] };

  it('is asked for again, with the reason, before the task fails', async () => {
    await serve([{ text: 'not JSON' }, { text: '{"n":1}' }]);
    const events = await read(new AgentTeam({ tasks: [{ description: 'count', agent: member('ANN'), outputJson }], ...quiet }).streamEvents());
    expect(events.find((event) => event.type === 'task_retry')).toMatchObject({ attempt: 2, reason: expect.stringContaining('does not fit') });
    expect(events[events.length - 1]).toMatchObject({ type: 'finish', text: '{"n":1}' });
    expect(JSON.stringify(server.requests[1].body.messages)).toContain('Rejected output: not JSON');
  });

  it('fails the task when no try fits', async () => {
    await serve(() => ({ text: 'not JSON' }));
    const task = new Task({ description: 'count', agent: member('ANN'), outputJson, maxRetries: 2 });
    await expect(new AgentTeam({ tasks: [task], ...quiet }).start()).rejects.toMatchObject({
      code: 'INVALID_OUTPUT', partialText: 'not JSON', teamResult: { status: 'failed' },
    });
    expect([server.requests.length, task.status]).toEqual([2, 'failed']);
  });
});

describe('a manager that fails', () => {
  const managed = (reply: ModelScript, execution?: object) => serve(reply).then(() => {
    process.env.OPENAI_BASE_URL = server.url;
    process.env.OPENAI_API_KEY = 'test';
    return new AgentTeam({ agents: [member('ANN')], tasks: ['a', 'b'], process: 'hierarchical', managerLlm: 'gpt-4o-mini', execution, ...quiet });
  });
  const pick = (task: number) => JSON.stringify({ task_id: task, agent_name: 'ANN', action: 'execute' });
  const isManager = (body: any) => JSON.stringify(body.messages).includes('current status of all tasks');

  it('ends the run with the reason, and keeps what was done', async () => {
    let asked = 0;
    const team = await managed(({ body }) => {
      if (!isManager(body)) return { text: 'ANN result' };
      return asked++ === 0 ? { text: pick(0) } : { status: 401, error: { message: 'key refused' } };
    });
    const error: any = await team.start().catch((e) => e);
    expect(error.message).toMatch(/manager of the team failed.*key refused/i);
    expect(error.cause).toBeDefined();
    expect(error.teamResult.tasks).toMatchObject([{ status: 'completed', result: 'ANN result' }, { status: 'not started' }]);
  });

  it.each([['prose', 'Sure, I will start.', /not the requested JSON/], ['a task that is not there', pick(9), /does not exist/]])('answers with %s', async (_what, text, reason) => {
    await expect((await managed(() => ({ text }))).start()).rejects.toThrow(reason);
  });

  it('running out of rounds is not a success', async () => {
    jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    const team = await managed(({ body }) => ({ text: isManager(body) ? pick(0) : 'ANN result' }), { maxIter: 2 });
    expect(await team.start(undefined, { returnResult: true })).toMatchObject({ status: 'failed', error: expect.stringContaining('limit of 2 rounds') });
  });
});

describe('Task objects that already ran', () => {
  const count = () => {
    let asked = 0;
    return serve(({ body }) => ({ text: `${who(body)} ${++asked}`, delayMs: 10 }));
  };

  it('keep their answer in a new team, unless it asks for a rerun', async () => {
    await count();
    const task = new Task({ name: 'a', description: 'a', agent: member('ANN') });
    const run = (options?: object) => new AgentTeam({ tasks: [task], ...quiet }).start(undefined, options);
    expect(await run()).toEqual(['ANN 1']);
    expect(await run()).toEqual(['ANN 1']);
    expect(await run({ rerun: true })).toEqual(['ANN 2']);
    expect(task.result).toMatchObject({ raw: 'ANN 2' });
  });

  it('give every overlapping rerun its own answers', async () => {
    await serve(({ body }) => {
      const prompt = body.messages[body.messages.length - 1].content;
      return { text: `${who(body)} for ${/Context: (\w+)/.exec(prompt)![1]}`, delayMs: prompt.includes('u0') ? 25 : 5 };
    });
    const first = new Task({ name: 'a', description: 'a', agent: member('ANN') });
    const tasks = [first, new Task({ name: 'b', description: 'b', agent: member('BEN'), dependencies: [first] })];
    const users = Array.from({ length: 10 }, (_, i) => `u${i}`);
    const answers = await Promise.all(users.map((user) => new AgentTeam({ tasks, ...quiet }).start(user, { rerun: true })));
    expect(answers).toEqual(users.map((user) => [`ANN for ${user}`, `BEN for ${user}`]));
    for (const { body } of server.requests.filter((request) => who(request.body) === 'BEN')) {
      const [, user, input] = /Context: (\w+)[\s\S]*Here is the input: ANN for (\w+)/.exec(body.messages[body.messages.length - 1].content)!;
      expect(input).toBe(user);
    }
    expect(first.result).toMatchObject({ raw: 'ANN for u0' });
  });
});
