/** `maxExecutionTime`, and cancelling, end a run at once whatever it is waiting for. Over a real local server. */
import { startModelServer, type ModelScript, type ModelServer } from '../../helpers/http-model-server';
import { getEventListeners } from 'node:events';
import { Agent, type SimpleAgentConfig } from '../../../src/agent/simple';
import { AgentTeam } from '../../../src/agent/team';
import { Task as TeamTask } from '../../../src/agent/types';
import { handoff } from '../../../src/agent/handoff';
import { RunOutcome } from '../../../src/agent/run-outcome';
import { resetObservabilityAdapter, setObservabilityAdapter } from '../../../src/observability';
import { MemoryObservabilityAdapter } from '../../../src/observability/adapters/memory';
import { createSubagentTool } from '../../../src/tools/subagent';
import { tool } from '../../../src/tools/decorator';
import { Workflow } from '../../../src/workflows';
import { alarm, sleep, until, type Alarm } from '../../helpers/wait';

const PATHS = [['openai', 'gpt-4o-mini'], ['another provider', 'nvidia-nim/meta/llama-3']] as const;
const LIMIT = 0.06;
/** Puts the time limit in the hands of the test, where a slow start would use it up. */
let limit: Alarm | undefined;
const holdLimit = () => (limit = alarm(LIMIT * 1000));

let server: ModelServer;
let quiet: jest.SpyInstance[];
beforeAll(async () => {
  process.env.NVIDIA_API_KEY = 'test';
  // The first use of a provider loads it, which would count toward the first limit.
  server = await startModelServer(() => ({ text: 'ok' }));
  for (const [, llm] of PATHS) await agentWith({ llm }).chat('warm up');
  await server.close();
});
beforeEach(async () => {
  server = await startModelServer();
  quiet = (['log', 'warn', 'error'] as const).map((l) => jest.spyOn(console, l).mockImplementation(() => undefined));
});
afterEach(async () => {
  limit?.restore();
  limit = undefined;
  quiet.forEach((spy) => spy.mockRestore());
  await server.close();
});

const agentWith = (config: Partial<SimpleAgentConfig> = {}, script?: ModelScript) => {
  if (script) server.setScript(script);
  return new Agent({ name: 'Ann', instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false, ...config });
};
const named = (name: string, execute: (args: any, context?: any) => unknown, more: object = {}) =>
  tool({ name, description: name, parameters: { type: 'object', properties: {} }, execute: execute as any, ...more });
const hangs: ModelScript = () => ({ hang: true });
const outOfTime = { name: 'InterruptedError', code: 'TIME_LIMIT', message: expect.stringMatching(/Ann reached its time limit of 0\.06 s/) };

describe('maxExecutionTime', () => {
  it.each(PATHS.flatMap(([path, llm]) => [[path, llm, false], [path, llm, true]] as const))(
    'stops a model that does not answer, and keeps nothing of the turn (%s, %s, stream: %s)', async (_, llm, stream) => {
      const agent = agentWith({ llm, stream, maxExecutionTime: LIMIT }, hangs);
      const time = holdLimit();
      const run = expect(agent.chat('go')).rejects.toMatchObject(outOfTime);
      await server.waitForRequests(1);
      await time.ring();
      await run; // The model never answers: that it ends is the proof.
      expect(agent.lastStopReason).toBe('timeout');
      expect(agent.getHistory()).toEqual([]);
      await server.waitForAborts(1);
      expect(server.requests).toHaveLength(1);
      // Each turn has its own time.
      server.setScript([{ text: 'quick' }]);
      expect(await agent.chat('again')).toBe('quick');
      expect(agent.lastStopReason).toBe('completed');
    });

  it.each(PATHS)('is one limit for all steps of the turn, not one for each (%s)', async (_, llm) => {
    const time = holdLimit();
    let ran = 0;
    const agent = agentWith({ llm, maxExecutionTime: LIMIT, tools: [named('step', () => (++ran < 3 ? ran : new Promise(() => undefined)))] },
      () => ({ tools: [{ name: 'step', args: {} }] }));
    const run = expect(agent.chat('go')).rejects.toMatchObject(outOfTime);
    await until(() => ran === 3);
    expect(time.started).toBe(1);
    await time.ring();
    await run;
  });

  it('gives the text that had arrived', async () => {
    const time = holdLimit();
    const agent = agentWith({ stream: true, maxExecutionTime: LIMIT }, () => ({ chunks: (async function* () { yield 'Hel'; yield 'lo '; await new Promise(() => undefined); })() }));
    const events: any[] = [];
    let text = '';
    for await (const event of agent.streamEvents('go')) {
      events.push(event);
      if (event.type !== 'text') continue;
      text += event.delta;
      if (text === 'Hello ') await time.ring();
    }
    expect(events[events.length - 1]).toMatchObject({ type: 'error', error: outOfTime });
    expect(events[events.length - 1].error.partialText).toBe('Hello ');
  });

  it('ends the wait before a retry, and is not itself retried', async () => {
    const time = holdLimit();
    const agent = agentWith({ maxExecutionTime: LIMIT, retry: { maxRetries: 3, baseDelay: 300, maxDelay: 300 } }, () => ({ status: 503 }));
    const run = expect(agent.chat('go')).rejects.toMatchObject(outOfTime);
    await server.waitForRequests(1);
    // 300 s and at most half of that on top; a request has 600 s.
    await until(() => (setTimeout as unknown as jest.Mock).mock.calls.some(([, ms]) => ms >= 300_000 && ms <= 450_000), 'the wait before a retry');
    await time.ring();
    await run;
    expect(server.requests).toHaveLength(1);
  });

  it('is fatal with errorsAsNull too, as in Python', async () => {
    const agent = agentWith({ maxExecutionTime: LIMIT }, hangs);
    await expect(agent.chat('go', undefined, undefined, { errorsAsNull: true })).rejects.toMatchObject(outOfTime);
  });

  it('says cancelled, not timeout, when the caller was first', async () => {
    const stop = new AbortController();
    const agent = agentWith({ maxExecutionTime: 5 }, hangs);
    const run = agent.chat('go', undefined, stop.signal);
    await server.waitForRequests(1);
    stop.abort();
    await expect(run).rejects.toMatchObject({ name: 'AbortError' });
    expect(agent.lastStopReason).toBe('cancelled');
    expect(getEventListeners(stop.signal, 'abort')).toHaveLength(0);
  });

  it('takes 0 for no limit and refuses what is not a time', async () => {
    expect(await agentWith({ maxExecutionTime: 0 }, [{ text: 'ok', delayMs: 20 }]).chat('go')).toBe('ok');
    for (const wrong of [-1, NaN, '5']) expect(() => agentWith({ maxExecutionTime: wrong as any })).toThrow(/maxExecutionTime/);
  });

  it('is a failure in a trace and a hard timeout as an outcome', async () => {
    const adapter = new MemoryObservabilityAdapter();
    setObservabilityAdapter(adapter);
    try {
      const error = await agentWith({ maxExecutionTime: LIMIT }, hangs).chat('go').catch((e) => e);
      expect(RunOutcome.fromException(error).reason).toBe('hard_timeout');
      const spans = adapter.getAllTraces().flatMap((trace) => trace.spans);
      expect(spans.find((span) => span.kind === 'agent')).toMatchObject({ status: 'failed' });
    } finally {
      resetObservabilityAdapter();
    }
  });
});

describe('an agent that ran out of its own time is not run again', () => {
  const isSlow = (messages: any[]) => /^SLOW/.test(messages[0].content);
  /** Ann hangs; the others answer with what they were told. */
  const script: ModelScript = ({ messages, toolMessages, toolNames }) => {
    if (isSlow(messages)) return { hang: true };
    if (toolMessages.length) return { text: toolMessages.map((m) => m.content).join('|') };
    return toolNames.length ? { tools: [{ name: toolNames[0], args: { input: 'x' } }] } : { text: 'fine' };
  };
  const slow = () => agentWith({ instructions: 'SLOW', maxExecutionTime: LIMIT }, script);
  const slowRequests = () => server.requests.filter((r) => isSlow(r.messages)).length;
  /** Lets Ann's time run out once the model has her question. */
  const whenSlow = async <T>(run: Promise<T>): Promise<T> => {
    await until(slowRequests);
    await limit!.ring();
    return run;
  };
  beforeEach(() => { holdLimit(); });
  const eager = { toolConfig: { retryPolicy: { maxAttempts: 3, initialDelay: 0.001 } } };

  it.each([
    ['handoff', () => ({ handoffs: [handoff({ agent: slow() })] })],
    ['subagent', () => ({ tools: [createSubagentTool(slow()) as any] })],
  ])('as a %s: the model is told once', async (_, given) => {
    const agent = agentWith({ name: 'Bob', ...eager, ...given() }, script);
    expect(await whenSlow(agent.chat('go'))).toMatch(/Error: Agent Ann reached its time limit/);
    expect(slowRequests()).toBe(1);
    expect(agent.lastStopReason).toBe('completed');
  });

  it('as a step of a workflow: the step fails', async () => {
    const flow = new Workflow('w').addStep({ name: 'one', onError: 'retry', maxRetries: 3, execute: () => slow().chat('go') } as any);
    const { results } = await whenSlow(flow.run('x'));
    expect(results[0]).toMatchObject({ status: 'failed', error: outOfTime });
    expect(slowRequests()).toBe(1);
  });

  it('as a member of a team: its task fails, the run is not cancelled', async () => {
    const member = slow();
    const other = agentWith({ name: 'Bob' }, script);
    const team = new AgentTeam({
      agents: [member, other], verbose: false,
      tasks: [
        new TeamTask({ name: 'a', description: 'a', agent: member, onError: 'continue' } as any),
        new TeamTask({ name: 'b', description: 'b', agent: other } as any),
      ],
    } as any);
    const result: any = await whenSlow(team.start(undefined, { returnResult: true } as any));
    expect(result.status).toBe('failed');
    expect(result.tasks.map((t: any) => t.status)).toEqual(['failed', 'completed']);
    expect(result.tasks[0].error).toMatch(/time limit/);
    expect(slowRequests()).toBe(1);
  });
});

describe('parts of a turn that do not look at a signal', () => {
  /** Ends only when the test says so, which is after the run has ended. */
  let release: () => void;
  let released: Promise<void>;
  beforeEach(() => { released = new Promise((resolve) => { release = resolve; }); });
  let begun = false;
  beforeEach(() => { begun = false; });
  const late = <T>(value: T) => () => { begun = true; return released.then(() => value); };
  /** The turn is where it should be ended. */
  const atWork = async (requests: number) => {
    await server.waitForRequests(requests);
    await until(() => begun);
  };
  const answers: ModelScript = () => ({ text: 'ok' });
  const parts: Array<[string, () => Partial<SimpleAgentConfig>, ModelScript, number]> = [
    ['a hook', () => ({ hooks: { agent_start: late(undefined) } as any }), answers, 0],
    ['a memory search', () => ({ memory: { search: late([]), add: async () => undefined } as any }), answers, 0],
    ['the planner', () => { begun = true; return { planning: true }; }, hangs, 1],
    ['a guardrail', () => ({ guardrails: late({ status: 'passed' }) as any }), answers, 1],
    ['a managed backend', () => ({ backend: { execute: late('late') } as any }), answers, 0],
    ['a plain function', () => ({ tools: [async function look() { begun = true; await released; return 1; }] }), () => ({ tools: [{ name: 'look', args: {} }] }), 1],
  ];

  it.each(parts)('%s: the time limit', async (_, config, script, requests) => {
    const time = holdLimit();
    const agent = agentWith({ ...config(), maxExecutionTime: LIMIT }, script);
    const run = expect(agent.chat('go')).rejects.toMatchObject(outOfTime);
    await atWork(requests);
    await time.ring();
    await run;
    release();
    await sleep(30);
    // What was left behind sends nothing, and does not change how the turn ended.
    expect(server.requests).toHaveLength(requests);
    expect(agent.lastStopReason).toBe('timeout');
    expect(agent.getHistory()).toEqual([]);
  });

  it.each(parts)('%s: cancelling', async (_, config, script, requests) => {
    const agent = agentWith(config(), script);
    const stop = new AbortController();
    const run = expect(agent.chat('go', undefined, stop.signal)).rejects.toMatchObject({ name: 'AbortError' });
    await atWork(requests);
    stop.abort();
    await run;
    release();
    await sleep(30);
    expect(server.requests).toHaveLength(requests);
    expect(agent.lastStopReason).toBe('cancelled');
  });

  it('a run that was cancelled before it starts does nothing', async () => {
    let hooked = 0;
    const agent = agentWith({ hooks: { agent_start: () => { hooked++; } } as any }, answers);
    await expect(agent.chat('go', undefined, AbortSignal.abort())).rejects.toMatchObject({ name: 'AbortError' });
    expect([hooked, server.requests.length, agent.lastStopReason]).toEqual([0, 0, 'cancelled']);
  });

  it('stops the model request of a subagent when the run is cancelled, or its own time is up', async () => {
    const child = () => agentWith({ name: 'child' });
    const parent = (config: object) => agentWith({ tools: [createSubagentTool(child(), config) as any] },
      ({ toolNames, toolMessages }) => (toolMessages.length ? { text: 'done' } : toolNames.length ? { tools: [{ name: 'child', args: { input: 'q' } }] } : { hang: true }));
    const stop = new AbortController();
    const run = parent({}).chat('go', undefined, stop.signal);
    await server.waitForRequests(2);
    stop.abort();
    await expect(run).rejects.toMatchObject({ name: 'AbortError' });
    await server.waitForAborts(1);
    expect(await parent({ timeout: 30 }).chat('go')).toBe('done');
    await server.waitForAborts(2);
  });
});
