/**
 * `AgentTeam({ execution: { maxBudget } })`: one cost limit for all model calls of a run.
 *
 * A local server reports 1,000 input and 750 output tokens for each answer of `gpt-4o-mini`:
 * $0.0006 at the prices of MODEL_PRICING.
 */
process.env.PRAISONAI_PARITY_SILENT = '1';

import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { startModelServer, type ModelScript, type ModelServer, type ScriptedReply } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';
import { AgentTeam, type AgentTeamConfig } from '../../../src/agent/team';
import { resolveTeamExecution } from '../../../src/agent/team-options';
import { Task } from '../../../src/agent/types';
import type { TeamEvent, TeamResult } from '../../../src/agent/team-run';
import { handoff } from '../../../src/agent/handoff';
import { BudgetExceededError } from '../../../src/tools/registry/types';
import { Logger } from '../../../src/utils/logger';

const CALL = 0.0006;
const USAGE = { prompt: 1000, completion: 750 };
const servers: ModelServer[] = [];
let home: string;
const savedHome = process.env.PRAISONAI_HOME;

const paid = (reply: ScriptedReply): ScriptedReply => ({ usage: USAGE, ...reply });

async function serve(script: ModelScript = () => ({ text: 'done' })): Promise<ModelServer> {
  const server = await startModelServer(async (request, index) => paid(typeof script === 'function' ? await script(request, index) : script[index]));
  servers.push(server);
  return server;
}

const member = (server: ModelServer, name: string, extra: object = {}) => new Agent({
  name, instructions: `You are ${name}.`, llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, stream: false, verbose: false, ...extra,
});

function teamOf(server: ModelServer, maxBudget: number, extra: Partial<AgentTeamConfig> = {}): AgentTeam {
  return new AgentTeam({
    agents: [member(server, 'Ann')], tasks: ['one', 'two', 'three'], verbose: false, execution: { maxBudget }, ...extra,
  });
}

const statuses = (result: { tasks: { status: string }[] }) => result.tasks.map(({ status }) => status);
const lastPrompt = (request: { messages: any[] }) => String(request.messages[request.messages.length - 1].content);

beforeEach(() => { process.env.PRAISONAI_HOME = home = mkdtempSync(join(tmpdir(), 'team-budget-')); });
afterEach(async () => {
  jest.restoreAllMocks();
  await Promise.all(servers.splice(0).map((server) => server.close()));
  if (savedHome === undefined) delete process.env.PRAISONAI_HOME;
  else process.env.PRAISONAI_HOME = savedHome;
  rmSync(home, { recursive: true, force: true });
});

describe('stop', () => {
  test('the call that crosses the limit counts, the next one is not sent', async () => {
    const server = await serve();
    const result = await teamOf(server, 0.0005).start(undefined, { returnResult: true });

    expect(server.requests).toHaveLength(1);
    expect(statuses(result)).toEqual(['completed', 'failed', 'not started']);
    expect(result.status).toBe('failed');
    expect(result.text).toBe('done');
    expect(result.error).toBe("Team 'AgentTeam' exceeded budget: $0.0006 >= $0.0005");
    expect(result.usage).toEqual({ tokensIn: 1000, tokensOut: 750, cost: expect.closeTo(CALL, 10), llmCalls: 1 });
  });

  test('start() throws the BudgetExceededError with what was finished', async () => {
    const server = await serve();
    const error = await teamOf(server, 0.0005, { name: 'Desk' }).start().catch((e) => e);

    expect(error).toBeInstanceOf(BudgetExceededError);
    expect(error).toMatchObject({ limit: 0.0005, budgetType: 'cost', agentName: 'Desk' });
    expect(error.used).toBeCloseTo(CALL, 10);
    expect(statuses(error.teamResult)).toEqual(['completed', 'failed', 'not started']);
  });

  test('a task that would go on after an error does not go on over the limit', async () => {
    const server = await serve();
    const ann = member(server, 'Ann');
    const tasks = ['one', 'two', 'three'].map((description) => new Task({ name: description, description, agent: ann, onError: 'continue' } as any));
    const result = await teamOf(server, 0.0005, { agents: [ann], tasks }).start(undefined, { returnResult: true });
    expect(statuses(result)).toEqual(['completed', 'failed', 'not started']);
    expect(server.requests).toHaveLength(1);
  });

  test('a run that ends within the limit, or with the call that reaches it, is completed', async () => {
    const server = await serve();
    const result = await teamOf(server, 3 * CALL - 1e-9).start(undefined, { returnResult: true });
    expect(result).toMatchObject({ status: 'completed', usage: { llmCalls: 3 } });
    expect(result.error).toBeUndefined();
  });

  test('no limit: nothing is stopped and the result has no usage', async () => {
    const server = await serve();
    for (const maxBudget of [0, undefined]) {
      const result = await teamOf(server, maxBudget as number).start(undefined, { returnResult: true });
      expect(result.status).toBe('completed');
      expect(result).not.toHaveProperty('usage');
    }
  });

  test('parallel tasks finish the request they have begun, and no further one', async () => {
    const server = await serve((request) => (request.toolMessages.length ? { text: 'done' } : { tools: [{ name: 'look', args: {} }] }));
    const look = jest.fn(() => 'seen');
    const agents = ['Ann', 'Bob', 'Cid'].map((name) => member(server, name, {
      tools: [{ type: 'function', function: { name: 'look', description: 'look', parameters: { type: 'object', properties: {} } } }], toolFunctions: { look },
    }));
    const result = await teamOf(server, 0.0005, { agents, process: 'parallel' }).start(undefined, { returnResult: true });
    expect(server.requests).toHaveLength(3);
    expect(statuses(result)).toEqual(['failed', 'failed', 'failed']);
    expect(result.usage).toMatchObject({ llmCalls: 3 });
    expect(result.error).toMatch(/^Team 'AgentTeam' exceeded budget/);
  });

  test('a parallel task that waits for another one is refused', async () => {
    const server = await serve();
    const ann = member(server, 'Ann');
    const first = new Task({ name: 'first', description: 'first', agent: ann } as any);
    const second = new Task({ name: 'second', description: 'second', agent: ann, dependencies: [first] } as any);
    const result = await teamOf(server, 0.0005, { agents: [ann], tasks: [first, second], process: 'parallel' }).start(undefined, { returnResult: true });
    expect(statuses(result)).toEqual(['completed', 'failed']);
    expect(server.requests).toHaveLength(1);
  });
});

describe('what counts', () => {
  const manager = (request: { body: any }) => JSON.stringify(request.body).includes('manager_task');

  test('the manager of a hierarchical team', async () => {
    const server = await serve((request) => (manager(request) ? { text: '{"task_id": 0, "agent_name": "Ann", "action": "execute"}' } : { text: 'done' }));
    const result = await teamOf(server, 0.0005, { process: 'hierarchical', managerLlm: 'gpt-4o-mini' }).start(undefined, { returnResult: true });
    // The manager spends it all, so the task that it chose is not begun.
    expect(server.requests).toHaveLength(1);
    expect(statuses(result)).toEqual(['failed', 'not started', 'not started']);
    expect(result.error).toMatch(/exceeded budget: \$0\.0006/);

    server.requests.length = 0;
    const next = await teamOf(server, 0.0011, { process: 'hierarchical', managerLlm: 'gpt-4o-mini' }).start(undefined, { returnResult: true });
    expect(server.requests).toHaveLength(2);
    expect(statuses(next)).toEqual(['completed', 'not started', 'not started']);
    expect(next.error).toMatch(/exceeded budget: \$0\.0012/);
  });

  test('the planner', async () => {
    const server = await serve(() => ({ text: JSON.stringify({ name: 'p', steps: [{ description: 'a', agent: 'Ann' }, { description: 'b', agent: 'Ann' }] }) }));
    const team = teamOf(server, 0.0005, { planning: { llm: 'gpt-4o-mini', autoApprove: true } as any });
    const result = await team.start(undefined, { returnResult: true });
    expect(server.requests).toHaveLength(1);
    expect(result.error).toMatch(/exceeded budget/);
    expect(result.usage).toMatchObject({ llmCalls: 1 });
  });

  test('the judge of a guardrail: an answer that cannot be judged any more is not a rejected one', async () => {
    const server = await serve();
    const ann = member(server, 'Ann');
    const task = new Task({ name: 'one', description: 'one', agent: ann, guardrail: 'It is polite', maxRetries: 0, onError: 'continue' } as any);
    const result = await teamOf(server, 0.0005, { agents: [ann], tasks: [task, 'two'] }).start(undefined, { returnResult: true });
    expect(server.requests).toHaveLength(1);
    expect(result.error).toMatch(/^Team 'AgentTeam' exceeded budget/);
    expect(result.tasks[0]).toMatchObject({ status: 'failed', result: '', error: expect.stringMatching(/exceeded budget/) });
  });

  test('reflection, and the guardrail of an agent', async () => {
    const server = await serve();
    for (const extra of [{ reflection: true }, { guardrails: 'It is polite' }]) {
      server.requests.length = 0;
      const result = await teamOf(server, 0.0005, { agents: [member(server, 'Ann', extra)], tasks: ['one'] }).start(undefined, { returnResult: true });
      expect(server.requests).toHaveLength(1);
      expect(result.error).toMatch(/^Team 'AgentTeam' exceeded budget/);
    }
  });

  test('agents that a task is handed to', async () => {
    const server = await serve((request) => (request.toolNames.length && !request.toolMessages.length
      ? { tools: [{ name: request.toolNames[0], args: { message: 'help' } }] } : { text: 'done' }));
    const bob = member(server, 'Bob');
    const ann = member(server, 'Ann', { handoffs: [handoff({ agent: bob })] });
    const result = await teamOf(server, 0.0011, { agents: [ann], tasks: ['one'] }).start(undefined, { returnResult: true });
    expect(server.requests).toHaveLength(2);
    expect(result.usage).toMatchObject({ llmCalls: 2 });
    expect(result.error).toMatch(/exceeded budget: \$0\.0012/);
  });

  test.each([[0.0005, 1, 'Outer'], [undefined, 0.0005, 'Inner']])('a team inside a team counts for both (%s, %s)', async (outer, inner, name) => {
    const server = await serve();
    const inside = teamOf(server, inner, { name: 'Inner' });
    const task = new Task({ name: 'both', description: 'both', handler: async () => (await inside.start()).join() } as any);
    const result = await teamOf(server, outer as number, { name: 'Outer', tasks: [task, 'after'] }).start(undefined, { returnResult: true });
    // One of the inner team, refused on its second.
    expect(result.tasks[0].error).toMatch(new RegExp(`^Team '${name}' exceeded budget`));
    expect(server.requests).toHaveLength(1);
    if (outer) expect(result.usage).toMatchObject({ llmCalls: 1 });
  });

  test('an agent that makes its calls elsewhere is not begun over the limit, and is named when it cannot be counted', async () => {
    const warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue();
    const server = await serve();
    const execute = jest.fn(async () => 'from afar');
    const far = new Agent({ name: 'Far', instructions: 'x', backend: { execute }, verbose: false } as any);
    const result = await teamOf(server, 0.0005, { agents: [far, member(server, 'Ann'), far] }).start(undefined, { returnResult: true });
    expect(statuses(result)).toEqual(['completed', 'completed', 'failed']);
    expect(execute).toHaveBeenCalledTimes(1);
    expect(warn).toHaveBeenCalledWith(expect.stringMatching(/the backend of Far did not report its tokens/));
  });
});

describe('providers and streams', () => {
  const PROVIDERS = {
    openai: (server: ModelServer) => ({ llm: 'gpt-4o-mini', baseURL: server.url }),
    anthropic: (server: ModelServer) => ({ llm: 'anthropic/claude-haiku-5-5', baseURL: server.url }),
    google: (server: ModelServer) => ({ llm: 'google/gemini-2.0-flash', baseURL: server.geminiUrl }),
  };
  test.each(Object.keys(PROVIDERS).flatMap((name) => [[name, false], [name, true]] as const))('%s, stream: %s', async (name, stream) => {
    const server = await serve();
    const agent = member(server, 'Ann', { ...PROVIDERS[name as keyof typeof PROVIDERS](server), stream });
    const events: TeamEvent[] = [];
    const team = teamOf(server, 0.0001, { agents: [agent] });
    for await (const event of team.streamEvents()) events.push(event);
    const last = events[events.length - 1];
    if (last.type !== 'error') throw new Error(`ended with ${last.type}`);
    expect(server.requests).toHaveLength(1);
    expect(last.error).toBeInstanceOf(BudgetExceededError);
    expect(statuses(last.result)).toEqual(['completed', 'failed', 'not started']);
    expect(last.result.usage).toMatchObject({ tokensIn: 1000, tokensOut: 750, llmCalls: 1 });
  });

  test('a model without a known price counts at the default price, and that is said once', async () => {
    const warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue();
    const server = await serve();
    const team = () => teamOf(server, 0.002, { agents: [member(server, 'Ann', { llm: 'house-model-7' })] });
    const result = await team().start(undefined, { returnResult: true });
    expect(server.requests).toHaveLength(1);
    expect(result.usage!.cost).toBeCloseTo(0.0025, 10);
    await team().start(undefined, { returnResult: true });
    expect(warn.mock.calls.filter(([text]) => /The price of house-model-7 is not known/.test(text))).toHaveLength(1);
  });

  test.each([false, true])('a server that reports no tokens is named (stream: %s)', async (stream) => {
    const warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue();
    const model = `mute-${stream}`;
    const frame = (delta: object, finish: string | null) => `data: ${JSON.stringify({ choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`;
    const fetch = async () => (stream
      ? new Response(`${frame({ content: 'ok' }, null)}${frame({}, 'stop')}data: [DONE]\n\n`, { headers: { 'content-type': 'text/event-stream' } })
      : new Response(JSON.stringify({ choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }] }), { headers: { 'content-type': 'application/json' } }));
    const agent = new Agent({ name: 'Ann', instructions: 'x', llm: model, apiKey: 'k', baseURL: 'http://mute.test/v1', fetch: fetch as any, stream, verbose: false });
    const team = new AgentTeam({ agents: [agent], tasks: ['one', 'two'], verbose: false, execution: { maxBudget: 0.0001 } });
    let result: TeamResult | undefined;
    if (stream) for await (const event of team.streamEvents()) result = 'result' in event ? event.result : result;
    else result = await team.start(undefined, { returnResult: true });
    expect(result).toMatchObject({ status: 'completed', usage: { llmCalls: 0, cost: 0 } });
    expect(warn.mock.calls.filter(([text]) => text.startsWith(`${model} did not report its tokens`))).toHaveLength(1);
  });
});

describe('each run counts its own', () => {
  test('two runs in a row start from zero', async () => {
    const server = await serve();
    const team = teamOf(server, 2 * CALL + 1e-9, { tasks: ['one', 'two'] });
    for (let run = 0; run < 2; run++) {
      const result = await team.start(undefined, { returnResult: true });
      expect(result).toMatchObject({ status: 'completed', usage: { llmCalls: 2 } });
    }
  });

  test('runs that overlap, of one team started twice at once and beside a team and an agent without a limit', async () => {
    const server = await serve();
    const ann = member(server, 'Ann');
    const limited = teamOf(server, 0.0011, { agents: [ann] });
    const free = new AgentTeam({ agents: [ann], tasks: ['a', 'b', 'c', 'd'], verbose: false });
    const [first, second, other] = await Promise.all([
      limited.start('x', { returnResult: true }), limited.start('y', { returnResult: true }), free.start(undefined, { returnResult: true }),
      member(server, 'Solo').chat('hi'), ann.run('hi'),
    ]);
    for (const result of [first, second]) {
      expect(statuses(result)).toEqual(['completed', 'completed', 'failed']);
      expect(result.usage).toMatchObject({ llmCalls: 2 });
    }
    expect(other.status).toBe('completed');
    expect(server.requests).toHaveLength(2 + 2 + 4 + 2);
  });

  test('tasks that depend on each other, in a team that is started twice at once', async () => {
    const server = await serve((request) => ({ text: `answer to ${lastPrompt(request).split('\n')[0]}` }));
    const ann = member(server, 'Ann');
    const make = (name: string, extra = {}) => new Task({ name, description: name, agent: ann, ...extra } as any);
    const first = make('first');
    const team = teamOf(server, 1, { agents: [ann], tasks: [first, make('middle'), make('last', { context: [first] })] });
    const results = await Promise.all([team.start('x', { returnResult: true }), team.start('y', { returnResult: true })]);
    for (const result of results) expect(result).toMatchObject({ status: 'completed', usage: { llmCalls: 3 } });
    const last = server.requests.map(lastPrompt).filter((prompt) => prompt.startsWith('last'));
    expect(last).toHaveLength(2);
    for (const prompt of last) expect(prompt).toContain('Here is the input: answer to first');
  });

  test('what a run left behind is not refused once the run is over', async () => {
    const server = await serve();
    let later!: () => void;
    const wait = new Promise<void>((resolve) => { later = resolve; });
    const solo = member(server, 'Solo');
    let left!: Promise<string>;
    const task = new Task({ name: 'leave', description: 'x', handler: async () => { left = wait.then(() => solo.chat('hi')); return 'left'; } } as any);
    const result = await teamOf(server, 0.0005, { tasks: [task, 'one', 'two'] }).start(undefined, { returnResult: true });
    expect(statuses(result)).toEqual(['completed', 'completed', 'failed']);
    later();
    expect(await left).toBe('done');
    expect(result.usage).toMatchObject({ llmCalls: 1 });
  });

  test('a cancelled run says what it has used', async () => {
    const server = await serve((_, index) => (index === 0 ? { text: 'done' } : { hang: true }));
    const abort = new AbortController();
    const running = teamOf(server, 1).start(undefined, { returnResult: true, signal: abort.signal });
    await server.waitForRequests(2);
    abort.abort();
    const result = await running;
    expect(statuses(result)).toEqual(['completed', 'cancelled', 'not started']);
    expect(result.usage).toMatchObject({ llmCalls: 1 });
  });
});

describe('a run that goes on from a checkpoint', () => {
  test('goes on counting', async () => {
    const server = await serve();
    const first = teamOf(server, 0.0011);
    expect(statuses(await first.start('x', { returnResult: true }))).toEqual(['completed', 'completed', 'failed']);
    expect(await first.saveSessionState('desk')).toBe(true);

    server.requests.length = 0;
    const same = teamOf(server, 0.0011);
    await same.restoreSessionState('desk');
    // Saved again before it has gone on: the checkpoint keeps what was spent.
    await same.saveSessionState('desk');
    const refused = await same.start(undefined, { returnResult: true });
    expect(server.requests).toHaveLength(0);
    expect(statuses(refused)).toEqual(['completed', 'completed', 'failed']);
    expect(refused.usage).toMatchObject({ llmCalls: 2 });

    const raised = teamOf(server, 0.005);
    await raised.restoreSessionState('desk');
    const done = await raised.start(undefined, { returnResult: true });
    expect(server.requests).toHaveLength(1);
    expect(done).toMatchObject({ status: 'completed', usage: { llmCalls: 3, tokensIn: 3000 } });
    // The next run is a new one.
    expect((await raised.start('x', { returnResult: true })).usage).toMatchObject({ llmCalls: 3 });
  });

  test.each([['x', true], ['another input', false]])('starts from zero when every task runs again (%s, rerun: %s)', async (content, rerun) => {
    const server = await serve();
    const first = teamOf(server, 0.0011);
    await first.start('x', { returnResult: true });
    await first.saveSessionState('desk');
    const next = teamOf(server, 1);
    await next.restoreSessionState('desk');
    const result = await next.start(content, { returnResult: true, rerun });
    expect(result).toMatchObject({ status: 'completed', usage: { llmCalls: 3 } });
  });
});

describe('onBudgetExceeded', () => {
  test("'warn' logs and goes on", async () => {
    const warn = jest.spyOn(Logger, 'warn').mockResolvedValue();
    const server = await serve();
    const result = await teamOf(server, 0, { execution: ['fast', { max_budget: 0.0011, on_budget_exceeded: 'warn' }] as any }).start(undefined, { returnResult: true });
    expect(result).toMatchObject({ status: 'completed', usage: { llmCalls: 3 } });
    expect(warn.mock.calls.map(([text]) => text).filter((text) => text.startsWith('[budget]'))).toEqual([
      '[budget] team AgentTeam: $0.0012 exceeded $0.0011 budget', '[budget] team AgentTeam: $0.0018 exceeded $0.0011 budget',
    ]);
  });

  test('a function is called with the cost and the limit, and one that throws does not end the run', async () => {
    const error = jest.spyOn(Logger, 'error').mockResolvedValue();
    const server = await serve();
    const onBudgetExceeded = jest.fn(() => { throw new Error('mine'); });
    const result = await teamOf(server, 0, { execution: { maxBudget: 0.0011, onBudgetExceeded } }).start(undefined, { returnResult: true });
    expect(result.status).toBe('completed');
    expect(onBudgetExceeded.mock.calls).toEqual([[expect.closeTo(2 * CALL, 10), 0.0011], [expect.closeTo(3 * CALL, 10), 0.0011]]);
    expect(error).toHaveBeenCalledWith('Error in onBudgetExceeded callback: mine');
  });
});

describe('the setting', () => {
  test('is read in both spellings, and checked as for an agent', () => {
    expect(resolveTeamExecution({ max_budget: 0.5 })).toEqual({ maxIter: 10, maxRetries: 5, maxBudget: 0.5, onBudgetExceeded: 'stop' });
    expect(resolveTeamExecution(['fast', { maxBudget: 1, onBudgetExceeded: 'warn' }])).toEqual({ maxIter: 5, maxRetries: 2, maxBudget: 1, onBudgetExceeded: 'warn' });
    expect(resolveTeamExecution({ maxBudget: 0 })).toEqual({ maxIter: 10, maxRetries: 5 });
    for (const maxBudget of [-1, NaN, Infinity, '0.5']) expect(() => new AgentTeam({ agents: [], execution: { maxBudget } as any })).toThrow(TypeError);
    expect(() => resolveTeamExecution({ maxBudget: 1, onBudgetExceeded: 'halt' })).toThrow(/Invalid onBudgetExceeded/);
  });

  test('an unknown field is named', () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation();
    delete process.env.PRAISONAI_PARITY_SILENT;
    try {
      resolveTeamExecution({ max_iter: 3, maxBudgt: 1 });
    } finally {
      process.env.PRAISONAI_PARITY_SILENT = '1';
    }
    expect(warn).toHaveBeenCalledTimes(1);
    expect(warn).toHaveBeenCalledWith('[praisonai] AgentTeam.execution: nothing reads maxBudgt. Valid fields: maxIter, maxRetries, maxBudget, onBudgetExceeded');
  });
});

describe('where the runtime has no AsyncLocalStorage at hand', () => {
  const runWithout = async (hooks: () => Promise<unknown>) => {
    const server = await serve();
    let result: any;
    const { getBuiltinModule } = process as any;
    (process as any).getBuiltinModule = undefined;
    try {
      await jest.isolateModulesAsync(async () => {
        jest.doMock('../../../src/utils/node-builtin', () => ({ nodeBuiltin: hooks }));
        const { Agent: OtherAgent } = await import('../../../src/agent/simple');
        const { AgentTeam: OtherTeam } = await import('../../../src/agent/team');
        const ann = new OtherAgent({ name: 'Ann', instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, stream: false, verbose: false });
        result = await new OtherTeam({ agents: [ann], tasks: ['one', 'two'], verbose: false, execution: { maxBudget: 0.0005 } }).start(undefined, { returnResult: true });
      });
    } finally {
      (process as any).getBuiltinModule = getBuiltinModule;
      jest.dontMock('../../../src/utils/node-builtin');
    }
    return { server, result };
  };

  test('Node 18: it is imported', async () => {
    const { result } = await runWithout(() => import('node:async_hooks'));
    expect(statuses(result)).toEqual(['completed', 'failed']);
  });

  test('a browser: the run says so and sends nothing', async () => {
    const { server, result } = await runWithout(async () => { throw new Error('no such module'); });
    expect(server.requests).toHaveLength(0);
    expect(result.error).toMatch(/needs AsyncLocalStorage.*Set maxBudget on each Agent instead/);
  });
});
