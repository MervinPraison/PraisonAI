/** `agent.run()`, and what a run says about itself with `returnOutcome`. Over a real local server. */
import { startModelServer, type ModelScript, type ModelServer, type ScriptedReply } from '../../helpers/http-model-server';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { Agent, type AgentRunOptions, type SimpleAgentConfig } from '../../../src/agent/simple';
import { RunOutcome } from '../../../src/agent/run-outcome';
import { MemoryDbAdapter } from '../../../src/db';
import { openaiCompatible } from '../../../src/openai-compatible';
import { PraisonAIRuntime, RuntimeResult } from '../../../src/runtime';

const usage = { prompt: 100, completion: 20 };
const ONE_CALL = { tokensIn: 100, tokensOut: 20, llmCalls: 1 };
const TWO_CALLS = { tokensIn: 200, tokensOut: 40, llmCalls: 2 };
const weather = ({ city }: { city: string }): string => `Sunny in ${city}`;
const TOOL_TURN: ScriptedReply[] = [
  { text: 'Let me look.', tools: [{ name: 'weather', args: { city: 'Paris' }, id: 'c1' }], usage },
  { text: 'It is sunny.', usage },
];
const outcome = { returnOutcome: true } as const;

/** `test` as on Node 18, which gives AsyncLocalStorage only to an import (`missing`: as in a browser, which has none). */
async function withoutBuiltins(test: (Fresh: typeof Agent) => Promise<void>, missing = true): Promise<void> {
  const own = Object.getOwnPropertyDescriptor(process, 'getBuiltinModule');
  Object.defineProperty(process, 'getBuiltinModule', { value: undefined, configurable: true, writable: true });
  if (missing) jest.doMock('../../../src/utils/node-builtin', () => ({ nodeBuiltin: async () => { throw new Error('no such module'); } }));
  try {
    await jest.isolateModulesAsync(async () => test((await import('../../../src/agent/simple')).Agent));
  } finally {
    if (own) Object.defineProperty(process, 'getBuiltinModule', own);
    else delete (process as any).getBuiltinModule;
    jest.dontMock('../../../src/utils/node-builtin');
  }
}

let server: ModelServer;
let stdout: jest.SpyInstance;
beforeEach(async () => {
  server = await startModelServer();
  for (const level of ['log', 'warn', 'error'] as const) jest.spyOn(console, level).mockImplementation(() => undefined);
  stdout = jest.spyOn(process.stdout, 'write').mockImplementation(() => true);
});
afterEach(async () => { jest.restoreAllMocks(); await server.close(); });

const PATHS: Array<[string, () => SimpleAgentConfig['llm']]> = [
  ['an OpenAI model name', () => 'gpt-4o-mini'],
  ['a model of another provider', () => openaiCompatible('m', { apiKey: 'test', baseURL: server.url }) as SimpleAgentConfig['llm']],
];
const agentWith = (config: Partial<SimpleAgentConfig> = {}, script?: ModelScript) => {
  if (script) server.setScript(script);
  return new Agent({ name: 'Ann', instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false, ...config });
};
const question = (body: any): string => [...body.messages].reverse().find((m: any) => m.role === 'user').content;

describe('agent.run()', () => {
  it('prints nothing and does not stream, on an agent that does both', async () => {
    const agent = agentWith({ output: 'verbose', stream: true }, () => ({ text: 'Four.' }));
    expect(await agent.run('2 + 2?')).toBe('Four.');
    expect(server.requests[0].stream).toBe(false);
    expect(stdout).not.toHaveBeenCalled();
    expect(console.log).not.toHaveBeenCalled();
    expect(agent.getHistory()).toHaveLength(2);

    expect(await agent.run('2 + 2?', { stream: true })).toBe('Four.');
    expect(server.requests[1].stream).toBe(true);
    expect(stdout).not.toHaveBeenCalled();

    expect(await agent.start('2 + 2?')).toBe('Four.');
    expect(stdout).toHaveBeenCalled();
  });

  it('runs the instructions without a prompt, takes the options of start(), and rejects as it does', async () => {
    const agent = agentWith({ instructions: 'Say hi' }, [{ text: 'hi' }, { text: 'hi' }, { status: 401, error: { message: 'bad key' } }]);
    await agent.run();
    expect(question(server.requests[0].body)).toBe('Say hi');
    await agent.run('After {{previous}}', { previousResult: 'one', temperature: 0.3 });
    expect(question(server.requests[1].body)).toBe('After one');
    expect(server.requests[1].body.temperature).toBe(0.3);
    await expect(agent.run('go')).rejects.toThrow('bad key');
  });

  it('still saves the answer where the agent saves its answers', async () => {
    const dir = mkdtempSync(join(process.cwd(), '.run-test-'));
    try {
      await agentWith({ output: { outputFile: join(dir, 'answer.txt'), verbose: true } }, [{ text: 'kept' }]).run('go');
      expect(readFileSync(join(dir, 'answer.txt'), 'utf8')).toBe('kept');
      expect(stdout).not.toHaveBeenCalled();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('returnOutcome', () => {
  describe.each(PATHS)('with %s', (_name, model) => {
    let llm: SimpleAgentConfig['llm'];
    beforeEach(() => { llm = model(); });

    it.each([false, true])('says what a run did (stream: %s)', async (stream) => {
      const agent = agentWith({ llm, tools: [weather] }, () => ({ text: 'Hello.', usage }));
      await agent.chat('hi');
      server.setScript(TOOL_TURN);
      const run = await agent.run('Weather?', { ...outcome, stream });
      expect(run).toBeInstanceOf(RunOutcome);
      expect(run).toMatchObject({ succeeded: true, reason: 'completed', stopReason: 'completed', output: 'It is sunny.', text: 'It is sunny.', error: undefined });
      expect(run.steps).toEqual([
        { step: 1, text: 'Let me look.', toolCalls: [{ callId: 'c1', name: 'weather', args: { city: 'Paris' }, ok: true, output: 'Sunny in Paris' }], finishReason: 'tool_calls' },
        { step: 2, text: 'It is sunny.', toolCalls: [], finishReason: 'stop' },
      ]);
      expect(run.messages).toEqual(agent.getHistory().slice(2));
      expect(run.messages.map(({ role }) => role)).toEqual(['user', 'assistant', 'tool', 'assistant']);
      expect(run.usage).toMatchObject(TWO_CALLS);
      expect(run.usage.cost).toBeCloseTo(agent.totalCost * 2 / 3, 10);
      expect(run.durationMs).toBeGreaterThanOrEqual(0);
      expect(agent.costSummary.llmCalls).toBe(3);
    });

    it('counts an answer that no tool came before as one step', async () => {
      const run = await agentWith({ llm }, [{ text: 'Hi.', usage }]).chat('hi', outcome);
      expect(run.steps).toEqual([{ step: 1, text: 'Hi.', toolCalls: [], finishReason: 'stop' }]);
      expect(run.usage).toMatchObject(ONE_CALL);
    });

    it('says which tool failed; the run itself did not', async () => {
      const broken = { name: 'weather', description: 'w', parameters: { type: 'object', properties: {} }, execute: async () => { throw new Error('no network'); } };
      const run = await agentWith({ llm, tools: [broken] }, TOOL_TURN).start('Weather?', outcome);
      expect(run.succeeded).toBe(true);
      expect(run.steps[0].toolCalls).toEqual([{ callId: 'c1', name: 'weather', args: { city: 'Paris' }, ok: false, output: 'Error: no network' }]);
    });

    it('tells a run that used up its steps by its stop reason, as Python does', async () => {
      const agent = agentWith({ llm, tools: [weather], maxIterations: 1 }, TOOL_TURN);
      const run = await agent.run('Weather?', outcome);
      expect(run).toMatchObject({ reason: 'completed', stopReason: 'max_steps', text: 'It is sunny.' });
      expect(run.steps).toHaveLength(2);
      expect(agent.lastStopReason).toBe('max_steps');
    });

    it('gives the error of the provider', async () => {
      const agent = agentWith({ llm, tools: [weather] }, [TOOL_TURN[0], { status: 400, error: { message: 'too many tools' } }]);
      const run = await agent.run('Weather?', outcome);
      expect(run).toMatchObject({ succeeded: false, reason: 'failed', stopReason: 'error', output: undefined, text: '', error: expect.stringContaining('too many tools') });
      expect(run.cause).toBeInstanceOf(Error);
      // What was done before counts, and is not part of the conversation.
      expect(run.steps).toMatchObject([{ toolCalls: [{ ok: true }] }]);
      expect(run.usage).toMatchObject(ONE_CALL);
      expect(run.messages.map(({ role }) => role)).toEqual(['user', 'assistant', 'tool']);
      expect(agent.getHistory()).toEqual([]);
    });

    it('gives the text that had arrived when the time was up', async () => {
      const agent = agentWith({ llm, stream: true }, () => ({ text: 'ok' }));
      await agent.chat('warm up');
      const slow = agentWith({ llm, maxExecutionTime: 0.2 }, () => ({ chunks: ['Hel', ...Array(40).fill('lo ')], gapMs: 20 }));
      const run = await slow.run('go', { ...outcome, stream: true });
      expect(run).toMatchObject({ succeeded: false, reason: 'hard_timeout', stopReason: 'timeout', error: expect.stringContaining('time limit') });
      expect(`Hel${'lo '.repeat(40)}`.startsWith(run.text)).toBe(true);
      expect(slow.lastStopReason).toBe('timeout');
    });
  });

  it('does not reject when it is cancelled, and says which tool was at work', async () => {
    const stop = new AbortController();
    const waits = { name: 'waits', description: 'w', parameters: { type: 'object', properties: {} }, execute: () => { stop.abort(); return new Promise(() => undefined); } };
    const agent = agentWith({ tools: [waits] }, [{ tools: [{ name: 'waits', id: 'c1' }], usage }]);
    const run = await agent.run('go', { ...outcome, signal: stop.signal });
    expect(run).toMatchObject({ succeeded: false, reason: 'cancelled', stopReason: 'cancelled', error: expect.stringMatching(/cancelled|aborted/) });
    expect(run.steps).toEqual([{ step: 1, text: '', toolCalls: [{ callId: 'c1', name: 'waits', args: {}, ok: false, output: '' }], finishReason: 'tool_calls' }]);
    expect(run.usage).toMatchObject(ONE_CALL);
    // Cancelled before it began.
    expect(await agent.run('go', { ...outcome, signal: stop.signal })).toMatchObject({ reason: 'cancelled', steps: [], usage: { llmCalls: 0 } });
  });

  it.each(['pre_tool_call', 'post_tool_call'])('stays as it is, and tells no event, when a %s hook goes on after the cancel', async (hook) => {
    const stop = new AbortController();
    let goOn!: () => void;
    const held = new Promise<void>((resolve) => { goOn = resolve; });
    // Returns nothing to go on with: from a `pre_` hook that blocks the call.
    const agent = agentWith({ tools: [weather], hooks: { [hook]: async () => { stop.abort(); await held; return null; } } }, TOOL_TURN);
    const events: string[] = [];
    const run = await agent.start('go', undefined, undefined, stop.signal, ({ type }) => events.push(type), outcome as any) as unknown as RunOutcome;
    const steps = JSON.stringify(run.steps);
    expect(events).toEqual(['tool_call']);
    goOn();
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect([JSON.stringify(run.steps), events]).toEqual([steps, ['tool_call']]);
  });

  it.each([
    ['withheld', { finish: 'content_filter' }, 'refused', ''],
    ['withheld in part', { text: 'Well,', finish: 'content_filter' }, 'content_filtered', 'Well,'],
    ['cut before it began', { finish: 'length' }, 'length_truncated', ''],
    ['cut', { text: 'Once upon', finish: 'length' }, 'length_truncated', 'Once upon'],
  ])('names an answer that was %s', async (_what, reply, reason, text) => {
    const run = await agentWith({}, [{ ...reply, usage }]).run('go', outcome);
    expect(run).toMatchObject({ succeeded: false, reason, text, usage: ONE_CALL });
    expect(run.output).toBe(text || undefined);
  });

  it('names it also when the part that is there does not fit the schema', async () => {
    const run = await agentWith({}, [{ text: '{"sk', finish: 'content_filter', usage }]).run('go', { ...outcome, output: { type: 'object', properties: { sky: { type: 'string' } } } });
    expect(run).toMatchObject({ succeeded: false, reason: 'refused', stopReason: 'content_filtered', text: '{"sk' });
  });

  it('has the reason refused when a model declines to answer in a schema', async () => {
    const said = { body: { choices: [{ index: 0, message: { role: 'assistant', content: null, refusal: 'I cannot help.' }, finish_reason: 'stop' }], usage: { prompt_tokens: 100, completion_tokens: 20, total_tokens: 120 } } };
    const run = await agentWith({}, [said]).run('go', { ...outcome, output: { type: 'object', properties: { sky: { type: 'string' } } } });
    expect(run).toMatchObject({ succeeded: false, reason: 'refused', text: 'I cannot help.', cause: { code: 'REFUSED' }, steps: [{ text: 'I cannot help.' }] });
    // Without a schema the words are the answer.
    expect(await agentWith({}, [said]).run('go', outcome)).toMatchObject({ reason: 'completed', output: 'I cannot help.' });
  });

  it('has a step for an answer that ended the run, and none for a request that failed', async () => {
    const spent = await agentWith({ maxBudget: 0.01 }, [{ text: 'a long answer', usage: { prompt: 100, completion: 90000 } }]).run('go', outcome);
    expect(spent).toMatchObject({ reason: 'failed', text: 'a long answer', usage: { llmCalls: 1 }, steps: [{ step: 1, text: 'a long answer', toolCalls: [] }] });
    const cut = await agentWith({}, [{ finish: 'length', usage }]).run('go', outcome);
    expect(cut).toMatchObject({ reason: 'length_truncated', usage: { llmCalls: 1 }, steps: [{ step: 1, text: '' }] });
    const failed = await agentWith({}, [{ status: 401, error: { message: 'bad key' } }]).run('go', outcome);
    expect(failed).toMatchObject({ reason: 'failed', steps: [] });
  });

  it('has a step for each answer that reflection had written again', async () => {
    let written = 0;
    const agent = agentWith({ reflection: { minIterations: 1, maxIterations: 2 } }, ({ body }) => (
      /Reflect on your/.test(question(body)) ? { text: '{"reflection":"meh","satisfactory":"no"}' } : { text: `v${++written}` }));
    const run = await agent.run('go', outcome);
    expect(run.output).toBe('v2');
    expect(run.steps.map(({ step, text }) => [step, text])).toEqual([[1, 'v1'], [2, 'v2']]);
    expect(run.usage.llmCalls).toBe(4);
  });

  it('tells each answer that a guardrail sent back, and does not return a blocked one', async () => {
    const guard = async (content: string) => (content === 'good' ? { status: 'passed' as const } : { status: 'failed' as const, message: 'not good' });
    const agent = agentWith({ guardrails: [guard], maxGuardrailRetries: 1 }, [{ text: 'bad', usage }, { text: 'good', usage }]);
    const run = await agent.run('go', outcome);
    expect(run).toMatchObject({ succeeded: true, output: 'good', usage: TWO_CALLS });
    expect(run.steps.map(({ text }) => text)).toEqual(['bad', 'good']);
    expect(run.messages).toEqual(agent.getHistory());

    server.setScript([{ text: 'bad', usage }, { text: 'worse', usage }]);
    const blocked = await agent.run('go', outcome);
    expect(blocked).toMatchObject({ succeeded: false, reason: 'failed', stopReason: 'error', text: '', error: expect.stringContaining('not good') });
    expect(blocked.steps.map(({ text }) => text)).toEqual(['bad', 'worse']);
    expect(agent.lastStopReason).toBe('error');
  });

  it.each([
    ['with AsyncLocalStorage', true, (test: (Fresh: typeof Agent) => Promise<void>) => test(Agent)],
    ['with AsyncLocalStorage of an import (Node 18)', true, (test: (Fresh: typeof Agent) => Promise<void>) => withoutBuiltins(test, false)],
    ['without it', false, withoutBuiltins],
  ])('keeps runs of one agent that overlap apart, %s', async (_name, stores, within) => {
    await within(async (Fresh) => {
      let release!: () => void;
      const held = new Promise<void>((resolve) => { release = resolve; });
      server.setScript(async ({ body, toolMessages }) => {
        const n = Number(question(body).slice(1));
        if (toolMessages.length === 0) return { tools: [{ name: 'weather', args: { city: `c${n}` }, id: 'call_0' }], usage: { prompt: n, completion: n } };
        if (n === 1) await held; // the first ends last
        else setTimeout(release, 30);
        return { text: `a${n}`, usage: { prompt: 10 * n, completion: n } };
      });
      const agent = new Fresh({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false, tools: [weather] });
      const runs = await Promise.all([1, 2, 3].map((n) => agent.run(`q${n}`, outcome)));
      for (const [i, run] of runs.entries()) {
        const n = i + 1;
        expect(run.output).toBe(`a${n}`);
        expect(run.steps).toMatchObject([{ toolCalls: [{ args: { city: `c${n}` }, output: `Sunny in c${n}` }] }, { text: `a${n}` }]);
        expect(run.messages).toHaveLength(4);
        // Not known is better than wrong.
        expect(run.usage.tokensIn).toBe(stores ? 11 * n : NaN);
        expect(run.usage.tokensOut).toBe(stores ? 2 * n : NaN);
      }
      expect(agent.costSummary).toMatchObject({ tokensIn: 66, llmCalls: 6 });
      server.setScript([{ text: 'alone', usage }]);
      expect((await agent.run('q4', outcome)).usage).toMatchObject(ONE_CALL);
    });
  });

  it('knows the usage of a run that also reports it, without AsyncLocalStorage', async () => {
    await withoutBuiltins(async (Fresh) => {
      server.setScript(() => ({ text: 'Hi.', usage, delayMs: 10 }));
      const agent = new Fresh({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, stream: false, output: 'json' });
      const reported = () => (console.log as jest.Mock).mock.calls.map(([line]) => JSON.parse(line)).filter(({ event }) => event === 'agent_end').map((end) => end.tokens_in);
      expect((await agent.chat('one', outcome)).usage).toMatchObject(ONE_CALL);
      expect(reported()).toEqual([100]);
      // Two runs are still not told apart.
      const runs = await Promise.all(['two', 'three'].map((text) => agent.chat(text, outcome)));
      expect(runs.map((run) => run.usage.tokensIn)).toEqual([NaN, NaN]);
      expect(reported()).toEqual([100, null, null]);
    });
  });

  it('counts what a handoff cost, whose steps are its own', async () => {
    const spec = agentWith({ name: 'Spec', instructions: 'SPEC' });
    const triage = agentWith({ name: 'Triage', instructions: 'TRIAGE', handoffs: [spec] }, ({ body, toolMessages }) => (
      body.messages[0].content.startsWith('SPEC') ? { text: 'from spec', usage }
        : toolMessages.length ? { text: 'done', usage } : { tools: [{ name: 'transfer_to_spec', args: {} }], usage }));
    const run = await triage.run('go', outcome);
    expect(run).toMatchObject({ succeeded: true, output: 'done', usage: { tokensIn: 300, llmCalls: 3 } });
    expect(run.steps).toMatchObject([{ toolCalls: [{ name: 'transfer_to_spec', ok: true, output: expect.stringContaining('from spec') }] }, { text: 'done' }]);
    expect(triage.costSummary.llmCalls).toBe(2);
    expect(triage.lastStopReason).toBe('completed');
    expect(spec.lastStopReason).toBe('completed');
  });

  it('counts a handoff on Node 18 too', () => withoutBuiltins(async (Fresh) => {
    const make = (name: string, config = {}) =>
      new Fresh({ name, instructions: name, llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false, ...config });
    server.setScript(({ body, toolMessages }) => (body.messages[0].content.startsWith('Spec') || toolMessages.length
      ? { text: 'done', usage } : { tools: [{ name: 'transfer_to_spec', args: {} }], usage }));
    expect((await make('Triage', { handoffs: [make('Spec')] }).run('go', outcome)).usage).toMatchObject({ tokensIn: 300, llmCalls: 3 });
  }, false));

  it('a recorded run inside a recorded run counts for both', async () => {
    const inner = agentWith({ name: 'Inner', instructions: 'INNER' });
    let within: RunOutcome | undefined;
    const ask = async () => (within = await inner.run('sub', outcome)).text;
    const outer = agentWith({ tools: [{ name: 'ask', description: 'a', parameters: { type: 'object', properties: {} }, execute: ask }] }, ({ body, toolMessages }) => (
      JSON.stringify(body.messages[0]).includes('INNER') || toolMessages.length ? { text: 'ok', usage } : { tools: [{ name: 'ask' }], usage }));
    expect((await outer.run('go', outcome)).usage.llmCalls).toBe(3);
    expect(within!.usage).toMatchObject(ONE_CALL);
  });

  it('a cached answer asked no model', async () => {
    const agent = agentWith({ cache: true }, [{ text: 'first', usage }, { status: 500 }]);
    await agent.run('hi');
    await agent.chat('other', undefined, AbortSignal.abort()).catch(() => undefined);
    expect(agent.lastStopReason).toBe('cancelled');
    const run = await agent.run('hi', outcome);
    expect(run).toMatchObject({ succeeded: true, output: 'first', steps: [], stopReason: 'completed', usage: { tokensIn: 0, cost: 0, llmCalls: 0 } });
    expect(run.messages).toEqual([{ role: 'user', content: 'hi' }, { role: 'assistant', content: 'first' }]);
    expect(server.requests).toHaveLength(1);
    expect(agent.lastStopReason).toBe('completed');
  });

  it.each(['run', 'chat'])('a cached answer that was cut still says so (%s)', async (how) => {
    const agent: any = agentWith({ cache: true, outputContinuation: false }, ({ body }) => (question(body) === 'hi' ? { text: 'Once upon', finish: 'length', usage } : { text: 'Fine.', usage }));
    // Another run of the agent ends well at the same time.
    await Promise.all([agent[how]('hi'), agent[how]('other')]);
    expect(await agent[how]('hi', outcome)).toMatchObject({ succeeded: false, reason: 'length_truncated', text: 'Once upon', usage: { llmCalls: 0 } });
    expect(agent.lastStopReason).toBe('length_truncated');
    expect(await agent[how]('other', outcome)).toMatchObject({ succeeded: true, reason: 'completed' });
    expect(server.requests).toHaveLength(2);
  });

  it('a cached answer of an autonomous run that did not finish says so', async () => {
    const agent = agentWith({ cache: true, autonomy: { mode: 'iterative', completionPromise: 'DONE', maxIterations: 1 } } as any, () => ({ text: 'Working.', usage }));
    await agent.run('go');
    expect(await agent.run('go', outcome)).toMatchObject({ stopReason: 'max_steps', text: 'Working.', usage: { llmCalls: 0 } });
  });

  it('counts the request that puts the answer into a schema as a step', async () => {
    const schema = { type: 'object', properties: { sky: { type: 'string' } }, required: ['sky'] };
    const agent = agentWith({ tools: [weather] }, [...TOOL_TURN, { text: '{"sky":"blue"}', usage }]);
    const run = await agent.run('Weather?', { ...outcome, outputJson: schema });
    expect(JSON.parse(run.output!)).toEqual({ sky: 'blue' });
    expect(run.steps.map(({ text }) => text)).toEqual(['Let me look.', 'It is sunny.', '{"sky":"blue"}']);
    server.setScript([...TOOL_TURN, { text: '{"sea":1}', usage }]);
    expect(await agent.run('Weather?', { ...outcome, outputJson: schema })).toMatchObject({ reason: 'failed', text: '{"sea":1}', error: expect.stringContaining('schema') });
  });

  it('covers all turns of an autonomous run', async () => {
    const agent = agentWith({ autonomy: { mode: 'iterative', completionPromise: 'DONE' }, tools: [weather] } as any,
      [...TOOL_TURN, { text: '<promise>DONE</promise>', usage }]);
    const run = await agent.run('go', outcome);
    expect(run).toMatchObject({ succeeded: true, output: '<promise>DONE</promise>', usage: { llmCalls: 3 } });
    expect(run.steps.map(({ step }) => step)).toEqual([1, 2, 3]);
    expect(run.messages).toEqual(agent.getHistory());
  });

  it.each([
    ['its turns', { maxIterations: 2 }],
    ['its tokens', { maxTokens: 150 }],
    ['repeating itself', { doomLoopThreshold: 2 }],
  ])('says that an autonomous run was stopped by %s, and not done', async (_what, limit) => {
    const agent = agentWith({ autonomy: { mode: 'iterative', completionPromise: 'DONE', ...limit } } as any, () => ({ text: 'Working.', usage }));
    expect(await agent.run('go', outcome)).toMatchObject({ reason: 'completed', stopReason: 'max_steps', text: 'Working.' });
    expect(agent.lastStopReason).toBe('max_steps');
    expect(agent.lastAutonomyResult?.success).toBe(false);
  });

  it('tells calls apart that a server gave the same id', async () => {
    const agent = agentWith({ tools: [weather] }, [
      { tools: [{ name: 'weather', args: { city: 'Rome' }, id: 'x' }, { name: 'weather', args: { city: 'Oslo' }, id: 'x' }] },
      { tools: [{ name: 'weather', args: { city: 'Bonn' }, id: 'x' }] }, { text: 'done' }]);
    const { steps } = await agent.run('go', outcome);
    expect(steps.flatMap(({ toolCalls }) => toolCalls.map(({ ok, output }) => [ok, output])))
      .toEqual([[true, 'Sunny in Rome'], [true, 'Sunny in Oslo'], [true, 'Sunny in Bonn']]);
  });

  it('gives one step for a runtime, which keeps its own loop, and for a managed backend', async () => {
    class Mine extends PraisonAIRuntime {
      async runTurn(_prompt: string, options: any = {}): Promise<RuntimeResult> {
        return new RuntimeResult({ content: await options.tools[0].execute({ city: 'Rome' }) });
      }
    }
    const run = await agentWith({ runtime: new Mine(), tools: [weather] }).run('go', outcome);
    expect(run).toMatchObject({ succeeded: true, output: 'Sunny in Rome', stopReason: 'completed' });
    expect(run.steps).toMatchObject([{ step: 1, text: 'Sunny in Rome', toolCalls: [{ name: 'weather', args: { city: 'Rome' }, ok: true }] }]);
    const hosted = await agentWith({ backend: { execute: async () => 'from there' } }).run('go', outcome);
    expect(hosted).toMatchObject({ succeeded: true, output: 'from there', steps: [{ text: 'from there' }] });
  });

  it('a hook that blocks the run, and a wrong option, are failures too', async () => {
    const agent = agentWith({ hooks: { run_started: () => null } as any });
    expect(await agent.run('go', outcome)).toMatchObject({ reason: 'failed', stopReason: 'error', error: expect.stringContaining('blocked'), steps: [], messages: [] });
    expect(await agentWith().run('go', { ...outcome, output: 'loud' })).toMatchObject({ reason: 'failed', error: expect.stringContaining('Unknown output') });
  });

  it('is saved in the database as every run', async () => {
    const db = new MemoryDbAdapter();
    const agent = agentWith({ db, sessionId: 's', tools: [weather] }, TOOL_TURN);
    const run = await agent.run('Weather?', outcome);
    const rows = await db.getMessages('s');
    expect(rows.map(({ role }) => role)).toEqual(run.messages.map(({ role }) => role));
    expect(run.steps[0].toolCalls[0].ok).toBe(true);
  });

  it('narrows, so that a checked outcome has an output', async () => {
    const run = await agentWith({}, [{ text: 'typed' }]).run('go', outcome);
    if (!run.succeeded) throw new Error(run.error);
    const text: string = run.output;
    expect(text).toBe('typed');
    // @ts-expect-error a stream reports how it ended as an event
    agentWith().stream('go', { returnOutcome: true });
  });
});

describe('lastStopReason', () => {
  it('is that of the run which ended last, not of one that ended in between', async () => {
    let release!: () => void;
    const held = new Promise<void>((resolve) => { release = resolve; });
    const guard = async (content: string) => {
      if (content === 'bad') { await held; return { status: 'failed' as const, message: 'no' }; }
      return { status: 'passed' as const };
    };
    const agent = agentWith({ guardrails: [guard], tools: [weather], maxIterations: 1, maxGuardrailRetries: 0 }, ({ body, toolMessages }) => (
      question(body) === 'blocked' ? { text: 'bad' } : toolMessages.length ? { text: 'cut' } : { tools: [{ name: 'weather', args: { city: 'x' } }] }));
    const blocked = agent.chat('blocked').catch((error) => error);
    await server.waitForRequests(1);
    await agent.chat('steps');
    expect(agent.lastStopReason).toBe('max_steps');
    release();
    expect(await blocked).toBeInstanceOf(Error);
    expect(agent.lastStopReason).toBe('error');
  });

  it('is an error when a run of several turns fails between them', async () => {
    const agent = agentWith({ planning: true }, () => ({ status: 401, error: { message: 'bad key' } }));
    agent.lastStopReason = 'completed';
    const run = await agent.run('go', outcome);
    expect(run).toMatchObject({ reason: 'failed', stopReason: 'error' });
    expect(agent.lastStopReason).toBe('error');
  });
});

/** Checked by the compiler, never run. */
export async function types(agent: Agent, how: 'start' | 'chat', options: { returnOutcome: true; seed: number }, maybe: { returnOutcome: boolean }, any: AgentRunOptions) {
  const text: string = await agent[how]('hi');
  const outcomes: RunOutcome[] = [await agent.run('hi', options), await agent.start('hi', options), await agent.chat('hi', options)];
  outcomes.push(await agent.chat('hi', undefined, undefined, { returnOutcome: true }));
  const eithers: Array<string | RunOutcome> = [
    await agent.run('hi', maybe), await agent.start('hi', maybe), await agent.chat('hi', maybe),
    await agent.run('hi', any), await agent.start('hi', any), await agent.chat('hi', any), await agent.chat('hi', undefined, undefined, any),
  ];
  // @ts-expect-error it may be an outcome
  const sure: string = await agent.start('hi', any);
  const plain: string = await agent.run('hi', { seed: 1 });
  const result: Awaited<ReturnType<Agent['start']>> = text;
  // @ts-expect-error not known to have succeeded
  const output: string = outcomes[0].output;
  return [eithers, sure, plain, result, output];
}
