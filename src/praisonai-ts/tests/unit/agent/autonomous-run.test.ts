import { startModelServer, type ModelScript, type ModelServer } from '../../helpers/http-model-server';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Agent, ApprovalManager } from '../../../src/index';
import { declaredChecks } from '../../../src/agent/features/verification';
import { isCompletionSignal } from '../../../src/agent/autonomous-run';

let server: ModelServer;
const serve = async (script: ModelScript) => (server = await startModelServer(script));
afterEach(async () => { await server?.close(); jest.restoreAllMocks(); });

const agent = (config: Record<string, unknown> = {}) =>
  new Agent({ instructions: 'Work.', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false, autonomy: 'full_auto', ...config } as any);
const lastUser = (i: number): string => server.requests[i].messages.filter((m) => m.role === 'user').pop().content;

/** A prompt that is no simple question, so one answer is not enough by itself. */
const TASK = 'Refactor the auth module and then update every test';
const working = (i: number) => ({ text: `Still working on part ${i}` });

describe('runAutonomous', () => {
  it.each([
    ['its limit of turns', { maxIterations: 2 }, 'max_iterations', 'max_steps'],
    ['its limit of tokens', { autonomy: { level: 'full_auto', maxTokens: 1 } }, 'budget_exhausted', 'max_steps'],
  ])('says in lastStopReason that %s stopped it', async (_what, { autonomy = 'full_auto', maxIterations }: any, completionReason, reason) => {
    await serve((_, i) => ({ ...working(i), usage: { prompt: 5, completion: 5 } }));
    const a = agent({ autonomy });
    expect(await a.runAutonomous(TASK, { completionPromise: 'X', maxIterations })).toMatchObject({ success: false, completionReason });
    expect(a.lastStopReason).toBe(reason);
  });

  it('says it for runGoal() too, and leaves a run that got there completed', async () => {
    await serve(({ messages }) => ({ text: /DONE|verdict|judge/i.test(JSON.stringify(messages[0])) ? '{"verdict":"continue","reason":"more"}' : 'working' }));
    const a = agent();
    expect(await a.runGoal(TASK, 'all tests pass', { maxTurns: 2 })).toMatchObject({ success: false });
    expect(a.lastStopReason).toBe('max_steps');
    server.setScript([{ text: 'ok <promise>X</promise>' }]);
    expect(await a.runAutonomous(TASK, { completionPromise: 'X' })).toMatchObject({ success: true });
    expect(a.lastStopReason).toBe('completed');
  });

  it('repeats the task until the answer has the promise', async () => {
    await serve((_, i) => (i < 3 ? working(i) : { text: 'All parts work. <promise>SHIPPED</promise>' }));
    const a = agent();
    const result = await a.runAutonomous(TASK, { completionPromise: 'SHIPPED' });
    expect(result).toMatchObject({ success: true, completionReason: 'promise', iterations: 4 });
    expect(String(result)).toContain('All parts work');
    expect(server.requests).toHaveLength(4);
    expect(lastUser(0)).toContain('<promise>SHIPPED</promise>');
    expect(lastUser(3)).toContain(TASK);
    expect(a.lastAutonomyResult).toBe(result);
    // One conversation: the fourth request has the three turns before it.
    expect(server.requests[3].messages).toHaveLength(1 + 3 * 2 + 1);
  });

  it('does not hear the promise in an answer that reflection replaced', async () => {
    let written = 0;
    await serve(({ messages }) => {
      const asked = [...messages].reverse().find((m: any) => m.role === 'user').content;
      if (/Reflect on your/.test(asked)) return { text: `{"reflection":"meh","satisfactory":"${written === 2 ? 'no' : 'yes'}"}` };
      return { text: [`v1`, 'Ready. <promise>X</promise>', 'Not ready.', 'Now. <promise>X</promise>'][written++] };
    });
    const a = agent({ reflection: { minIterations: 1, maxIterations: 2 } });
    expect(await a.runAutonomous(TASK, { completionPromise: 'X', maxIterations: 5 }))
      .toMatchObject({ success: true, completionReason: 'promise', iterations: 3, output: 'Now. <promise>X</promise>' });
  });

  describe('the promise beside an answer to a schema', () => {
    const outputSchema = { type: 'object', properties: { n: { type: 'number' } }, required: ['n'] };
    const TAG = '<promise>X</promise>';
    const run = async (written: string[], config: Record<string, unknown>) => {
      let i = 0;
      await serve(({ messages }) => (/Reflect on your/.test(messages.at(-1).content)
        ? { text: `{"reflection":"meh","satisfactory":"${i % 2 ? 'no' : 'yes'}"}` } : { text: written[i++] ?? '{"n":0}' }));
      return agent({ outputSchema, ...config }).runAutonomous(TASK, { completionPromise: 'X', maxIterations: 2 });
    };
    const reflection = { minIterations: 1, maxIterations: 3 };

    it.each([
      ['is heard', [`{"n":1} ${TAG}`], {}, 1],
      ['is gone when reflection keeps the JSON and drops it', [`{"n":1} ${TAG}`, '{"n":1}', '{"n":2}', '{"n":2}'], { reflection }, 0],
      ['is heard when reflection adds it to the same JSON', ['{"n":1}', `{"n":1} ${TAG}`], { reflection }, 1],
    ])('%s', async (_what, written, config, done) => {
      expect(await run(written, config)).toMatchObject(done ? { completionReason: 'promise', iterations: 1, output: '{"n":1}' } : { completionReason: 'max_iterations' });
    });
  });

  it.each<[string, Record<string, unknown>, object]>([
    ['takes it away', { guardrails: [(text: any) => ({ status: 'warning', modifiedContent: String(text.raw ?? text).replace(/ <promise>.*/, '') })] }, { success: false }],
    ['adds it', { hooks: { agent_complete: (context: any) => ({ ...context, response: `${context.response} <promise>Y</promise>` }) } }, { success: true, completionReason: 'promise' }],
  ])('a guardrail or hook that %s has the last word on the promise', async (_what, config, result) => {
    await serve(() => ({ text: 'Ready. <promise>X</promise>' }));
    const completionPromise = 'success' in result && (result as any).success ? 'Y' : 'X';
    expect(await agent(config).runAutonomous(TASK, { completionPromise, maxIterations: 2 })).toMatchObject(result);
  });

  it('with a promise, "done" is not enough', async () => {
    await serve((_, i) => ({ text: `All done, task completed ${i}` }));
    const result = await agent().runAutonomous(TASK, { completionPromise: 'X', maxIterations: 3 });
    expect(result).toMatchObject({ success: false, completionReason: 'max_iterations', output: 'Max iterations reached', iterations: 3 });
    expect(result.actions.map((action) => action.response)).toHaveLength(3);
  });

  it('ends when the answer says that the task is complete', async () => {
    await serve((_, i) => (i < 1 ? working(i) : { text: 'Task completed.' }));
    await expect(agent().runAutonomous(TASK)).resolves.toMatchObject({ success: true, completionReason: 'goal', iterations: 2 });
  });

  it('ends when the model used its tools and then answered', async () => {
    let edits = 0;
    await serve([{ tools: [{ name: 'edit', args: {} }] }, { text: `The module now ${'has better names and '.repeat(6)}tests.` }]);
    const edit = function edit() { edits++; return 'ok'; };
    const result = await agent({ tools: [edit] }).runAutonomous(TASK);
    expect(result).toMatchObject({ success: true, completionReason: 'tool_completion', iterations: 1 });
    expect(result.actions[0].toolCalls).toBe(1);
    expect(edits).toBe(1);
  });

  it('answers a simple question once', async () => {
    await serve([{ text: 'Paris' }]);
    await expect(agent().runAutonomous('What is the capital of France?')).resolves.toMatchObject({ success: true, output: 'Paris', stage: 'direct', iterations: 1 });
  });

  it('stops a model that repeats itself, after two other tries', async () => {
    await serve(() => ({ text: 'I will look at the files now' }));
    const result = await agent().runAutonomous(TASK, { completionPromise: 'X' });
    expect(result).toMatchObject({ success: false, completionReason: 'needs_help', iterations: 9 });
    expect(lastUser(3)).toContain('completely different strategy');
  });

  it('stops at the token cap of the run, and does not count earlier turns', async () => {
    await serve((_, i) => ({ ...working(i), usage: { prompt: 80, completion: 20 } }));
    const a = agent({ autonomy: { level: 'full_auto', maxTokens: 250, budgetAction: 'stop' } });
    await a.chat('hello');
    await expect(a.runAutonomous(TASK)).resolves.toMatchObject({
      success: false, completionReason: 'budget_exhausted', iterations: 3, metadata: { tokens: 300, status: 'stopped' },
    });
  });

  it('stops at the money cap of the run', async () => {
    await serve((_, i) => ({ ...working(i), usage: { prompt: 1_000_000, completion: 0 } }));
    const result = await agent({ autonomy: { level: 'full_auto', maxBudgetUsd: 0.2 } }).runAutonomous(TASK);
    // gpt-4o-mini: $0.15 for a million prompt tokens.
    expect(result).toMatchObject({ success: false, completionReason: 'budget_exhausted', iterations: 2, metadata: { status: 'paused' } });
  });

  it('cancels in the middle of a turn: rejects, sends nothing more, and keeps what it knows', async () => {
    await serve((_, i) => (i < 1 ? working(i) : { hang: true }));
    const controller = new AbortController();
    const a = agent();
    const run = a.runAutonomous(TASK, { signal: controller.signal });
    await server.waitForRequests(2);
    controller.abort();
    await expect(run).rejects.toMatchObject({ code: 'CANCELLED' });
    await server.waitForAborts(1);
    expect(a.lastAutonomyResult).toMatchObject({ success: false, completionReason: 'cancelled', iterations: 2 });
    expect(server.requests).toHaveLength(2);
  });

  it("follows the agent's own signal, also between turns", async () => {
    const controller = new AbortController();
    await serve((_, i) => { if (i === 1) controller.abort(); return working(i); });
    await expect(agent({ signal: controller.signal }).runAutonomous(TASK)).rejects.toMatchObject({ code: 'CANCELLED' });
    expect(server.requests.length).toBeLessThanOrEqual(2);
  });

  it('ends with "timeout" in the middle of a turn', async () => {
    await serve([{ hang: true }]);
    await expect(agent().runAutonomous(TASK, { timeoutSeconds: 0.1 })).resolves.toMatchObject({ success: false, completionReason: 'timeout', output: 'Task timed out' });
  });

  it('reports a failed turn', async () => {
    await serve([{ status: 401, error: { message: 'bad key' } }]);
    const result = await agent().runAutonomous(TASK);
    expect(result).toMatchObject({ success: false, completionReason: 'error', iterations: 1 });
    expect(result.error).toContain('bad key');
  });

  it('goes on until the checks pass, and says what failed', async () => {
    await serve((_, i) => ({ text: `Task completed, try ${i}` }));
    let runs = 0;
    const tests = { name: 'tests', run: async () => (++runs < 3 ? { success: false, output: `2 failed (${runs})`, details: { returncode: 1 } } : true) };
    const result = await agent({ autonomy: { level: 'full_auto', verificationHooks: [tests, { name: 'lint', blocking: false, run: () => false }] } }).runAutonomous(TASK);
    expect(result).toMatchObject({ success: true, completionReason: 'goal', iterations: 3 });
    expect(lastUser(1)).toContain('[FAIL] tests (exit=1)\n2 failed (1)');
    expect(lastUser(1)).not.toContain('lint');
  });

  it('runs checks that are written as data', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'checks-'));
    const file = join(dir, 'out.json');
    await serve((_, i) => {
      // The model "writes" the file in its second turn.
      if (i === 1) writeFileSync(file, '{"status":{"code":0}}');
      return { text: `Task completed ${i}` };
    });
    try {
      const verification = [
        { name: 'ran', command: `"${process.execPath}" -e "process.exit(require('fs').existsSync(process.argv[1]) ? 0 : 3)" "${file}"` },
        { file, jsonField: 'status.code', equals: 0 },
        { file: join(dir, 'temp'), exists: false },
      ];
      await expect(agent({ autonomy: { verification } }).runAutonomous(TASK)).resolves.toMatchObject({ success: true, iterations: 2 });
      expect(lastUser(1)).toContain('[FAIL] ran (exit=3)');
      expect(lastUser(1)).toContain('File not found');
      expect(() => agent({ autonomy: { verification: [{ name: 'x' }] } })).toThrow('verification');
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('a check gets no keys of this process, and ends with its time limit, or with the run', async () => {
    process.env.CHECK_SECRET_KEY = 'x';
    const [env] = declaredChecks([{ command: [process.execPath, '-p', 'String(process.env.CHECK_SECRET_KEY) + process.env.MINE'], env: { MINE: 'y' } }]);
    await expect(env.run()).resolves.toMatchObject({ success: true, output: 'undefinedy\n' });
    delete process.env.CHECK_SECRET_KEY;
    const hang = { command: [process.execPath, '-e', 'setInterval(() => {}, 1000)'] };
    const [check] = declaredChecks([{ ...hang, timeout: 0.1 }]);
    await expect(check.run()).resolves.toMatchObject({ success: false, error: 'timeout' });
    await serve(() => ({ text: 'Task completed' }));
    await expect(agent({ autonomy: { verification: [hang] } }).runAutonomous(TASK, { timeoutSeconds: 0.2 })).resolves.toMatchObject({ completionReason: 'timeout' });
  });

  it('offers defaultTools next to its own', async () => {
    await serve([{ text: 'Task completed' }]);
    const own = function own() { return 1; };
    const extra = function extra() { return 1; };
    await agent({ tools: [own], autonomy: { level: 'full_auto', defaultTools: [extra] } }).runAutonomous(TASK);
    expect(server.requests[0].body.tools.map((t: any) => t.function.name)).toEqual(['own', 'extra']);
  });

  it('clearContext forgets the turns before', async () => {
    await serve((_, i) => (i < 2 ? working(i) : { text: 'All done' }));
    await agent().runAutonomous(TASK, { clearContext: true });
    expect(server.requests.map((r) => r.messages.length)).toEqual([2, 2, 2]);
  });

  it.each([0, -1, 1.5, Infinity, NaN])('refuses maxIterations: %p', async (maxIterations) => {
    await serve([]);
    await expect(agent().runAutonomous(TASK, { maxIterations })).rejects.toThrow('maxIterations');
    expect(server.requests).toHaveLength(0);
  });

  it('needs autonomy', async () => {
    await serve([]);
    await expect(agent({ autonomy: undefined }).runAutonomous(TASK)).rejects.toThrow('Autonomy must be enabled');
    await expect(agent({ autonomy: { enabled: false } }).runAutonomous(TASK)).rejects.toThrow('Autonomy must be enabled');
  });

  it('does not warn about listeners on a long run', async () => {
    const warned = jest.spyOn(process, 'emitWarning').mockImplementation(() => undefined);
    await serve((_, i) => working(i));
    await agent().runAutonomous(TASK, { completionPromise: 'X', maxIterations: 20 });
    expect(warned).not.toHaveBeenCalled();
  });
});

describe('start() of an autonomous agent', () => {
  it('works until the task is done and returns the answer', async () => {
    await serve((_, i) => (i < 2 ? working(i) : { text: 'Shipped. <promise>OK</promise>' }));
    const a = agent({ autonomy: { mode: 'iterative', completionPromise: 'OK' } });
    await expect(a.start(TASK)).resolves.toContain('Shipped.');
    expect(server.requests).toHaveLength(3);
    expect(a.lastAutonomyResult?.completionReason).toBe('promise');
  });

  it('streams every turn to onToken', async () => {
    await serve((_, i) => (i < 1 ? working(i) : { text: 'All done' }));
    let seen = '';
    await agent({ stream: true }).start(TASK, undefined, (token) => { seen += token; });
    expect(seen).toContain('part 0');
    expect(seen).toContain('All done');
  });

  it('returns the last answer, with a warning, when a limit ends it', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    await serve((_, i) => working(i));
    const a = agent({ autonomy: { level: 'full_auto', maxIterations: 2, completionPromise: 'X' } });
    await expect(a.start(TASK)).resolves.toBe('Still working on part 1');
    expect(a.lastAutonomyResult).toMatchObject({ success: false, completionReason: 'max_iterations' });
    expect(JSON.stringify(warn.mock.calls)).toContain('max_iterations');
  });

  it('still rejects when the model fails', async () => {
    await serve([{ status: 401, error: { message: 'bad key' } }]);
    await expect(agent().start(TASK)).rejects.toThrow('bad key');
  });

  it.each(['suggest', 'auto_edit'])('%s stays one turn', async (autonomy) => {
    await serve((_, i) => working(i));
    await agent({ autonomy }).start(TASK);
    expect(server.requests).toHaveLength(1);
  });

  it('chat() stays one turn', async () => {
    await serve((_, i) => working(i));
    await agent().chat(TASK);
    expect(server.requests).toHaveLength(1);
  });
});

describe('isCompletionSignal', () => {
  it.each(['Done.', 'The task is completed successfully', 'All done!', 'I have finished the work', 'Task completed', 'The task is completed.', 'Fixed, and the task is now complete.', 'The task has been completed'])('%s', (text) => {
    expect(isCompletionSignal(text)).toBe(true);
  });
  it.each(['It was abandoned', 'unfinished work', 'This is not done yet', "I haven't finished", 'It isn’t done', 'Working on it', 'I will go on until the task is completed', 'Let me check whether the task is complete', 'The task is completely different'])('not: %s', (text) => {
    expect(isCompletionSignal(text)).toBe(false);
  });
});

it('says which options of autonomy do nothing', async () => {
  delete process.env.PRAISONAI_PARITY_SILENT;
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
  await serve([]);
  agent({ autonomy: { level: 'full_auto', trackChanges: true } });
  expect(JSON.stringify(warn.mock.calls)).toContain('autonomy.trackChanges');
});

describe('the level decides which tool calls need approval', () => {
  it.each([
    ['suggest', ['read_file', 'edit_file', 'deploy']],
    ['auto_edit', ['deploy']],
    ['full_auto', []],
  ])('%s', async (level, asked) => {
    await serve([
      { tools: ['read_file', 'edit_file', 'deploy'].map((name) => ({ name, args: {} })) }, { text: 'Task completed' },
    ]);
    const ran: string[] = [];
    const prompts: string[] = [];
    const tools = [
      function read_file() { ran.push('read_file'); return 'ok'; },
      function edit_file() { ran.push('edit_file'); return 'ok'; },
      function deploy() { ran.push('deploy'); return 'ok'; },
    ];
    const approvalManager = new ApprovalManager();
    approvalManager.onApprovalRequest(async (request) => { prompts.push(request.toolName); return false; });
    await agent({ tools, autonomy: level, approval: approvalManager }).start(TASK);
    expect(prompts).toEqual(asked);
    expect(ran).toEqual(['read_file', 'edit_file', 'deploy'].filter((name) => !asked.includes(name)));
  });
});
