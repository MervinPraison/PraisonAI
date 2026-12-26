/** `resumeRunId`: a program that was killed at any point is started again, and no finished tool runs twice. */
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'fs';
import { tmpdir } from 'os';
import { join } from 'path';
import { Handoff } from '../../../src/agent/handoff';
import { Agent } from '../../../src/agent/simple';
import { ApprovalManager } from '../../../src/ai/tool-approval';
import { RunJournal } from '../../../src/runtime';
import { mockModel, modelError, toolCall, type ScriptEntry } from '../../../src/testing';
import { tool } from '../../../src/tools/decorator';
import { SubagentTool } from '../../../src/tools/subagent';
import { childPrograms } from '../../helpers/child-program';

const programs = childPrograms();
afterAll(() => programs.close());

let dir: string;
let journalPath: string;
let journal: RunJournal;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'resume-'));
  journalPath = join(dir, 'journal.db');
  journal = new RunJournal(journalPath);
});
afterEach(async () => {
  await journal.close();
  rmSync(dir, { recursive: true, force: true });
});

const call = (id: string, name: string, args: Record<string, unknown> = {}) => ({ ...toolCall(name, args), id });
/** What the tools did to the world, in order: one line for each. */
const world = () => (existsSync(join(dir, 'world')) ? readFileSync(join(dir, 'world'), 'utf8').split('\n').slice(0, -1) : []);

/**
 * An agent whose tools write a line to the world. One with `hang` in its arguments writes it, says so, and
 * never ends. The model answers by how much it has read, so that both processes share one script.
 */
const PROGRAM = `
  const { appendFileSync } = require('fs');
  const { join } = require('path');
  const { Agent } = sdk('agent/simple');
  const { tool } = sdk('tools/decorator');
  const { mockModel } = sdk('testing');
  const { DIR, HANG = '', RESUME } = process.env;
  const SCRIPT = JSON.parse(process.env.SCRIPT);
  const say = (line) => process.stdout.write(line + '\\n');
  const hang = (what) => { if (HANG === what) { say('at ' + what); return new Promise(() => setInterval(() => {}, 1000)); } };
  const work = (name) => async (args, context) => {
    appendFileSync(join(DIR, 'world'), name + ' ' + (args.n ?? '') + (context?.resumed ? ' again' : '') + '\\n');
    say('key ' + context?.idempotencyKey);
    await hang(name + (args.n ?? ''));
    return name + ' done';
  };
  const make = (name, more) => tool({ name, description: 'x', parameters: { type: 'object', properties: { n: { type: 'number' } } }, execute: work(name), ...more });
  const plain = { async refund({ n }) { return work('refund')({ n }); } }.refund;
  let asked = 0;
  const generate = async (messages) => {
    asked++;
    const round = messages.filter((m) => m.role === 'assistant').length;
    say('asked ' + round);
    await hang('model' + round);
    return SCRIPT[round];
  };
  const agent = new Agent({
    name: 'Shop', instructions: 'x', verbose: false, stream: false, durable: !RESUME, journalPath: join(DIR, 'journal.db'),
    llm: mockModel(Array.from({ length: 20 }, () => (request) => generate(request.messages))),
    tools: [make('pay'), make('pay_safely', { restartSafe: true }), make('read_price', { restartSafe: false }), make('get_price'), plain],
  });
  (async () => {
    const text = await agent.start('Order it', RESUME ? { resumeRunId: RESUME } : {});
    say('answer ' + text);
    say('last ' + JSON.stringify(agent.getHistory().filter((m) => m.role === 'tool').map((m) => m.content)));
  })().catch((error) => { say('failed ' + error.message); process.exitCode = 1; });
`;

type Script = unknown[];
/** Start the program, wait until it is at `where`, and kill it. */
async function crash(script: Script, where: string, resume = ''): Promise<string> {
  const program = programs.start(PROGRAM, { DIR: dir, SCRIPT: JSON.stringify(script), HANG: where, RESUME: resume });
  await program.says(`at ${where}`);
  await program.kill();
  const [id] = await journal.interruptedRuns();
  return id;
}
/** Start it again with the id of the run, and let it end. */
async function goOn(script: Script, id: string) {
  const { out, err, code } = await programs.start(PROGRAM, { DIR: dir, SCRIPT: JSON.stringify(script), RESUME: id }).ended;
  expect({ code, err }).toEqual({ code: 0, err: '' });
  const lines = out.split('\n');
  const said = (word: string) => lines.filter((line) => line.startsWith(word)).map((line) => line.slice(word.length));
  return { answer: said('answer ')[0], asked: said('asked ').length, keys: said('key '), results: JSON.parse(said('last ')[0]) as string[] };
}
const REFUSED = expect.stringMatching(/^\{"error":"Tool '\w+' was in-flight when the durable run crashed .*"error_type":"NotSafelyResumable","not_safely_resumable":true,"restart_safe":false\}$/);

describe('killed', () => {
  jest.setTimeout(30_000);

  it('before the first answer', async () => {
    const script = [call('c1', 'pay'), 'Ordered.'];
    const id = await crash(script, 'model0');
    expect(await goOn(script, id)).toMatchObject({ answer: 'Ordered.', asked: 2, results: ['pay done'] });
    expect(world()).toEqual(['pay ']);
    expect(await journal.runMeta(id)).toMatchObject({ status: 'succeeded' });
    expect(await journal.interruptedRuns()).toEqual([]);
  });

  it('after a tool, before the next request: the tool ran once, and one request gives the answer', async () => {
    const script = [call('c1', 'pay'), 'Ordered.'];
    const id = await crash(script, 'model1');
    expect(await goOn(script, id)).toMatchObject({ answer: 'Ordered.', asked: 1, results: ['pay done'] });
    expect(world()).toEqual(['pay ']);
  });

  it.each([
    ['pay_safely', true], ['get_price', true], // says so; has the name of one that reads
    ['pay', false], ['read_price', false], ['refund', false], // says nothing; says no; is a plain function
  ])('while %s runs: it runs again: %s', async (name, again) => {
    const script = [call('c1', name), 'Ordered.'];
    const id = await crash(script, name);
    const { answer, asked, keys, results } = await goOn(script, id);
    expect({ answer, asked }).toEqual({ answer: 'Ordered.', asked: 1 });
    expect(world()).toEqual(again ? [`${name} `, `${name}  again`] : [`${name} `]);
    expect(keys).toEqual(again ? [`${id}:0:${name}`] : []);
    expect(results).toEqual([again ? `${name} done` : REFUSED]);
    const result = (await journal.events(id)).find(({ kind }) => kind === 'tool_result');
    expect(result!.payload.ok).toBe(again);
  });

  it('between tools that run together', async () => {
    // The first has ended, the second is at work, the third runs alone after them.
    const round = [call('c1', 'pay', { n: 1 }), call('c2', 'pay', { n: 2 }), call('c3', 'pay', { n: 3 })];
    const script = [round, 'Ordered.'];
    const program = programs.start(PROGRAM.replace("make('pay')", "make('pay', { parallel: false })"), { DIR: dir, SCRIPT: JSON.stringify(script), HANG: 'pay2' });
    await program.says('at pay2');
    await program.kill();
    const [id] = await journal.interruptedRuns();
    expect((await journal.events(id)).map(({ seq, kind }) => `${seq} ${kind}`)).toEqual([
      '0 model_decision', '0 tool_call', '0 tool_result', '1 model_decision', '1 tool_call', '2 model_decision']);
    expect(await goOn(script, id)).toMatchObject({ answer: 'Ordered.', asked: 1, results: ['pay done', REFUSED, 'pay done'], keys: [`${id}:2:pay`] });
    expect(world()).toEqual(['pay 1', 'pay 2', 'pay 3']);
  });

  it('in round 3 of 5, and again in each round after it', async () => {
    const script = [1, 2, 3, 4, 5].map((n) => call('call_0', 'pay', { n }) as unknown).concat('Ordered.');
    const id = await crash(script, 'pay3');
    expect(await crash(script, 'model3', id)).toBe(id);
    expect(await crash(script, 'pay4', id)).toBe(id);
    expect(await crash(script, 'model5', id)).toBe(id);
    expect(await goOn(script, id)).toMatchObject({ answer: 'Ordered.', asked: 1, results: ['pay done', 'pay done', REFUSED, REFUSED, 'pay done'] });
    expect(world()).toEqual(['pay 1', 'pay 2', 'pay 3', 'pay 4', 'pay 5']);
    expect((await journal.events(id)).filter(({ kind }) => kind === 'iteration').map(({ payload }) => payload.index)).toEqual([0, 1, 2, 3, 4]);
  });

  it('while a safe tool runs again', async () => {
    const script = [call('c1', 'pay_safely'), 'Ordered.'];
    const id = await crash(script, 'pay_safely');
    await crash(script, 'pay_safely', id);
    expect(await goOn(script, id)).toMatchObject({ answer: 'Ordered.', asked: 1, keys: [`${id}:0:pay_safely`] });
  });

  it('and started twice at once: one goes on, the other says why not', async () => {
    const script = [call('c1', 'pay', { n: 1 }), call('c2', 'pay', { n: 2 }), 'Ordered.'];
    const id = await crash(script, 'model1');
    const env = { DIR: dir, SCRIPT: JSON.stringify(script), RESUME: id };
    const ended = await Promise.all(Array.from({ length: 4 }, () => programs.start(PROGRAM, env).ended));
    expect(ended.filter(({ out }) => out.includes('answer Ordered.'))).toHaveLength(1);
    for (const { out } of ended.filter((one) => one.code !== 0)) {
      expect(out).toMatch(/^failed Cannot resume (durable run '[^']+': another program|terminal durable run)/);
    }
    expect(world()).toEqual(['pay 1', 'pay 2']);
  });
});

// ------------------------------------------------------------- in this process

/** What a run leaves behind that the program did not live to end: `rounds` done, then an error that may pass. */
async function cutOff(entries: ScriptEntry[], more: object = {}, task = 'Order it') {
  const agent = make([...entries, modelError(503)], more);
  await expect(agent.start(task)).rejects.toThrow('503');
  return agent.lastDurableRunId!;
}
const make = (script: Parameters<typeof mockModel>[0], more: object = {}) =>
  new Agent({ name: 'Shop', instructions: 'x', llm: mockModel(script), verbose: false, stream: false, durable: true, journalPath, tools: [pay], ...more });
let paid: string[] = [];
beforeEach(() => { paid = []; });
const pay = tool({ name: 'pay', description: 'x', execute: ({ n }: { n?: number }) => { paid.push(String(n)); return `paid ${n}`; } });

it('says before a model is asked why a run cannot go on', async () => {
  const model = mockModel(['x']);
  const agent = make([], { llm: model });
  await expect(agent.start('Order it', { resumeRunId: 'x' })).rejects.toThrow("Cannot resume unknown durable run 'x'");
  await expect(agent.start('Order it', { resumeRunId: '' })).rejects.toThrow("Cannot resume unknown durable run ''");
  const done = make(['Ordered.']);
  await done.start('Order it');
  await expect(agent.chat('Order it', { resumeRunId: done.lastDurableRunId })).rejects.toThrow(
    `Cannot resume terminal durable run '${done.lastDurableRunId}' (status='succeeded')`);
  const id = await cutOff([call('c1', 'pay', { n: 1 })]);
  await expect(agent.start('Something else', { resumeRunId: id })).rejects.toThrow(
    `Resume prompt does not match the prompt recorded for durable run '${id}'; resume with (await journal.runMeta('${id}')).task`);
  for (const more of [{ planning: true }, { autonomy: { mode: 'iterative' } }]) {
    const several = make([], { ...more, llm: model });
    await expect(several.start('Order it', { resumeRunId: id })).rejects.toThrow('resumeRunId does not work with planning or autonomy');
    await expect(several.chat('Order it', { resumeRunId: id })).rejects.toThrow('resumeRunId does not work with planning or autonomy');
  }
  expect(await agent.run('Something else', { resumeRunId: id, returnOutcome: true })).toMatchObject({ succeeded: false, error: expect.stringContaining('does not match') });
  expect(model.requests).toHaveLength(0);
  // None of it changed the run.
  expect(await journal.interruptedRuns()).toEqual([id]);
});

it('is not started twice in one program', async () => {
  const id = await cutOff([call('c1', 'pay', { n: 1 })]);
  const answers = await Promise.allSettled([1, 2].map(() => make(['Ordered.']).start('Order it', { resumeRunId: id })));
  expect(answers.map(({ status }) => status).sort()).toEqual(['fulfilled', 'rejected']);
  expect(answers.find(({ status }) => status === 'rejected')).toMatchObject({ reason: { code: 'RUN_IN_USE' } });
});

it('goes on without `durable` on the agent, and past a cached answer', async () => {
  const id = await cutOff([call('c1', 'pay', { n: 1 })]);
  const agent = make(['cached', 'Ordered.'], { durable: false, cache: true });
  await agent.start('Order it');
  await expect(agent.start('Order it', { resumeRunId: id })).resolves.toBe('Ordered.');
  expect(agent.lastDurableRunId).toBe(id);
  expect(await journal.runMeta(id)).toMatchObject({ status: 'succeeded' });
  await agent.clearHistory();
});

it('counts the rounds from before toward maxIterations', async () => {
  const id = await cutOff([call('c1', 'pay', { n: 1 }), call('c2', 'pay', { n: 2 })]);
  const model = mockModel([call('c3', 'pay', { n: 3 }), 'That is all.']);
  await make([], { llm: model, maxIterations: 3 }).start('Order it', { resumeRunId: id });
  expect(paid).toEqual(['1', '2', '3']);
  const fresh = mockModel(['That is all.']);
  const second = await cutOff([call('c1', 'pay', { n: 1 }), call('c2', 'pay', { n: 2 })]);
  await expect(make([], { llm: fresh, maxIterations: 2 }).start('Order it', { resumeRunId: second })).resolves.toBe('That is all.');
  // The request that asks for the answer because no tool may run any more.
  expect(fresh.requests[0].messages[fresh.requests[0].messages.length - 1].role).toBe('user');
});

it('counts a Python round with several calls as one', async () => {
  const id = 'py-2';
  await journal.openRun(id, { agent: 'Shop', task: 'Order it' });
  await journal.append(['c1', 'c2', 'c3'].flatMap((callId, seq) => [
    { seq, kind: 'model_decision', payload: { message: { role: 'assistant', content: '', tool_calls: [call(callId, 'pay', { n: seq })] } } },
    { seq, kind: 'tool_result', payload: { tool_call_id: callId, result: 'fine' } },
    ...(seq === 0 ? [{ seq, kind: 'iteration', payload: { index: 0 } }] : []),
  ]).map((row) => ({ runId: id, ...row }) as any));
  await make([call('c4', 'pay', { n: 4 }), 'Ordered.'], { maxIterations: 2 }).start('Order it', { resumeRunId: id });
  expect(paid).toEqual(['4']);
});

it('gives each call an id of its own when the server begins again in each round', async () => {
  const id = await cutOff([1, 2, 3].map((n) => call('call_0', 'pay', { n })));
  await make([call('call_0', 'pay', { n: 4 }), 'Ordered.']).start('Order it', { resumeRunId: id });
  expect(paid).toEqual(['1', '2', '3', '4']);
  const ids = (await journal.events(id)).filter(({ kind }) => kind === 'tool_result').map(({ payload }) => payload.tool_call_id);
  expect(new Set(ids).size).toBe(4);
});

it('sends the model the conversation that the first process had', async () => {
  const script = [{ text: 'Paying.', toolCalls: [call('c1', 'pay', { n: 1 }), call('c2', 'pay', { n: 2 })] }, call('c3', 'pay', { n: 3 })] as any;
  const whole = mockModel([...script, 'Ordered.']);
  await make([], { llm: whole }).start('Order it');
  const id = await cutOff(script);
  const second = mockModel(['Ordered.']);
  await make([], { llm: second }).start('Order it', { resumeRunId: id });
  expect(second.requests[0].messages).toEqual(whole.requests[2].messages);
});

it('counts a round of Python that has its result, but not its end', async () => {
  const id = 'python';
  await journal.openRun(id, { agent: 'Shop', task: 'Order it' });
  const message = { role: 'assistant', content: '', tool_calls: [{ id: 'c1', type: 'function', function: { name: 'pay', arguments: '{"n":1}' } }] };
  await journal.append([
    { runId: id, seq: 0, kind: 'model_decision', payload: { message } },
    { runId: id, seq: 0, kind: 'tool_call', payload: { name: 'pay', args: { n: 1 }, tool_call_id: 'c1', idempotency_key: 'k' } },
    { runId: id, seq: 0, kind: 'tool_result', payload: { tool_call_id: 'c1', result: 'paid 1' } },
  ]);
  const model = mockModel(['Ordered.']);
  // A tool that must be called is for the first round only.
  await make([], { llm: model }).start('Order it', { resumeRunId: id, toolChoice: 'required' });
  expect(model.requests[0].params.toolChoice).toBe('auto');
});

it('is cancelled, when that comes before the model is asked', async () => {
  const id = await cutOff([call('c1', 'pay', { n: 1 })]);
  await expect(make([]).start('Order it', { resumeRunId: id, signal: AbortSignal.abort() })).rejects.toMatchObject({ code: 'CANCELLED' });
  expect((await journal.runMeta(id))?.status).toBe('cancelled');
});

it('restores once when the answer is asked for again', async () => {
  const id = await cutOff([call('c1', 'pay', { n: 1 })]);
  const model = mockModel([modelError(503), 'bad', call('c2', 'pay', { n: 2 }), 'good']);
  await expect(make([], { llm: model, retry: { maxRetries: 1, baseDelay: 0.001 }, guardrails: (text: string) => text === 'good' })
    .start('Order it', { resumeRunId: id })).resolves.toBe('good');
  expect(model.requests.map(({ messages }) => messages.filter(({ role }) => role === 'tool').length)).toEqual([1, 1, 1, 2]);
  expect(paid).toEqual(['1', '2']);
});

it('asks for approval of a call that had not begun, and not of one that is not run', async () => {
  const id = 'r1';
  const message = (callId: string) => ({ message: { role: 'assistant', content: '', tool_calls: [{ id: callId, type: 'function', function: { name: 'pay', arguments: '{"n":1}' } }] }, round: 0 });
  await journal.openRun(id, { agent: 'Shop', task: 'Order it' });
  await journal.append([
    { runId: id, seq: 0, kind: 'model_decision', payload: message('c1') }, { runId: id, seq: 1, kind: 'model_decision', payload: message('c2') },
    { runId: id, seq: 0, kind: 'tool_call', payload: { name: 'pay', args: { n: 1 }, tool_call_id: 'c1', idempotency_key: 'k' } },
  ]);
  const asked: string[] = [];
  const approval = new ApprovalManager();
  approval.onApprovalRequest(async ({ toolName }) => { asked.push(toolName); return true; });
  const events: string[] = [];
  for await (const event of make(['Ordered.'], { approval, stream: true })
    .streamEvents('Order it', { resumeRunId: id })) {
    events.push(event.type === 'tool_result' ? `${event.callId} ${event.ok}` : event.type);
  }
  expect(asked).toEqual(['pay']);
  expect(paid).toEqual(['1']);
  expect(events).toEqual(['tool_call', 'c1 false', 'tool_call', 'c2 true', 'text', 'finish']);
});

it.each(['stream', 'streamEvents'] as const)('goes on with %s', async (method) => {
  const id = await cutOff([call('c1', 'pay', { n: 1 })]);
  let text = '';
  for await (const piece of make(['Ordered.'], { stream: true })[method]('Order it', { resumeRunId: id })) {
    if (typeof piece === 'string') text += piece;
    else if (piece.type === 'text') text += piece.delta;
  }
  expect(text).toBe('Ordered.');
  expect(paid).toEqual(['1']);
  expect(await journal.runMeta(id)).toMatchObject({ status: 'succeeded' });
});

it('tells the whole run in its outcome', async () => {
  const id = await cutOff([call('call_0', 'pay', { n: 1 })]);
  const run = await make([call('call_0', 'pay', { n: 2 }), 'Ordered.']).run('Order it', { resumeRunId: id, returnOutcome: true });
  expect(run).toMatchObject({ succeeded: true, output: 'Ordered.' });
  expect(run.steps.map(({ toolCalls }) => toolCalls)).toEqual([
    [{ callId: 'call_0', name: 'pay', args: { n: 1 }, ok: true, output: 'paid 1' }],
    [{ callId: 'call_0', name: 'pay', args: { n: 2 }, ok: true, output: 'paid 2' }], []]);
  expect(run.messages.map(({ role }) => role)).toEqual(['user', 'assistant', 'tool', 'assistant', 'tool', 'assistant']);
});

it('gives a checked value', async () => {
  const id = await cutOff([call('c1', 'pay', { n: 1 })]);
  const output = { type: 'object', properties: { n: { type: 'number' } }, required: ['n'] } as const;
  await expect(make(['{"n":1}', '{"n":1}']).start('Order it', { output, resumeRunId: id })).resolves.toEqual({ n: 1 });
});

it('goes on inside the tool of another durable run', async () => {
  const id = await cutOff([call('c1', 'pay', { n: 1 })]);
  const goOn = tool({ name: 'go_on', description: 'x', execute: () => make(['Ordered.']).start('Order it', { resumeRunId: id }) });
  const outer = make([call('c1', 'go_on'), 'Done.'], { tools: [goOn] });
  await outer.start('Go');
  expect(outer.lastDurableRunId).not.toBe(id);
  expect(await journal.runMeta(id)).toMatchObject({ status: 'succeeded' });
});

it('does not hand work to another agent a second time, nor to one that is a tool', async () => {
  const id = 'r1';
  const calls = [['c1', 'transfer_to_expert', {}], ['c2', 'helper', { input: 'x' }]] as const;
  await journal.openRun(id, { agent: 'Shop', task: 'Order it' });
  for (const [seq, [callId, name, args]] of calls.entries()) {
    await journal.append([
      { runId: id, seq, kind: 'model_decision', payload: { message: { role: 'assistant', content: '', tool_calls: [{ id: callId, type: 'function', function: { name, arguments: JSON.stringify(args) } }] }, round: 0 } },
      { runId: id, seq, kind: 'tool_call', payload: { name, args, tool_call_id: callId } }]);
  }
  const helper = make(['x'], { name: 'Helper' });
  const expert = make(['x'], { name: 'Expert' });
  const agent = make(['Ordered.'], { tools: [helper.asTool('Helps', 'helper')], handoffs: [expert] });
  await expect(agent.start('Order it', { resumeRunId: id })).resolves.toBe('Ordered.');
  expect(agent.getHistory().filter(({ role }) => role === 'tool').map(({ content }) => content)).toEqual([REFUSED, REFUSED]);
});

it('does not take what passes work on, or sends what the model wrote, for a reader by its name', async () => {
  const id = 'r1';
  const names = ['get_help', 'search_docs', 'list_orders', 'query_database', 'fetch_url'];
  await journal.openRun(id, { agent: 'Shop', task: 'Order it' });
  for (const [seq, name] of names.entries()) {
    await journal.append([
      { runId: id, seq, kind: 'model_decision', payload: { message: { role: 'assistant', content: '', tool_calls: [{ id: `c${seq}`, type: 'function', function: { name, arguments: '{"input":"x"}' } }] }, round: 0 } },
      { runId: id, seq, kind: 'tool_call', payload: { name, args: { input: 'x' }, tool_call_id: `c${seq}` } }]);
  }
  // Each of these agents would pay again.
  const other = () => make([call('c1', 'pay', { n: 1 }), 'x'], { name: 'Other', durable: false });
  const agent = make([({ messages }) => { asked = messages; return 'Ordered.'; }], {
    tools: [
      other().asTool('Helps', 'search_docs'), new SubagentTool(other(), { name: 'list_orders' }),
      ...['query_database', 'fetch_url'].map((name) => tool({ name, description: 'x', execute: () => { paid.push(name); return 'ok'; } })),
    ],
    handoffs: [new Handoff({ agent: other(), name: 'get_help' })],
  });
  let asked: any[] = [];
  await agent.start('Order it', { resumeRunId: id });
  expect(paid).toEqual([]);
  const results = asked.filter(({ role }) => role === 'tool').map(({ content }) => content);
  expect(results).toEqual(names.map(() => REFUSED));
  // The model must not take it for a tool that did nothing.
  expect(JSON.parse(results[0]).error).toMatch(/may have done its work.* do not call it again/i);
});

it('goes on with a run that Python wrote', async () => {
  const id = 'py-1';
  await journal.openRun(id, { agent: 'Shop', task: 'Order it' });
  // As `praisonaiagents/agent/durable.py` writes: each call a message of its own, no round, the result as JSON.
  const rows = (seq: number, callId: string, more: object[]) => [
    { seq, kind: 'model_decision', payload: { message: { role: 'assistant', content: '', tool_calls: [{ id: callId, type: 'function', function: { name: 'pay', arguments: '{"n": 1}' } }] } } },
    { seq, kind: 'tool_call', payload: { name: 'pay', args: { n: 1 }, tool_call_id: callId, idempotency_key: `${id}:${seq}:pay` } }, ...more];
  await journal.append([
    ...rows(0, 'c1', [{ seq: 0, kind: 'tool_result', payload: { tool_call_id: 'c1', result: { ok: 1 } } }, { seq: 0, kind: 'iteration', payload: { index: 0 } }]),
    ...rows(1, 'c2', []), ...rows(2, 'c3', [{ seq: 2, kind: 'tool_result', payload: { tool_call_id: 'c3', result: 'fine' } }, { seq: 1, kind: 'iteration', payload: { index: 1 } }]),
    ...rows(3, 'c2', []),
  ].map((row) => ({ runId: id, ...row }) as any));
  const agent = make([call('c5', 'pay', { n: 5 }), 'Ordered.']);
  await expect(agent.start('Order it', { resumeRunId: id })).resolves.toBe('Ordered.');
  expect(agent.getHistory().filter(({ role }) => role === 'tool').map(({ content }) => content)).toEqual(['{"ok":1}', 'fine', REFUSED, REFUSED, 'paid 5']);
  expect(paid).toEqual(['5']);
  expect((await journal.events(id)).filter(({ kind }) => kind === 'iteration').map(({ seq }) => seq)).toEqual([0, 1, 2, 3]);
});

describe('sends a request that the provider takes', () => {
  /** A server that answers from `replies`, and what it was asked. */
  const serverOf = (replies: object[]) => {
    const asked: any[] = [];
    const fetch = (async (_url: unknown, init: { body: string }) => {
      asked.push(JSON.parse(init.body));
      const reply = replies.shift();
      return new Response(JSON.stringify(reply ?? { error: { message: 'down' } }), { status: reply ? 200 : 503, headers: { 'content-type': 'application/json' } });
    }) as unknown as typeof globalThis.fetch;
    return { fetch, asked };
  };
  /** The body of the first request of a second process. */
  const resumed = async (more: object, replies: object[], answer: object) => {
    const first = make([], { apiKey: 'k', ...more, fetch: serverOf(replies).fetch });
    await expect(first.start('Order it')).rejects.toThrow();
    const { fetch, asked } = serverOf([answer]);
    await expect(make([], { apiKey: 'k', ...more, fetch }).start('Order it', { resumeRunId: first.lastDurableRunId })).resolves.toBe('Ordered.');
    expect(paid).toEqual(['1']);
    expect(asked).toHaveLength(1);
    return asked[0];
  };

  it('Claude, whose thoughts are gone: it is not asked to think in this turn', async () => {
    const usage = { input_tokens: 1, output_tokens: 1 };
    const message = (content: object[], stop_reason: string) => ({ id: 'm', type: 'message', role: 'assistant', model: 'x', content, stop_reason, usage });
    const body = await resumed({ llm: 'anthropic/claude-sonnet-4-5', reasoningEffort: 'high' },
      [message([{ type: 'thinking', thinking: 'hm', signature: 's' }, { type: 'tool_use', id: 't1', name: 'pay', input: { n: 1 } }], 'tool_use')],
      message([{ type: 'text', text: 'Ordered.' }], 'end_turn'));
    expect(body.thinking?.type ?? 'disabled').toBe('disabled');
    expect(body.messages.slice(-2)).toMatchObject([
      { role: 'assistant', content: [{ type: 'tool_use', id: 't1', name: 'pay', input: { n: 1 } }] },
      { role: 'user', content: [{ type: 'tool_result', tool_use_id: 't1', content: 'paid 1' }] }]);
  });

  it('Gemini, with the signature that it put on the call', async () => {
    const answer = (part: object) => ({ candidates: [{ content: { role: 'model', parts: [part] }, finishReason: 'STOP' }], usageMetadata: {} });
    const body = await resumed({ llm: 'google/gemini-3-pro-preview' },
      [answer({ functionCall: { name: 'pay', args: { n: 1 } }, thoughtSignature: 'sig' })], answer({ text: 'Ordered.' }));
    expect(body.contents.slice(-2)).toMatchObject([
      { role: 'model', parts: [{ functionCall: { name: 'pay', args: { n: 1 } }, thoughtSignature: 'sig' }] },
      { parts: [{ functionResponse: { name: 'pay' } }] }]);
  });

  it('OpenAI and DeepSeek', async () => {
    const answer = (message: object, finish_reason: string) => ({ id: 'x', object: 'chat.completion', model: 'x', choices: [{ index: 0, message: { role: 'assistant', content: null, ...message }, finish_reason }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } });
    const calls = { tool_calls: [{ id: 'c1', type: 'function', function: { name: 'pay', arguments: '{"n":1}' } }] };
    for (const more of [{ llm: 'openai/gpt-4o-mini' }, { llm: 'deepseek-reasoner', baseURL: 'https://api.deepseek.com/v1' }]) {
      paid = [];
      const body = await resumed(more, [answer({ ...calls, reasoning_content: 'hm' }, 'tool_calls')], answer({ content: 'Ordered.' }, 'stop'));
      expect(body.messages.slice(-2)).toMatchObject([{ role: 'assistant', ...calls }, { role: 'tool', tool_call_id: 'c1', content: 'paid 1' }]);
      // DeepSeek refuses a message with calls that lacks it.
      if ('baseURL' in more) expect(typeof body.messages[body.messages.length - 2].reasoning_content).toBe('string');
    }
  });
});

describe('with a sessionId', () => {
  const rows = (db: any, sessionId: string) => db.getMessages(sessionId) as Promise<Array<{ role: string; content: string }>>;
  const store = async () => new (await import('../../../src/session/file-store')).SessionFileStore(join(dir, 'sessions')) as any;
  const texts = (saved: Array<{ role: string; content: string | null }>) => saved.map(({ role, content }) => `${role}: ${content}`);
  const WHOLE = ['user: Hi', 'assistant: Hello.', 'user: Order it', 'assistant: ', 'tool: paid 1', 'assistant: Ordered.'];

  it('keeps each turn once, wherever its rows were cut off', async () => {
    for (const failAt of [0, 1, 2, 3, 4]) {
      paid = [];
      const db = await store();
      const sessionId = `s${failAt}`;
      await make(['Hello.'], { db, sessionId, durable: false }).start('Hi');
      // The program ends after `failAt` rows of the turn.
      const first = make([call('c1', 'pay', { n: 1 }), 'Ordered.'], { db, sessionId });
      const save = db.saveMessage.bind(db);
      let saved = 0;
      db.saveMessage = (message: unknown) => (saved++ < failAt ? save(message) : Promise.resolve());
      const close = jest.spyOn(RunJournal.prototype, 'closeRun').mockResolvedValue();
      await first.start('Order it');
      close.mockRestore();
      const id = first.lastDurableRunId!;
      await journal.openRun(id);

      const model = mockModel(['Ordered.', 'Bye.']);
      const second = make([], { llm: model, db: await store(), sessionId });
      await expect(second.start('Order it', { resumeRunId: id })).resolves.toBe('Ordered.');
      expect(second.lastStopReason).toBe('completed');
      expect(second.getResult()).toBe('Ordered.');
      // All rows were there: only the end of the run was missing.
      expect(model.requests).toHaveLength(failAt === 4 ? 0 : 1);
      if (failAt < 4) expect(texts(model.requests[0].messages as any).slice(1)).toEqual(WHOLE.slice(0, -1));
      expect(paid).toEqual(['1']);
      expect(texts(await rows(await store(), sessionId))).toEqual(WHOLE);
      expect(await journal.runMeta(id)).toMatchObject({ status: 'succeeded' });
      await second.start('Thanks');
      expect(texts(model.requests[model.requests.length - 1].messages as any).slice(1)).toEqual([...WHOLE, 'user: Thanks']);
    }
  });

  it('does not take a text before a tool for the answer, in a store without a place for tool calls', async () => {
    const db = await store();
    const id = await cutOff([{ text: 'I am paying.', toolCalls: [call('c1', 'pay', { n: 1 })] } as any], { db, sessionId: 's' });
    await db.saveMessage({ id: `durable:${id}:0`, sessionId: 's', role: 'user', content: 'Order it', createdAt: 1 });
    await db.saveMessage({ id: `durable:${id}:1`, sessionId: 's', role: 'assistant', content: 'I am paying.', createdAt: 2 });
    await expect(make(['Ordered.'], { db, sessionId: 's' }).start('Order it', { resumeRunId: id })).resolves.toBe('Ordered.');
  });

  it.each(['stream', 'streamEvents'] as const)('shows an answer that was saved before, with %s', async (method) => {
    const db = await store();
    const id = await cutOff([call('c1', 'pay', { n: 1 })], { db, sessionId: 's' });
    await db.saveMessage({ id: `durable:${id}:answer`, sessionId: 's', role: 'assistant', content: 'Ordered.', createdAt: 2 });
    let text = '';
    for await (const piece of make([], { db, sessionId: 's', stream: true })[method]('Order it', { resumeRunId: id })) {
      if (typeof piece === 'string') text += piece;
      else if (piece.type === 'text') text += piece.delta;
    }
    expect(text).toBe('Ordered.');
  });

  it('leaves a turn out that is half there until its run goes on', async () => {
    const db = await store();
    await db.saveMessage({ id: 'durable:r1:0', sessionId: 's', role: 'user', content: 'Order it', createdAt: 1 });
    await db.saveMessage({ id: 'durable:r1:1', sessionId: 's', role: 'assistant', content: '', toolCalls: [call('c1', 'pay')], createdAt: 2 });
    const model = mockModel(['Hello.']);
    await make([], { llm: model, db, sessionId: 's' }).start('Hi');
    expect(texts(model.requests[0].messages as any).slice(1)).toEqual(['user: Hi']);
  });

  it('goes on with the run in a database that keeps runs', async () => {
    const { MemoryDbAdapter } = await import('../../../src/db');
    const db = new MemoryDbAdapter();
    const id = await cutOff([call('c1', 'pay', { n: 1 })], { db, sessionId: 's' });
    expect(await db.getRun(id)).toMatchObject({ status: 'failed' });
    await make(['Ordered.'], { db, sessionId: 's' }).start('Order it', { resumeRunId: id });
    expect(await db.getRun(id)).toMatchObject({ status: 'completed' });
    expect(await db.listRuns('s')).toHaveLength(1);
  });
});
