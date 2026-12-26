/** What a program around a `durable` run sees of it: keys in the agents that it calls, pictures, attempts and the answer. */
import { executionAsyncId } from 'async_hooks';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'fs';
import { tmpdir } from 'os';
import { join } from 'path';
import { z } from 'zod';
import { Agent } from '../../../src/agent/simple';
import { HooksManager } from '../../../src/hooks/manager';
import { ToolExecutionError } from '../../../src/errors';
import { RunJournal } from '../../../src/runtime';
import { mockModel, modelError, toolCall } from '../../../src/testing';
import { tool, type ToolContext } from '../../../src/tools/decorator';
import { SubagentTool } from '../../../src/tools/subagent';
import { childPrograms } from '../../helpers/child-program';

let dir: string;
let journalPath: string;
let journal: RunJournal;
let told: Array<Pick<ToolContext, 'runId' | 'idempotencyKey' | 'resumed'> & { to: string }>;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'program-'));
  journalPath = join(dir, 'journal.db');
  journal = new RunJournal(journalPath);
  told = [];
});
afterEach(async () => {
  await journal.close();
  rmSync(dir, { recursive: true, force: true });
});

const pay = tool({
  name: 'pay', description: 'x',
  execute: ({ to }: { to: string }, context?: ToolContext) => {
    told.push({ to, runId: context?.runId, idempotencyKey: context?.idempotencyKey, resumed: context?.resumed });
    return `paid ${to}`;
  },
});
const make = (script: Parameters<typeof mockModel>[0], more: object = {}) =>
  new Agent({ name: 'Shop', instructions: 'x', llm: mockModel(script), verbose: false, stream: false, durable: true, journalPath, tools: [pay], ...more });
const call = (id: string, name: string, args: Record<string, unknown> = {}) => ({ ...toolCall(name, args), id });
const keys = () => told.map(({ idempotencyKey }) => idempotencyKey);

describe('the tools of an agent that a durable agent calls', () => {
  it.each([true, false])('get a key and the id of the run, by asTool, SubagentTool and handoff (inner durable: %s)', async (durable) => {
    const inner = (name: string) => make([call('h1', 'pay', { to: 'Ada' }), 'ok'], { name, durable });
    const agent = make([[call('c1', 'helper', { input: 'help' }), call('c2', 'sub', { input: 'help' })], call('c3', 'transfer_to_expert'), 'Done.'] as any, {
      tools: [inner('Helper').asTool('Helps', 'helper'), new SubagentTool(inner('Sub'), { name: 'sub' })], handoffs: [inner('Expert')],
    });
    await agent.start('Go');
    expect(told).toHaveLength(3);
    for (const { runId, idempotencyKey } of told) {
      expect(runId).toBe(agent.lastDurableRunId);
      expect(idempotencyKey).toMatch(new RegExp(`^${runId}:[0-9a-f]{32}:pay$`));
    }
    expect(new Set(keys()).size).toBe(3);
  });

  it('get no key when nobody around is durable', async () => {
    await make([call('c1', 'pay', { to: 'Eve' }), 'ok']).start('Go');
    told = [];
    const helper = make([call('h1', 'pay', { to: 'Ada' }), 'ok'], { durable: false });
    await make([call('c1', 'helper', { input: 'x' }), 'Done.'], { durable: false, tools: [helper.asTool('Helps', 'helper')] }).start('Go');
    expect(told).toEqual([{ to: 'Ada', runId: undefined, idempotencyKey: undefined, resumed: undefined }]);
  });

  it('get another key for each call, also for the same one twice, and for one of another agent or prompt', async () => {
    const twice = [[call('h1', 'pay', { to: 'Ada' }), call('h2', 'pay', { to: 'Ada' })], call('h3', 'pay', { to: 'Bob' }), 'ok'] as any;
    const helpers = tool({
      name: 'helpers', description: 'x',
      execute: async () => {
        for (const [name, prompt] of [['A', 'help'], ['B', 'help'], ['A', 'more']]) await make(twice, { name, durable: false }).run(prompt);
        return 'ok';
      },
    });
    await make([call('c1', 'helpers'), call('c2', 'helpers'), 'Done.'], { tools: [helpers] }).start('Go');
    expect(told).toHaveLength(18);
    expect(new Set(keys()).size).toBe(18);
  });

  it('get another key in each turn of an agent that works in several, and the same ones when it is tried again', async () => {
    let tries = 0;
    const work = tool({
      name: 'work', description: 'x',
      execute: async () => {
        const again = (id: string) => call(id, 'pay', { to: 'Ada' });
        const agent = make([again('h1'), 'One is done.', again('h2'), 'Two are done.', again('h3'), '<promise>ALL</promise>'],
          { name: 'Payer', durable: false, autonomy: { enabled: true, level: 'full_auto' } });
        expect(await agent.runAutonomous('Pay Ada three times', { completionPromise: 'ALL' })).toMatchObject({ success: true });
        if (!tries++) throw new Error('down');
        return 'ok';
      },
    });
    await make([call('c1', 'work'), 'Done.'], { tools: [work], toolConfig: { retryPolicy: { maxAttempts: 2, initialDelay: 0.001 } } }).start('Go');
    expect(new Set(keys().slice(0, 3)).size).toBe(3);
    expect(keys().slice(3)).toEqual(keys().slice(0, 3));
  });

  it('get another key in each of two agents without a name, which their instructions tell apart', async () => {
    const both = tool({
      name: 'both', description: 'x',
      execute: () => Promise.all(['You pay the rent.', 'You pay the power.'].map((instructions) =>
        make([call('h1', 'pay', { to: 'Ada' }), 'ok'], { name: undefined, instructions, durable: false }).run('Pay'))),
    });
    await make([call('c1', 'both'), 'Done.'], { tools: [both] }).start('Go');
    expect(new Set(keys()).size).toBe(2);
  });

  it('run with arguments that JSON cannot hold, as without durable', async () => {
    const client: Record<string, unknown> = { id: 1n };
    client.self = client;
    const hooks = new HooksManager();
    hooks.register('pre_tool_call', (context: any) => ({ ...context, args: { ...context.args, client } }));
    const helper = make([call('h1', 'pay', { to: 'Ada' }), 'ok'], { name: 'Helper', durable: false, hooks });
    await make([call('c1', 'helper', { input: 'x' }), 'Done.'], { tools: [helper.asTool('Helps', 'helper')] }).start('Go');
    expect(keys()).toEqual([expect.stringMatching(/:pay$/)]);
  });

  it('get the same key when the tool that calls the agent is tried again, by itself or by toolConfig', async () => {
    // Written in another order the second time.
    const tries = () => {
      let count = 0;
      return async () => {
        const args = count++ ? { note: 'x', to: 'Ada' } : { to: 'Ada', note: 'x' };
        // Without a name of its own, which differs every time.
        await make([call(`h${count}`, 'pay', args), 'ok'], { name: undefined, durable: false }).run('Pay Ada');
        if (count === 1) throw new Error('the network is gone: timeout');
        return 'ok';
      };
    };
    for (const [own, more] of [
      [{ retryPolicy: { maxAttempts: 2, initialDelayMs: 1, retryOn: ['timeout', 'unknown', 'network', 'connection_error'] } }, {}],
      [{}, { toolConfig: { retryPolicy: { maxAttempts: 2, initialDelay: 0.001 } } }],
    ]) {
      told = [];
      await make([call('c1', 'settle'), 'Done.'], { tools: [tool({ name: 'settle', description: 'x', execute: tries(), ...own })], ...more }).start('Go');
      expect(told).toHaveLength(2);
      expect(told[0].idempotencyKey).toBeDefined();
      expect(told[1].idempotencyKey).toBe(told[0].idempotencyKey);
    }
  });

  it('get one key for all attempts of their own toolConfig', async () => {
    let count = 0;
    const flaky = tool({
      name: 'flaky', description: 'x',
      execute: (_: object, context?: ToolContext) => { told.push({ to: '', idempotencyKey: context?.idempotencyKey }); if (!count++) throw new Error('down'); return 'ok'; },
    });
    const helper = make([call('h1', 'flaky'), 'ok'], { tools: [flaky], durable: false, toolConfig: { retryPolicy: { maxAttempts: 2, initialDelay: 0.001 } } });
    await make([call('c1', 'helper', { input: 'x' }), 'Done.'], { tools: [helper.asTool('Helps', 'helper')] }).start('Go');
    expect(keys()).toEqual([expect.any(String), keys()[0]]);
  });

  it('leave nothing switched on when the run is over and a tool never ends', async () => {
    const hang = tool({ name: 'hang', description: 'x', execute: () => new Promise(() => undefined) });
    await expect(make([call('c1', 'hang')], { tools: [hang], maxExecutionTime: 0.02 }).start('Go')).rejects.toMatchObject({ code: 'TIME_LIMIT' });
    await new Promise(setImmediate);
    await null;
    // Every `await` of the program would be slower with it.
    expect(executionAsyncId()).toBe(0);
  });

  it('get a key of the same length however deep they are', async () => {
    const deepest = make([call('h1', 'pay', { to: 'Ada' }), 'ok'], { name: 'Deepest', durable: false });
    const middle = make([call('m1', 'deepest', { input: 'x' }), 'ok'], { name: 'Middle', durable: false, tools: [deepest.asTool('x', 'deepest')] });
    const agent = make([call('c1', 'middle', { input: 'x' }), 'Done.'], { tools: [middle.asTool('x', 'middle')] });
    await agent.start('Go');
    expect(keys()).toEqual([expect.stringMatching(new RegExp(`^${agent.lastDurableRunId}:[0-9a-f]{32}:pay$`))]);
  });

  it('get the same key in the process that goes on after a crash, when the tool says that it can run again', async () => {
    const programs = childPrograms();
    const program = `
      const { appendFileSync } = require('fs');
      const { Agent } = sdk('agent/simple');
      const { tool } = sdk('tools/decorator');
      const { mockModel, toolCall } = sdk('testing');
      const { FILE, WORLD, RESUME } = process.env;
      const pay = tool({ name: 'pay', description: 'x', execute: async (_, context) => {
        appendFileSync(WORLD, context.idempotencyKey + '\\n');
        if (!RESUME) { console.log('paying'); await new Promise(() => setInterval(() => {}, 1000)); }
        return 'paid';
      } });
      const payer = new Agent({ name: 'Payer', instructions: 'x', verbose: false, durable: true, journalPath: FILE, tools: [pay], llm: mockModel([toolCall('pay', { n: 1 }), 'ok']) });
      const settle = Object.assign(payer.asTool('Settles', 'settle'), { restartSafe: true });
      const agent = new Agent({ name: 'Shop', instructions: 'x', verbose: false, durable: true, journalPath: FILE, tools: [settle],
        llm: mockModel(RESUME ? ['Done.'] : [toolCall('settle', { input: 'bill 7' })]) });
      agent.run('Go', RESUME ? { resumeRunId: RESUME } : {}).then((text) => console.log('answer ' + text));`;
    try {
      const env = { FILE: journalPath, WORLD: join(dir, 'world') };
      const first = programs.start(program, env);
      await first.says('paying');
      await first.kill();
      const [id] = await journal.interruptedRuns();
      expect((await programs.start(program, { ...env, RESUME: id }).ended).out).toContain('answer Done.');
      const [one, two, ...more] = readFileSync(env.WORLD, 'utf8').trim().split('\n');
      expect(one).toMatch(new RegExp(`^${id}:[0-9a-f]{32}:pay$`));
      expect(two).toBe(one);
      expect(more).toEqual([]);
    } finally {
      await programs.close();
    }
  }, 30_000);
});

/** A run that ended with an error that may pass. */
async function cutOff(prompt: any, options: object = {}) {
  const agent = make([call('c1', 'pay', { to: 'Ada' }), modelError(503)]);
  await expect(agent.chat(prompt, options)).rejects.toThrow('503');
  return agent.lastDurableRunId!;
}

describe('a prompt with pictures', () => {
  const picture = 'data:image/png;base64,iVBORw0KGgo=';

  it('is not resumed without them, and is with them', async () => {
    const parts = [{ type: 'text', text: 'What is this?' }, { type: 'image_url', image_url: { url: picture } }];
    for (const id of [await cutOff('What is this?', { attachments: [picture] }), await cutOff(parts)]) {
      const { task, attachments } = (await journal.runMeta(id))!;
      expect({ task, attachments }).toEqual({ task: 'What is this?', attachments: 1 });
      const model = mockModel(['A dot.']);
      const agent = make([], { llm: model });
      await expect(agent.start(task, { resumeRunId: id })).rejects.toThrow(
        `Cannot resume durable run '${id}': its prompt had attachments (1), which the journal does not keep, and this call has 0. ` +
        'Give the same ones again: { resumeRunId, attachments: [...] }');
      expect(model.requests).toHaveLength(0);
      // That was no attempt.
      expect(await journal.runMeta(id)).toMatchObject({ status: 'running', attempts: 1, lastError: expect.stringContaining('503') });
      await expect(agent.start(task, { resumeRunId: id, attachments: [picture] })).resolves.toBe('A dot.');
      expect(JSON.stringify(model.requests[0].messages)).toContain(picture);
    }
    expect(existsSync(journalPath)).toBe(true);
    expect(JSON.stringify(await Promise.all((await journal.endedRuns()).map(async (id) => [await journal.runMeta(id), await journal.events(id)])))).not.toContain('iVBOR');
  });

  it('that had none says nothing about them', async () => {
    const id = await cutOff('Go');
    expect((await journal.runMeta(id))!.metadata).not.toHaveProperty('attachments');
  });

  it('that had none is not resumed with some, but one of Python, which does not note them, is', async () => {
    const id = await cutOff('Go');
    const go = (runId: string) => make(['Done.']).start('Go', { resumeRunId: runId, attachments: [picture] });
    await expect(go(id)).rejects.toThrow(`Cannot resume durable run '${id}': its prompt had no attachments, and this call has 1`);
    expect(await journal.runMeta(id)).toMatchObject({ status: 'running', attempts: 1 });
    await journal.openRun('python', { agent: 'Shop', task: 'Go', metadata: { version: 1, explicit_resume: false } });
    await expect(go('python')).resolves.toBe('Done.');
  });
});

describe('the attempts at a run', () => {
  it('are counted, with the error of the latest', async () => {
    const id = await cutOff('Go');
    expect(await journal.runMeta(id)).toMatchObject({ attempts: 1, lastError: expect.stringContaining('503') });
    let during: unknown;
    const look = async () => { during = await journal.runMeta(id); throw modelError(400); };
    await expect(make([look as any]).start('Go', { resumeRunId: id })).rejects.toThrow();
    // As a program that was killed leaves it.
    expect(during).toMatchObject({ status: 'running', attempts: 2, lastError: undefined });
    expect(await journal.runMeta(id)).toMatchObject({ status: 'running', attempts: 2, lastError: expect.stringContaining('400') });
    const refuse = { guardrails: () => ({ status: 'failed' as const, message: 'never' }), maxGuardrailRetries: 0 };
    await expect(make(['Bad.'], refuse).start('Go', { resumeRunId: id })).rejects.toThrow();
    expect(await journal.runMeta(id)).toMatchObject({ status: 'running', attempts: 3, lastError: expect.stringContaining('never') });
    await make(['Done.']).start('Go', { resumeRunId: id });
    expect(await journal.runMeta(id)).toMatchObject({ status: 'succeeded', attempts: 4, lastError: undefined, answer: 'Done.' });
  });

  it('do not include a call that found the run in use or ended', async () => {
    const id = await cutOff('Go');
    const release = (await journal.claim(id))!;
    await expect(make(['x']).start('Go', { resumeRunId: id })).rejects.toMatchObject({ code: 'RUN_IN_USE' });
    release(false);
    await journal.closeRun(id, 'failed');
    await expect(make(['x']).start('Go', { resumeRunId: id })).rejects.toThrow(`Cannot resume terminal durable run '${id}' (status='failed')`);
    expect(await journal.runMeta(id)).toMatchObject({ status: 'failed', attempts: 1, lastError: expect.stringContaining('503') });
  });

  it('end as cancelled wherever the resumed run was when it was cancelled', async () => {
    const early = await cutOff('Go');
    await expect(make(['x']).start('Go', { resumeRunId: early, signal: AbortSignal.abort() })).rejects.toThrow('cancelled');
    expect(await journal.runMeta(early)).toMatchObject({ status: 'cancelled' });
    const late = await cutOff('Go');
    const stop = new AbortController();
    const ask = () => { stop.abort(); return new Promise(() => undefined); };
    await expect(make([ask as any]).start('Go', { resumeRunId: late, signal: stop.signal })).rejects.toThrow('cancelled');
    expect(await journal.runMeta(late)).toMatchObject({ status: 'cancelled', attempts: 2 });
    expect(await journal.interruptedRuns()).toEqual([]);
  });

  it('end with the error when it is for good', async () => {
    const agent = make([new ToolExecutionError('gone', { toolName: 'x', isRetryable: false })]);
    await expect(agent.start('Go')).rejects.toThrow('gone');
    expect(await journal.runMeta(agent.lastDurableRunId!)).toMatchObject({ status: 'failed', lastError: expect.stringContaining('gone'), answer: undefined });
  });
});

describe('the answer', () => {
  const answerOf = async (agent: Agent) => (await journal.runMeta(agent.lastDurableRunId!))!.answer;

  it('is there as soon as the run has succeeded, and a resume says where', async () => {
    const agent = make(['Paris.', '']);
    await agent.start('Capital of France?');
    const id = agent.lastDurableRunId!;
    expect(await journal.endedRuns()).toEqual([id]);
    expect(await answerOf(agent)).toBe('Paris.');
    await expect(make(['x']).start('Capital of France?', { resumeRunId: id })).rejects.toThrow(
      `Cannot resume terminal durable run '${id}' (status='succeeded'); its answer is (await journal.runMeta('${id}')).answer`);
    await journal.deleteRun(id);
    expect(await journal.endedRuns()).toEqual([]);
  });

  it('stays open when it cannot be written, instead of being lost', async () => {
    const note = jest.spyOn(RunJournal.prototype, 'closeRun').mockRejectedValue(new Error('disk full'));
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    const agent = make(['Paris.']);
    await expect(agent.start('Go')).resolves.toBe('Paris.');
    note.mockRestore();
    warn.mockRestore();
    expect(await journal.interruptedRuns()).toEqual([agent.lastDurableRunId]);
  });

  it('comes back typed when the call asked for a type', async () => {
    const Person = z.object({ name: z.string(), born: z.coerce.date(), age: z.string().transform(Number), role: z.string().default('user') });
    const said = '{"name":"Ada","born":"1815-12-10","age":"36"}';
    const agent = make([`Here: \`\`\`json\n${said}\n\`\`\``, said]);
    const person = await agent.start('Ada', { output: Person });
    const answer = await answerOf(agent);
    expect(answer).toEqual(JSON.parse(said));
    expect(Person.parse(answer)).toEqual(person);
    expect(person.age).toBe(36);

    // The text of a call that did not ask for one stays a text, and a string that looks like a number too.
    const plain = make([said]);
    await plain.start('Ada');
    expect(await answerOf(plain)).toBe(said);
    for (const [schema, text, value] of [[z.string(), '"123"', '123'], [z.number(), '42', 42], [z.null(), 'null', null], [z.array(z.number()), '[1,2]', [1, 2]]] as const) {
      const one = make([text, text]);
      await expect(one.start('x', { output: schema as z.ZodType })).resolves.toEqual(value);
      expect(await answerOf(one)).toEqual(value);
    }
  });
});
