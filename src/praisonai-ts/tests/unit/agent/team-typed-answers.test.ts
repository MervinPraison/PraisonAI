/** Checked answers of tasks, workflow steps and handoffs. Real HTTP, no model. */
import { startModelServer, type ModelScript, type ModelServer } from '../../helpers/http-model-server';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { z } from 'zod';
import { z as z4 } from 'zod/v4';
import { Agent, AgentFlow, AgentTeam, Parallel, Task, handoff, parallelHandoffs } from '../../../src';
import { EnhancedAgent } from '../../../src/agent/enhanced';
import { Logger } from '../../../src/utils/logger';
import { resetParityNotices } from '../../../src/utils/parity-notice';

const Facts = z.object({ topic: z.string(), found: z.array(z.string()) });
const Draft = z4.object({ title: z4.string(), words: z4.number().default(100) });
// What the schema makes of the answer is not what the model wrote.
const Review = z.object({ score: z.number(), on: z.string().transform((day) => new Date(day)) });

const FACTS = '{"topic":"tea","found":["green"]}';
const DRAFT = '{"title":"Tea"}';
const REVIEW = '{"score":8,"on":"2026-12-25"}';
const day = new Date('2026-12-25');

let server: ModelServer;
const serve = async (script: ModelScript) => {
  server = await startModelServer(script);
  Object.assign(process.env, { OPENAI_BASE_URL: server.url, OPENAI_API_KEY: 'test', OPENAI_MODEL_NAME: 'gpt-4o-mini' });
};
const savedEnv = { ...process.env };
afterEach(async () => {
  process.env = { ...savedEnv };
  jest.restoreAllMocks();
  await server?.close();
});

const quiet = { verbose: false };
const member = (name: string, over: object = {}) => new Agent({ name, instructions: name, verbose: false, ...over });
const said = (body: any): string => JSON.stringify(body.messages);
const byAgent = (replies: Record<string, string>): ModelScript =>
  ({ body }) => ({ text: replies[body.messages[0].content.split('\n')[0]] });
const good = { ANN: FACTS, BEN: DRAFT, CAT: REVIEW };
const threeTasks = () => [
  new Task({ name: 'facts', description: 'Find facts', agent: member('ANN'), output: Facts }),
  new Task({ name: 'draft', description: 'Write', agent: member('BEN'), output: Draft }),
  new Task({ name: 'review', description: 'Review', agent: member('CAT'), output: Review }),
] as const;
const read = async (events: AsyncIterable<any>) => {
  const seen: any[] = [];
  for await (const event of events) seen.push(event);
  return seen;
};

describe('a team', () => {
  it('has three typed agents in 15 lines or fewer', async () => {
    await serve([{ text: FACTS }, { text: DRAFT }, { text: REVIEW }]);

    const Facts = z.object({ topic: z.string(), found: z.array(z.string()) });
    const Draft = z.object({ title: z.string(), words: z.number().default(100) });
    const Review = z.object({ score: z.number(), on: z.coerce.date() });
    const agent = (instructions: string) => new Agent({ instructions });

    const facts = new Task({ description: 'Collect facts about tea', agent: agent('You research'), output: Facts });
    const draft = new Task({ description: 'Write an article', agent: agent('You write'), output: Draft });
    const review = new Task({ description: 'Review it', agent: agent('You review'), output: Review });
    await new AgentTeam({ tasks: [facts, draft, review] }).start();

    const summary = `${facts.value.found.length} fact, ${draft.value.words + 1} words, ${review.value.score.toFixed(1)}`;

    expect(summary).toBe('1 fact, 101 words, 8.0');
    expect(review.value.on).toEqual(day);
  });

  it('hands the text to the next task, and gives what start() always gave', async () => {
    await serve(byAgent(good));
    const [facts, draft, review] = threeTasks();
    expect(await new AgentTeam({ tasks: [facts, draft, review], ...quiet }).start()).toEqual([FACTS, DRAFT, REVIEW]);
    expect(said(server.requests[1].body)).toContain(JSON.stringify(`Here is the input: ${FACTS}`).slice(1, -1));
    expect(server.requests[0].body.response_format.json_schema.schema.properties).toHaveProperty('topic');
    expect(draft.result).toMatchObject({ raw: DRAFT, outputJson: { title: 'Tea' }, outputFormat: 'JSON', value: { title: 'Tea', words: 100 } });
  });

  it('works in parallel, also for a list and for runs that share the tasks', async () => {
    await serve(({ body }) => ({ text: said(body).includes('coffee') ? '[{"title":"Coffee"}]' : '[{"title":"Tea"}]', delayMs: 20 }));
    const list = new Task({ description: 'Write two', agent: member('BEN'), output: z4.array(Draft) });
    const other = new Task({ description: 'Write more', agent: member('ANN'), output: z4.array(Draft) });
    const team = new AgentTeam({ tasks: [list, other], process: 'parallel', ...quiet });
    const [tea, coffee] = await Promise.all(['tea', 'coffee'].map((about) => team.start(about, { returnResult: true })));
    expect([list.valueIn(tea)[0].title, list.valueIn(coffee)[0].title, other.valueIn(coffee)[0].words]).toEqual(['Tea', 'Coffee', 100]);
    expect(coffee.tasks[0].warnings).toBeUndefined();
    expect(list.value).toEqual(list.valueIn(tea));
  });

  it('works under a manager', async () => {
    const pick = (task_id: number, agent_name: string) => JSON.stringify({ task_id, agent_name, action: 'execute' });
    const picks = [pick(1, 'BEN'), pick(0, 'ANN'), JSON.stringify({ task_id: 0, agent_name: '', action: 'stop' })];
    await serve(({ body }) => {
      if (said(body).includes('current status of all tasks')) return { text: picks.shift() };
      return { text: said(body).includes('Find facts') ? FACTS : DRAFT };
    });
    const [facts, draft] = threeTasks();
    const result = await new AgentTeam({ tasks: [facts, draft], process: 'hierarchical', ...quiet }).start(undefined, { returnResult: true });
    expect([facts.valueIn(result).topic, draft.valueIn(result).words]).toEqual(['tea', 100]);
  });

  it('asks again for a wrong answer, and gives the value of the right one', async () => {
    await serve([{ text: '{"title":5}' }, { text: DRAFT }]);
    const [, draft] = threeTasks();
    const events = await read(new AgentTeam({ tasks: [draft], ...quiet }).streamEvents());
    expect(events.filter(({ type }) => type.startsWith('task_'))).toMatchObject([
      { type: 'task_start' },
      { type: 'task_retry', attempt: 2, reason: expect.stringContaining('title') },
      { type: 'task_finish', text: DRAFT, value: { title: 'Tea', words: 100 } },
    ]);
    expect(events[events.length - 1]).toMatchObject({ type: 'finish', text: DRAFT, result: { tasks: [{ value: { words: 100 } }] } });
    expect(said(server.requests[1].body)).toContain('Rejected output');
  });

  it('has no value for an answer that stays wrong', async () => {
    await serve(() => ({ text: '{"title":5}' }));
    const task = new Task({ name: 'draft', description: 'Write', agent: member('BEN'), output: Draft, maxRetries: 2 });
    const result = await new AgentTeam({ tasks: [task], ...quiet }).start(undefined, { returnResult: true });
    expect(server.requests).toHaveLength(2);
    expect(result.tasks[0]).toMatchObject({ status: 'failed', error: expect.stringContaining('title') });
    expect(result.tasks[0]).not.toHaveProperty('value');
    expect(() => task.value).toThrow('Task "draft" has no answer: it is failed');
    expect(() => task.valueIn(result)).toThrow(/Task "draft" has no answer: .*title/);
  });

  it.each<[string, any, unknown, boolean]>([
    ['zod', z.object({ x: z.number() }).nullable(), null, true], ['zod, as output', z.null(), { output: null }, true],
    ['JSON Schema', { type: 'null' }, null, true], ['JSON Schema, as output', { type: ['object', 'null'] }, { output: null }, true],
    ['a schema without null', Draft, null, false], ['nothing returned', z.string().nullable(), undefined, false],
  ])('takes null from a handler as an answer when the schema allows it: %s', async (_, output, returned, allowed) => {
    const task = new Task({ name: 'none', description: 'x', handler: () => returned, output });
    const { tasks } = await new AgentTeam({ agents: [member('ANN')], tasks: [task], ...quiet }).start(undefined, { returnResult: true });
    expect(tasks[0]).toMatchObject({ status: allowed ? 'completed' : 'failed', result: allowed ? 'null' : '' });
    expect('value' in tasks[0]).toBe(allowed);
    if (allowed) expect([tasks[0].value, task.value]).toEqual([null, null]);
  });

  it.each<[string, unknown, string]>([
    ['an object', { x: 1 }, '{"x":1}'], ['a list', [1, 2], '[1,2]'], ['a number', 7, '7'], ['false', false, 'false'], ['a text', 'text', 'text'],
    ['nothing', undefined, 'the answer'], ['null', null, 'the answer'],
  ])('takes %s from a guardrail as the answer', async (_, replacement, raw) => {
    await serve([{ text: 'the answer' }]);
    const task = new Task({ description: 'x', agent: member('BEN'), guardrail: () => [true, replacement] });
    expect(await new AgentTeam({ tasks: [task], ...quiet }).start()).toEqual([raw]);
  });

  it('keeps the answer when a guardrail gives the output back, or something that is no value', async () => {
    const warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
    await serve(() => ({ text: 'the answer' }));
    const same = new Task({ description: 'x', agent: member('BEN'), guardrail: (output) => [true, output] });
    const none = new Task({ name: 'odd', description: 'x', agent: member('ANN'), guardrail: () => [true, () => 'text'] });
    expect(await new AgentTeam({ tasks: [same, none], ...quiet }).start()).toEqual(['the answer', 'the answer']);
    expect(warn.mock.calls.map(([text]) => text)).toEqual(["Task 'odd': the guardrail returned a function, which cannot be an answer."]);
  });

  it('checks an object from a guardrail against what the task asked for, and refuses one that is no JSON', async () => {
    await serve(() => ({ text: DRAFT }));
    const run = async (guardrail: () => [boolean, unknown], over: object = {}) => {
      const task = new Task({ name: 'draft', description: 'x', agent: member('BEN'), maxRetries: 1, guardrail, ...over });
      return (await new AgentTeam({ tasks: [task], ...quiet }).start(undefined, { returnResult: true })).tasks[0];
    };
    expect(await run(() => [true, { title: 'Better' }], { output: Draft })).toMatchObject({ status: 'completed', value: { title: 'Better', words: 100 } });
    expect(await run(() => [true, { title: 5 }], { output: Draft })).toMatchObject({ status: 'failed', error: expect.stringContaining('The guardrail changed the answer') });
    const circle: Record<string, unknown> = {};
    circle.self = circle;
    expect(await run(() => [true, circle])).toMatchObject({ status: 'failed', error: expect.stringContaining('cannot be written as JSON') });
  });

  it('checks what a guardrail made of the answer', async () => {
    await serve([{ text: DRAFT }, { text: '{"title":"Coffee"}' }]);
    const task = new Task({
      description: 'Write', agent: member('BEN'), output: Draft,
      guardrails: ({ value }) => [true, value!.title === 'Tea' ? '{"title":5}' : '{"title":"Better"}'],
    });
    await new AgentTeam({ tasks: [task], ...quiet }).start();
    expect(task.value).toEqual({ title: 'Better', words: 100 });
    expect(said(server.requests[1].body)).toContain('The guardrail changed the answer');
  });

  it.each([['an object', Draft, DRAFT], ['a list', z4.array(Draft), `[${DRAFT}]`]] as const)('gives JSON as the text, the file and the value of a guardrail (%s)', async (_, output, json) => {
    const outputFile = `typed-guardrail-${process.pid}.json`;
    const run = async (change: (raw: string) => string) => {
      const task = new Task({ name: 'draft', description: 'Write', agent: member('BEN'), output, outputFile, maxRetries: 1, guardrail: ({ raw }) => [true, change(raw)] });
      const { tasks } = await new AgentTeam({ tasks: [task], ...quiet }).start(undefined, { returnResult: true });
      return { task, result: tasks[0] };
    };
    await serve(() => ({ text: json }));
    try {
      const mixed = await run((raw) => `Approved by legal. ${raw}`);
      expect(mixed.result).toMatchObject({ status: 'failed', result: '', error: expect.stringContaining('The guardrail changed the answer') });
      expect(fs.existsSync(outputFile)).toBe(false);
      const fenced = await run((raw) => `\`\`\`json\n${raw}\n\`\`\``);
      expect(fenced.result).toMatchObject({ status: 'completed', result: json });
      expect(JSON.parse(fs.readFileSync(outputFile, 'utf8'))).toEqual(JSON.parse(json));
      expect([fenced.task.value].flat()).toEqual([{ title: 'Tea', words: 100 }]);
    } finally {
      fs.rmSync(outputFile, { force: true });
    }
  });

  it('takes a text from a guardrail where the schema asks for one, and no JSON with words around it from a handler', async () => {
    await serve(() => ({ text: '"Tea"' }));
    const text = new Task({ description: 'Name it', agent: member('BEN'), output: z.string(), guardrail: () => [true, 'Green, see [1]'] });
    const mixed = new Task({ name: 'mixed', description: 'd', handler: () => `Here: ${DRAFT}`, output: Draft });
    const { tasks } = await new AgentTeam({ tasks: [text, mixed], ...quiet }).start(undefined, { returnResult: true });
    expect(tasks[0]).toMatchObject({ result: 'Green, see [1]', value: 'Green, see [1]' });
    expect(tasks[0].warnings).toBeUndefined();
    expect(tasks[1]).toMatchObject({ status: 'completed', result: `Here: ${DRAFT}`, warnings: [expect.stringContaining('output parse')] });
    expect(() => mixed.value).toThrow('has no checked answer');
  });

  it('says that execute() does not fill in the value', async () => {
    await serve(() => ({ text: DRAFT }));
    const task = new Task({ name: 'draft', description: 'Write', agent: member('BEN'), output: Draft });
    expect(await member('BEN').execute(task)).toBe(DRAFT);
    expect(() => task.value).toThrow(/it is not started. Run it with an AgentTeam or an AgentFlow: agent\.execute\(task\)/);
  });

  it('names an option that is written as in Python', () => {
    const silent = process.env.PRAISONAI_PARITY_SILENT;
    delete process.env.PRAISONAI_PARITY_SILENT;
    resetParityNotices();
    const warned = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    try {
      const options = { description: 'd', expected_output: 'x', output_json: Draft, depends_on: [], my_id: 1, human_input: undefined };
      new Task(options);
      new Task(options);
    } finally {
      if (silent !== undefined) process.env.PRAISONAI_PARITY_SILENT = silent;
    }
    expect(warned.mock.calls.map(([line]) => line)).toEqual([
      '[praisonai] Task: option "output_json" has no effect here. Write outputJson.',
      '[praisonai] Task: option "depends_on" has no effect here. Write dependsOn.',
    ]);
  });

  it('says what is wrong when a handler does not keep to the schema', async () => {
    const task = (answer: unknown) => new Task({ name: 'draft', description: 'd', handler: () => answer, output: Draft });
    const [right, wrong] = [task(DRAFT), task('{"title":5}')];
    const result = await new AgentTeam({ agents: [], tasks: [right, wrong], ...quiet }).start(undefined, { returnResult: true });
    expect(right.value).toEqual({ title: 'Tea', words: 100 });
    expect(result.tasks[1]).toMatchObject({ status: 'completed', result: '{"title":5}', warnings: [expect.stringContaining('title')] });
    expect(() => wrong.valueIn(result)).toThrow(/no checked answer.*title/);
  });

  it.each([
    ['', '{"title":"Tea"}', { title: 'Tea' }],
    ['of a step result', '{"title":"Tea"}', { output: { title: 'Tea' }, variables: {} }],
  ])('takes an object from a handler (%s)', async (_, text, answer) => {
    const typed = new Task({ description: 'd', handler: () => answer, output: Draft });
    const list = new Task({ description: 'd', handler: () => [{ title: 'Tea' }], output: z4.array(Draft) });
    const plain = new Task({ description: 'd', handler: () => answer });
    const lines = new Task({ description: 'd', handler: () => ['a', 'b'] });
    const result = await new AgentTeam({ agents: [], tasks: [typed, list, plain, lines], ...quiet }).start();
    expect(result).toEqual([text, `[${text}]`, text, 'a,b']);
    expect([typed.value.words, list.value[0].words]).toEqual([100, 100]);
  });

  it('keeps the warnings of runs apart that share a task which none has started', async () => {
    let arrived = 0;
    let open!: () => void;
    const both = new Promise<void>((resolve) => { open = resolve; });
    // Both runs are in the check of their answer at the same time.
    const Lists = z.array(z.string()).refine(async () => { if (++arrived === 2) open(); await both; return true; });
    const first = new Task({ description: 'a', handler: () => 'a' });
    const list = new Task({ description: 'b', handler: () => '["x"]', output: Lists });
    const wrong = new Task({ description: 'c', handler: () => '{"title":5}', output: Draft });
    const run = () => new AgentTeam({ agents: [], tasks: [first, list, wrong], ...quiet }).start(undefined, { returnResult: true });
    for (const { tasks } of await Promise.all([run(), run()])) {
      expect(tasks[1].warnings).toBeUndefined();
      expect(tasks[2].warnings).toEqual([expect.stringContaining('title')]);
    }
  });

  it('gives a value that is undefined, and still none for a wrong answer', async () => {
    const Name = z.string().max(5).transform((name) => (name === 'none' ? undefined : name));
    const task = (answer: unknown, over: object = {}) => new Task({ name: 'who', description: 'd', handler: () => answer, output: Name, ...over });
    const [none, wrong, skipped] = [task('none'), task('nobody'), task('none', { shouldRun: () => false })];
    const result = await new AgentTeam({ agents: [], tasks: [none, wrong, skipped], ...quiet }).start(undefined, { returnResult: true });
    expect([none.value, none.valueIn(result)]).toEqual([undefined, undefined]);
    for (const each of [wrong, skipped]) {
      expect(() => each.value).toThrow('has no checked answer');
      expect(() => each.valueIn(result)).toThrow('has no checked answer');
    }
    const step = task('none');
    expect(step.valueIn(await new AgentFlow({ steps: [step] }).run('x'))).toBeUndefined();
  });

  it.each([[true], [false]])('finishes nothing once it is cancelled in the check of an answer (guardrail: %s)', async (guarded) => {
    let open!: () => void;
    const held = new Promise<void>((resolve) => { open = resolve; });
    const stop = new AbortController();
    const late = jest.fn(() => [true, 'x'] as [boolean, string]);
    const Held = z.string().refine(async () => { stop.abort(); await held; return true; });
    const task = new Task({
      description: 'd', handler: () => 'x', output: Held, onTaskComplete: late, guardrail: guarded ? late : undefined,
    });
    const error: any = await new AgentTeam({ agents: [], tasks: [task], onTaskComplete: late, ...quiet } as any)
      .start(undefined, { signal: stop.signal }).catch((thrown) => thrown);
    open();
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(error.teamResult).toMatchObject({ status: 'cancelled', tasks: [{ status: 'cancelled' }] });
    expect(() => task.value).toThrow('it is cancelled');
    expect(late).not.toHaveBeenCalled();
  });

  it('takes the answer out of the response template of a member that the team chose', async () => {
    await serve(() => ({ text: '42' }));
    const wrapped = () => member('ANN', { templates: { response: 'Answer: {response}!' } });
    for (const guardrail of [undefined, () => true as const]) {
      const task = new Task({ description: 'Count', output: z.number(), guardrail });
      await new AgentTeam({ agents: [wrapped()], tasks: [task], ...quiet }).start();
      expect(task.value).toBe(42);
    }
  });

  it('checks an answer against a JSON Schema that only has limits', async () => {
    const task = (output: object, answer: object) => new Task({ description: 'd', handler: () => answer, output });
    const closed = { additionalProperties: false };
    const needs = { required: ['a'] };
    await serve(() => ({ text: '{"a":2}' }));
    const right = [task(closed, {}), task(needs, { a: 1 }), new Task({ description: 'd', agent: member('ANN'), output: needs })];
    const wrong = [task(closed, { a: 1 }), task(needs, {})];
    await new AgentTeam({ agents: [], tasks: [...right, ...wrong], ...quiet }).start();
    expect(right.map(({ value }) => value)).toEqual([{}, { a: 1 }, { a: 2 }]);
    for (const each of wrong) expect(() => each.value).toThrow('has no checked answer');
  });

  it('asks again when the model refused', async () => {
    const refusal = { body: { id: 'm', type: 'message', role: 'assistant', model: 'claude', content: [], stop_reason: 'refusal', usage: { input_tokens: 1, output_tokens: 1 } } };
    const claude = () => member('BEN', { llm: { model: 'anthropic/claude-sonnet-5-5', baseURL: server.url, apiKey: 'test' }, stream: false });
    await serve([refusal, { text: DRAFT }]);
    const task = new Task({ description: 'Write', agent: claude(), output: Draft });
    await new AgentTeam({ tasks: [task], ...quiet }).start();
    expect(task.value.title).toBe('Tea');
  });

  it('gives no value for something that is no schema', async () => {
    await serve(() => ({ text: '{"title":5}' }));
    const task = new Task({ name: 'draft', description: 'Write', agent: member('BEN'), output: { title: z.string() } });
    const { tasks } = await new AgentTeam({ tasks: [task], ...quiet }).start(undefined, { returnResult: true });
    expect(tasks[0]).toMatchObject({ status: 'completed', result: '{"title":5}' });
    expect(tasks[0]).not.toHaveProperty('value');
    expect(() => task.value).toThrow(/"draft" has no checked answer. .*z\.object/);
  });

  it('gives the text of a task without a schema, and each value of a task that runs once for each item', async () => {
    await serve(({ body }) => ({ text: said(body).includes('about') ? DRAFT : 'just text' }));
    const text = new Task({ description: 'Talk', agent: member('ANN') });
    const each = new Task({ name: 'each', description: 'Write about {{item}}', agent: member('BEN'), loopOver: 'topics', output: Draft });
    const team = new AgentTeam({ tasks: [text, each], variables: { topics: ['a', 'b'] }, ...quiet });
    const result = await team.start(undefined, { returnResult: true });
    expect([text.value, text.valueIn(result)]).toEqual(['just text', 'just text']);
    expect(result.tasks.map(({ value }) => value?.words)).toEqual([undefined, 100, 100]);
    expect(() => each.valueIn(result)).toThrow('ran once for each item');
    expect(() => each.value).toThrow('it runs once for each item');
    expect(() => new Task({ description: 'x', output: Draft }).valueIn(result)).toThrow('not part of this run');
  });

  describe('that goes on from a saved session', () => {
    beforeEach(() => { process.env.PRAISONAI_HOME = fs.mkdtempSync(path.join(os.tmpdir(), 'typed-team-')); });
    afterEach(() => fs.rmSync(process.env.PRAISONAI_HOME!, { recursive: true, force: true }));

    /** A run that saves after each task and is stopped before the last one. */
    const stopBeforeReview = async () => {
      await serve(byAgent(good));
      const stop = new AbortController();
      const team: AgentTeam = new AgentTeam({
        tasks: [...threeTasks()], ...quiet,
        hooks: {
          onTaskStart: ({ name }) => { if (name === 'review') stop.abort(); },
          onTaskComplete: async () => { await team.saveSessionState('typed'); },
        },
      });
      await expect(team.start(undefined, { signal: stop.signal })).rejects.toMatchObject({ code: 'CANCELLED' });
      return server.requests.length;
    };

    it('has the values of the finished tasks', async () => {
      const before = await stopBeforeReview();
      const [facts, draft, review] = threeTasks();
      const team = new AgentTeam({ tasks: [facts, draft, review], ...quiet });
      expect(await team.restoreSessionState('typed')).toBe(true);
      expect(facts.value.found).toEqual(['green']);
      const result = await team.start(undefined, { returnResult: true });
      expect(server.requests.length - before).toBe(1);
      expect([facts.value.topic, draft.valueIn(result).words, review.valueIn(result).on]).toEqual(['tea', 100, day]);
      expect(result.tasks[1].value).toEqual({ title: 'Tea', words: 100 });
    });

    it('keeps the answer of a member that has a response template', async () => {
      await serve(() => ({ text: '42' }));
      const count = () => new Task({ name: 'count', description: 'Count', output: z.number() });
      const team = (task: ReturnType<typeof count>) => new AgentTeam({
        agents: [new Agent({ instructions: 'Count', verbose: false, templates: { response: 'Answer: {response}!' } })], tasks: [task], ...quiet,
      });
      const first = team(count());
      await first.start();
      await first.saveSessionState('typed');
      const again = count();
      const second = team(again);
      await second.restoreSessionState('typed');
      await second.start();
      expect([again.value, server.requests.length]).toEqual([42, 1]);
    });

    it('runs a task again whose schema has changed', async () => {
      const warned = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
      const before = await stopBeforeReview();
      const [facts, , review] = threeTasks();
      const draft = new Task({ name: 'draft', description: 'Write', agent: member('BEN'), output: z.object({ headline: z.string() }) });
      const team = new AgentTeam({ tasks: [facts, draft, review], ...quiet });
      await team.restoreSessionState('typed');
      server.setScript(byAgent({ ...good, BEN: '{"headline":"New"}' }));
      await team.start();
      expect(server.requests.length - before).toBe(2);
      expect([facts.value.topic, draft.value.headline]).toEqual(['tea', 'New']);
      expect(warned).toHaveBeenCalledWith(expect.stringMatching(/"draft" was given for another schema.*headline/));
    });
  });
});

describe('a workflow', () => {
  it('gives the value of a step, hands on its text, and reports both', async () => {
    await serve(byAgent(good));
    const [facts, draft, review] = threeTasks();
    let handed: unknown;
    const flow = new AgentFlow({ steps: [facts, function look(input: unknown) { handed = input; return input; }, new Parallel([draft, review])] });
    const run = await flow.run('tea');
    expect(handed).toBe(FACTS);
    expect(run.results[0]).toMatchObject({ output: FACTS, value: { topic: 'tea' } });
    expect([facts.valueIn(run).found, draft.valueIn(run).words, review.valueIn(run).on]).toEqual([['green'], 100, day]);
    expect(review.value.score).toBe(8);

    const events = await read(new AgentFlow({ steps: [draft] }).streamEvents('tea'));
    expect(events.find(({ type }) => type === 'step_finish')).toMatchObject({ text: DRAFT, output: DRAFT, value: { words: 100 } });
  });

  it('corrects a wrong answer, and stops at one that stays wrong', async () => {
    await serve([{ text: '{"title":5}' }, { text: DRAFT }]);
    const [, draft] = threeTasks();
    expect(draft.valueIn(await new AgentFlow({ steps: [draft] }).run('tea')).title).toBe('Tea');
    server.setScript(() => ({ text: '{"title":5}' }));
    const failed = await new AgentFlow({ steps: [draft] }).run('tea');
    expect([failed.results[0].status, failed.results[0].error?.message]).toEqual(['failed', expect.stringContaining('title')]);
    expect(() => draft.valueIn(failed)).toThrow(/has no answer: .*title/);
  });
});

describe('a handoff', () => {
  const context = { messages: [], lastMessage: 'Write' };

  it('gives the checked answer for its own schema, or for the one of the agent', async () => {
    await serve(() => ({ text: DRAFT }));
    const typed = await handoff({ agent: member('BEN'), output: Draft }).execute(context);
    expect([typed.response, typed.value.words]).toEqual([DRAFT, 100]);
    const own = await handoff({ agent: member('BEN', { outputSchema: Draft }) }).execute(context);
    expect(own.value).toEqual({ title: 'Tea', words: 100 });
    expect(await handoff({ agent: member('BEN') }).execute(context)).not.toHaveProperty('value');
    const [first] = await parallelHandoffs(member('ANN'), [[member('BEN'), 'Write']], { config: { allowParallel: true, output: Draft } });
    expect(first.value?.words).toBe(100);
  });

  it('fails when the answer does not fit, whatever the target is', async () => {
    await serve(() => ({ text: '{"title":5}' }));
    for (const agent of [member('BEN'), { name: 'other', chat: async () => '{"title":5}' }]) {
      await expect(handoff({ agent, output: Draft }).execute(context)).rejects.toMatchObject({
        code: 'INVALID_OUTPUT', partialText: '{"title":5}', message: expect.stringContaining('title'),
      });
    }
  });

  it('tells an EnhancedAgent the schema, and refuses what is none', async () => {
    await serve(() => ({ text: DRAFT }));
    const agent = new EnhancedAgent({ name: 'BEN', instructions: 'BEN', llm: 'openai/gpt-4o-mini', verbose: false });
    expect((await handoff({ agent, output: Draft }).execute(context)).value.words).toBe(100);
    expect(server.requests[0].body.response_format.json_schema.schema.properties).toHaveProperty('title');
    expect(() => handoff({ agent, output: { title: z.string() } as any })).toThrow(/output must be a schema.*z\.object/);
  });

  it.each([
    ['handoff', (agent: Agent) => ({ handoffs: [handoff({ agent, output: Draft, name: 'ask_ben' })] })],
    ['asTool()', () => ({ tools: [member('BEN', { outputSchema: Draft }).asTool('Writes', 'ask_ben')] })],
  ])('that a model makes (%s) tells it the JSON alone, or what was wrong', async (_, how) => {
    const drafts = ['{"title":5}', `Here it is:\n\`\`\`json\n${DRAFT}\n\`\`\``];
    await serve(({ body, toolMessages }) => {
      if (said(body).startsWith('[{"role":"system","content":"BEN')) return { text: drafts.shift() };
      return toolMessages.length < 2 ? { tools: [{ name: 'ask_ben', args: { input: 'Write', reason: 'x' } }] } : { text: 'done' };
    });
    expect(await member('ANN', how(member('BEN'))).start('Go')).toBe('done');
    const told = server.requests[server.requests.length - 1].toolMessages.map(({ content }) => content);
    expect(told).toEqual([expect.stringContaining('title'), expect.stringContaining(DRAFT)]);
    expect(told[1]).not.toContain('Here it is');
  });
});

it('keeps the words of a response template out of the value', async () => {
  await serve([{ text: '42' }, { text: '42' }]);
  const Count = z.number();
  const ann = () => member('ANN', { templates: { response: 'Answer: {response}!' } });
  const task = new Task({ name: 'count', description: 'Count', agent: ann(), output: Count });
  await new AgentTeam({ tasks: [task], ...quiet }).start();
  expect(task.value).toBe(42);
  const handed = await handoff({ agent: ann(), output: Count }).execute({ messages: [], lastMessage: 'Count' });
  expect(handed).toMatchObject({ response: 'Answer: 42!', value: 42 });
});
