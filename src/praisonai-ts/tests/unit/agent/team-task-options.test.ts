/**
 * What a Task asks for in a team run: its guardrail with retries, the context it
 * chose, and its output file. Over a real local HTTP server.
 */
process.env.PRAISONAI_PARITY_SILENT = '1';

import { startTeamModelServer, type SeenRequest, type TeamModelServer } from './team-model-server';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { Agent, AgentTeam, Task, type AgentTeamStartOptionsInput, type TeamTask } from '../../../src/index';
import type { TeamResult } from '../../../src/agent/team-run';
import { runOrder } from '../../../src/agent/team-runner';
import { ApprovalManager, getApprovalManager, setApprovalManager } from '../../../src/ai/tool-approval';
import { ModelAnswerError } from '../../../src/llm/answer-outcome';
import { BudgetExceededError } from '../../../src/tools/registry/types';
import { Logger } from '../../../src/utils/logger';

let server: TeamModelServer;
let savedEnv: NodeJS.ProcessEnv;
let folder: string;
let answer: (request: SeenRequest, index: number) => string;
let errors: jest.SpyInstance;

beforeEach(async () => {
  savedEnv = { ...process.env };
  answer = (_request, index) => `answer${index + 1}`;
  server = await startTeamModelServer((request, index) => answer(request, index));
  folder = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'team-options-')));
  process.env.OPENAI_BASE_URL = server.url;
  process.env.OPENAI_API_KEY = 'dummy';
  process.env.PRAISONAI_PROJECT_ROOT = folder;
  errors = jest.spyOn(Logger, 'error').mockResolvedValue(undefined);
  jest.spyOn(Logger, 'warn').mockResolvedValue(undefined);
});

afterEach(async () => {
  process.env = savedEnv;
  jest.restoreAllMocks();
  fs.rmSync(folder, { recursive: true, force: true });
  await server.close();
});

const agent = (name: string) => new Agent({ name, instructions: name, llm: 'gpt-4o-mini', verbose: false, stream: false });
const quiet = { verbose: false } as const;
/** The manager of a hierarchical run: hands out the tasks in order. */
const isManager = (request: SeenRequest) => request.system.includes('Decide the order of tasks');
const manager = () => {
  let next = 0;
  return () => JSON.stringify({ task_id: next++, agent_name: '', action: 'execute' });
};
const prompts = () => server.seen.map((request) => request.prompt);

describe('guardrails', () => {
  it('retries a rejected answer with the reason and the rejected answer, three times in all', async () => {
    const seenByCheck: string[] = [];
    const task: TeamTask = new Task({
      name: 'write', description: 'Write a line.', agent: agent('W'),
      guardrails: (output: { raw: string }) => { seenByCheck.push(output.raw); return [false, 'too bland']; },
    });
    const results = await new AgentTeam({ tasks: [task], ...quiet }).start();

    expect(seenByCheck).toEqual(['answer1', 'answer2', 'answer3']);
    expect(server.seen).toHaveLength(3);
    expect(prompts()[0]).not.toContain('too bland');
    expect(prompts()[1]).toContain('Previous attempt failed validation with reason: too bland');
    expect(prompts()[1]).toContain('Rejected output: answer1');
    expect(prompts()[2]).toContain('Rejected output: answer2');
    expect(results).toEqual(['']);
    expect(task.status).toBe('failed');
    expect(task.result).toBeNull();
    expect(errors.mock.calls.flat().join(' ')).toContain('too bland');
  });

  it('keeps the first accepted answer, and passes only that on', async () => {
    const seenDone: string[] = [];
    const team = new AgentTeam({
      tasks: [
        { description: 'Write.', agent: agent('W'), guardrails: (o: { raw: string }) => (o.raw === 'answer2' ? true : [false, 'not two']), onTaskComplete: (o: { raw: string }) => { seenDone.push(o.raw); } },
        { description: 'Edit.', agent: agent('E') },
      ],
      ...quiet,
    });
    expect(await team.start()).toEqual(['answer2', 'answer3']);
    expect(seenDone).toEqual(['answer2']);
    expect(prompts()[2]).toContain('answer2');
    expect(prompts()[2]).not.toContain('answer1');
  });

  it('uses a replacement answer', async () => {
    const task: TeamTask = new Task({ description: 'Write.', agent: agent('W'), guardrails: (o: { raw: string }) => [true, o.raw.toUpperCase()] });
    expect(await new AgentTeam({ tasks: [task], ...quiet }).start()).toEqual(['ANSWER1']);
    expect(task.result).toMatchObject({ raw: 'ANSWER1' });
  });

  it('a check that throws rejects the answer', async () => {
    let calls = 0;
    const team = new AgentTeam({
      tasks: [{ description: 'Write.', agent: agent('W'), guardrails: () => { if (++calls === 1) throw new Error('no title'); return [true, null]; } }],
      ...quiet,
    });
    expect(await team.start()).toEqual(['answer2']);
    expect(prompts()[1]).toContain('no title');
  });

  it("maxRetries is the task's own limit, and 0 throws", async () => {
    const checked = (maxRetries: number) => new AgentTeam({
      tasks: [{ name: 't', description: 'Write.', agent: agent('W'), maxRetries, guardrails: () => [false, 'no'] }], ...quiet,
    });
    await checked(2).start();
    expect(server.seen).toHaveLength(2);
    await expect(checked(0).start()).rejects.toThrow(/guardrail rejected the answer.*no/);
    expect(server.seen).toHaveLength(3);
  });

  it('a string is a rule that a model judges', async () => {
    let verdicts = 0;
    answer = (request) => {
      if (!request.all.includes('Must rhyme')) return `draft ${request.all.includes('failed validation') ? 2 : 1}`;
      return ++verdicts === 1 ? '{"score": 0.1, "passed": false, "reasoning": "it does not rhyme"}' : '{"score": 0.9, "passed": true, "reasoning": "fine"}';
    };
    const team = new AgentTeam({ tasks: [{ description: 'Write.', agent: agent('W'), guardrails: 'Must rhyme' }], ...quiet });
    expect(await team.start()).toEqual(['draft 2']);
    expect(verdicts).toBe(2);
    expect(server.seen[2].all).toContain('it does not rhyme');
  });

  it("asks the judge of a written rule at the agent's own endpoint", async () => {
    answer = (request) => (request.all.includes('Must rhyme') ? '{"score": 1, "passed": true}' : 'draft');
    process.env.OPENAI_BASE_URL = 'http://127.0.0.1:9/v1';
    const own = new Agent({ name: 'W', instructions: 'W', llm: 'gpt-4o-mini', baseURL: server.url, apiKey: 'own', verbose: false, stream: false });
    const team = new AgentTeam({ tasks: [{ description: 'Write.', agent: own, guardrails: 'Must rhyme', maxRetries: 1 }], ...quiet });
    expect(await team.start()).toEqual(['draft']);
    expect(server.seen.map((request) => request.model)).toEqual(['gpt-4o-mini', 'gpt-4o-mini']);
  });

  it('stops the run after a task that never passed, unless a later task opted in', async () => {
    const build = (over: object) => new AgentTeam({
      tasks: [
        { name: 'a', description: 'A.', agent: agent('A'), guardrails: () => [false, 'no'], ...over },
        { name: 'b', description: 'B.', agent: agent('B') },
      ],
      ...quiet,
    });
    expect(await build({}).start()).toEqual(['', '']);
    expect(prompts().some((p) => p.startsWith('B.'))).toBe(false);
    const results = await build({ onError: 'continue' }).start();
    expect(results[0]).toBe('');
    expect(results[1]).toMatch(/^answer/);
    expect(prompts().pop()).toMatch(/^B\./);
    expect(prompts().pop()).not.toContain('input');
  });

  it('a list that does not start with true or false is a rejection, not a pass', async () => {
    const task: TeamTask = new Task({
      name: 't', description: 'Write.', agent: agent('W'), maxRetries: 1,
      guardrails: () => ['failed', 'too short'],
    });
    expect(await new AgentTeam({ tasks: [task], ...quiet }).start()).toEqual(['']);
    expect(task.status).toBe('failed');
    expect(String(errors.mock.calls[0][0])).toContain('must return [passed, valueOrReason]');
  });

  it('an answer that no try got accepted is not a result, whichever check said no last', async () => {
    const task: TeamTask = new Task({
      name: 'a', description: 'A.', agent: agent('A'), maxRetries: 2, guardrails: () => [false, 'no'],
    });
    const team = new AgentTeam({
      tasks: [task, { name: 'b', description: 'B.', agent: agent('B') }],
      hooks: { completionChecker: (_task: unknown, text: string) => text === 'answer1' },
      ...quiet,
    });
    expect(await team.start()).toEqual(['', '']);
    expect(task.status).toBe('failed');
    expect(task.result).toBeNull();
    expect(prompts().every((prompt) => prompt.startsWith('A.'))).toBe(true);
    expect(String(errors.mock.calls[0][0])).toContain('completion check');
  });

  it.each([
    ['balanced', 5],
    [['thorough', { maxIter: 3 }], 5],
    ['fast', 2],
    [{ maxIter: 3 }, 3],
    [undefined, 3],
  ] as const)('execution %j gives a checked task %i tries', async (execution, tries) => {
    await new AgentTeam({
      tasks: [{ description: 'A.', agent: agent('A'), guardrails: () => [false, 'no'] }],
      execution: execution as any, ...quiet,
    }).start();
    expect(server.seen).toHaveLength(tries);
  });

  it('a second run starts again', async () => {
    let allow = false;
    const team = new AgentTeam({ tasks: [{ description: 'A.', agent: agent('A'), guardrails: () => (allow ? true : [false, 'no']) }], ...quiet });
    expect(await team.start()).toEqual(['']);
    allow = true;
    expect(await team.start()).toEqual(['answer4']);
    expect(prompts()[3]).not.toContain('failed validation');
  });

  it.each(['parallel', 'hierarchical'] as const)('works when the process is %s', async (process) => {
    const decide = manager();
    answer = (request) => {
      if (isManager(request)) return decide();
      return request.all.includes('Previous attempt failed') ? 'good' : 'bad';
    };
    const team = new AgentTeam({
      tasks: [{ description: 'Write.', agent: agent('W'), guardrails: (o: { raw: string }) => (o.raw === 'good' ? true : [false, 'be good']) }],
      process, ...quiet,
    });
    expect(await team.start()).toEqual(['good']);
  });
});

describe('a task whose model call fails', () => {
  const build = (over: object, process?: 'parallel') => {
    const failing = new Agent({ name: 'A', instructions: 'A', llm: 'gpt-4o-mini', verbose: false, stream: false });
    const a: TeamTask = new Task({ name: 'a', description: 'A.', agent: failing, ...over });
    const b: TeamTask = new Task({ name: 'b', description: 'B.', agent: agent('B') });
    return { a, b, failing, team: new AgentTeam({ tasks: [a, b], process, ...quiet }) };
  };
  const failWith = (failing: Agent, error: Error) => jest.spyOn(failing, 'start').mockRejectedValue(error);

  it('ends the run, unless the task says to continue', async () => {
    const strict = build({});
    failWith(strict.failing, new Error('the model is down'));
    await expect(strict.team.start()).rejects.toThrow('the model is down');
    expect(server.seen).toHaveLength(0);

    for (const [over, process] of [[{ onError: 'continue' }], [{ skipOnFailure: true }], [{ onError: 'continue' }, 'parallel']] as const) {
      const { a, b, failing, team } = build(over, process);
      failWith(failing, new Error('the model is down'));
      const results = await team.start();
      expect(results[0]).toBe('');
      expect(results[1]).toMatch(/^answer/);
      expect([a.status, a.result, b.status]).toEqual(['failed', null, 'completed']);
      expect(errors.mock.calls.join()).toContain('Task "a" failed: the model is down');
    }
  });

  it('a cancelled run or a spent budget ends it all the same', async () => {
    for (const error of [new ModelAnswerError('CANCELLED', 'stopped'), new BudgetExceededError('A', 2, 1)]) {
      const { failing, team } = build({ onError: 'continue' });
      failWith(failing, error);
      await expect(team.start()).rejects.toBe(error);
    }
    expect(server.seen).toHaveLength(0);
  });
});

describe('humanInput', () => {
  const manager = getApprovalManager();
  const terminal = Object.getOwnPropertyDescriptor(process.stdin, 'isTTY');
  // Run from a terminal, an answer without a reviewer would wait for a person to type.
  beforeEach(() => { Object.defineProperty(process.stdin, 'isTTY', { value: undefined, configurable: true }); });
  afterEach(() => {
    setApprovalManager(manager);
    if (terminal) Object.defineProperty(process.stdin, 'isTTY', terminal);
    else delete (process.stdin as any).isTTY;
  });
  const review = (verdict: (output: string) => boolean, asked: string[] = []) => {
    const person = new ApprovalManager();
    person.onApprovalRequest(async (request) => {
      const { output } = request.input as { output: string };
      asked.push(`${request.reason} ${output}`);
      return verdict(output);
    });
    setApprovalManager(person);
    return asked;
  };
  const team = (over: object = {}) => new AgentTeam({
    tasks: [
      { name: 'reply', description: 'Draft.', agent: agent('W'), humanInput: true, humanReviewPrompt: 'Send?', ...over },
      { name: 'send', description: 'Send.', agent: agent('S') },
    ],
    ...quiet,
  });

  it('the next task runs only after a person accepted the answer', async () => {
    const asked = review((output) => output !== 'answer1');
    expect(await team().start()).toEqual(['answer2', 'answer3']);
    expect(asked).toEqual(['Send? answer1', 'Send? answer2']);
    expect(prompts()[1]).toContain('a reviewer rejected this output');
  });

  it('an answer nobody accepts ends the run', async () => {
    review(() => false);
    expect(await team({ maxRetries: 2 }).start()).toEqual(['', '']);
    expect(prompts().every((prompt) => prompt.startsWith('Draft.'))).toBe(true);
    expect(String(errors.mock.calls[0][0])).toContain('its reviewer rejected all 2 answers');
  });

  it('is asked for every item a task loops over', async () => {
    const asked = review(() => true);
    await new AgentTeam({
      tasks: [{ name: 'r', description: 'Draft {{who}}.', agent: agent('W'), humanInput: true, loopOver: 'people', loopVar: 'who' }],
      variables: { people: ['ada', 'bob'] }, ...quiet,
    }).start();
    expect(asked.map((line) => line.split(' ').pop())).toEqual(['answer1', 'answer2']);
  });

  it('is refused, not left waiting, when nobody can answer', async () => {
    jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    setApprovalManager(new ApprovalManager());
    expect(await team().start()).toEqual(['', '']);
    // Another try could not be accepted either.
    expect(prompts()).toHaveLength(1);
    expect(String(errors.mock.calls[0][0])).toContain('nobody can review it');
  });

  it('does not wait on rules that are about other tools', async () => {
    jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    const rules = new ApprovalManager({ defaultTimeout: 50 });
    rules.addAutoApprove('read_file');
    rules.addAutoDeny('delete_file');
    setApprovalManager(rules);
    expect(await team().start()).toEqual(['', '']);
    expect(prompts()).toHaveLength(1);
    expect(String(errors.mock.calls[0][0])).toContain('nobody can review it');
  });

  it('a rule about the task itself still answers', async () => {
    const rules = new ApprovalManager({ defaultTimeout: 50 });
    rules.addAutoApprove('task_output:reply');
    setApprovalManager(rules);
    expect(await team().start()).toEqual(['answer1', 'answer2']);
  });

  it('a person sees only answers the guardrail accepted', async () => {
    const asked = review(() => true);
    await team({ guardrails: (o: { raw: string }) => (o.raw === 'answer1' ? [false, 'no'] : [true, 'checked']) }).start();
    expect(asked).toEqual(['Send? checked']);
  });
});

describe('shouldRun', () => {
  it('a task that says no is not sent to the model, and the run goes on', async () => {
    let wanted = false;
    const skipped: TeamTask = new Task({ name: 'a', description: 'A.', agent: agent('A'), shouldRun: () => wanted });
    const team = new AgentTeam({ tasks: [skipped, { description: 'B.', agent: agent('B') }], ...quiet });
    expect(await team.start()).toEqual(['', 'answer1']);
    expect(skipped.status).toBe('completed');
    wanted = true;
    expect(await team.start()).toEqual(['answer2', 'answer3']);
  });
});

describe('chosen context', () => {
  it.each(['sequential', 'parallel', 'hierarchical'] as const)('%s: the third task gets the first answer and not the second', async (process) => {
    const decide = manager();
    answer = (request) => {
      if (isManager(request)) return decide();
      const own = ['FIRST', 'SECOND', 'THIRD'].find((name) => request.system.includes(name));
      return `text-of-${own}`;
    };
    const first: TeamTask = new Task({ name: 'one', description: 'Do one.', agent: agent('FIRST') });
    const second: TeamTask = new Task({ name: 'two', description: 'Do two.', agent: agent('SECOND') });
    const third: TeamTask = new Task({ name: 'three', description: 'Do three.', agent: agent('THIRD'), context: [first] });
    const team = new AgentTeam({ tasks: [first, second, third], process, ...quiet });
    expect(await team.start()).toEqual(['text-of-FIRST', 'text-of-SECOND', 'text-of-THIRD']);
    const sent = server.seen.filter((request) => !isManager(request) && request.system.includes('THIRD'));
    expect(sent).toHaveLength(1);
    expect(sent[0].all).toContain('text-of-FIRST');
    expect(sent[0].all).not.toContain('text-of-SECOND');
  });

  it('runs a task after the ones it depends on, whatever the list order', async () => {
    const first: TeamTask = new Task({ name: 'one', description: 'Do one.', agent: agent('A') });
    const last: TeamTask = new Task({ name: 'last', description: 'Do last.', agent: agent('B'), context: [first] });
    expect(await new AgentTeam({ tasks: [last, first], ...quiet }).start()).toEqual(['answer2', 'answer1']);
    expect(prompts()[0]).toMatch(/^Do one\./);
    expect(prompts()[1]).toContain('answer1');
  });

  it('looks at a long dependency list once, not again after each task in it', () => {
    let reads = 0;
    const others = Array.from({ length: 50 }, (_, i) => new Task({ name: `t${i}`, description: 'x' }) as TeamTask);
    const last: TeamTask = new Task({ name: 'last', description: 'x' });
    const order = runOrder([
      { task: last, get dependencies() { reads += 1; return others; } },
      ...others.map((task) => ({ task })),
    ]);
    expect(order).toEqual([...others.map((_, i) => i + 1), 0]);
    expect(reads).toBe(1);
    expect(runOrder([{ task: last, dependencies: [others[0]] }, { task: others[0], dependencies: [last] }])).toEqual([0, 1]);
  });

  it('without a choice a task still gets the previous answer', async () => {
    await new AgentTeam({ tasks: [{ description: 'A.', agent: agent('A') }, { description: 'B.', agent: agent('B') }], ...quiet }).start();
    expect(prompts()[1]).toContain('answer1');
  });
});

describe('outputFile', () => {
  const save = (over: object) => {
    const task: TeamTask = new Task({ description: 'Write.', agent: agent('W'), ...over });
    const team = new AgentTeam({ tasks: [task], ...quiet });
    return { task, run: (options?: AgentTeamStartOptionsInput) => team.start(undefined, options) };
  };

  it('is on disk after the run, and a later run replaces it', async () => {
    const { run } = save({ outputFile: 'out.md' });
    await run();
    expect(fs.readFileSync(path.join(folder, 'out.md'), 'utf8')).toBe('answer1');
    await run();
    expect(fs.readFileSync(path.join(folder, 'out.md'), 'utf8')).toBe('answer2');
  });

  it('makes the folder only when asked, and a missing folder does not fail the task', async () => {
    const without = save({ outputFile: 'new/out.md' });
    const { tasks } = await without.run({ returnResult: true }) as TeamResult;
    expect(tasks).toMatchObject([{ status: 'completed', result: 'answer1' }]);
    expect(tasks[0].warnings!.join()).toMatch(/could not save outputFile new\/out\.md: the folder .* does not exist.*createDirectory: true/);
    await save({ outputFile: 'new/{{name}}.md', variables: { name: 'kai' }, createDirectory: true }).run();
    expect(fs.readFileSync(path.join(folder, 'new/kai.md'), 'utf8')).toBe('answer2');
  });

  it('stays inside the project folder', async () => {
    const outside = path.join(os.tmpdir(), `team-outside-${process.pid}.md`);
    const { task, run } = save({ outputFile: outside });
    await run();
    expect(fs.existsSync(outside)).toBe(false);
    expect(task.nonFatalErrors.join()).toContain('outside the project folder');
  });

  it('writes no file for a rejected answer', async () => {
    await save({ outputFile: 'out.md', guardrails: () => [false, 'no'] }).run();
    expect(fs.existsSync(path.join(folder, 'out.md'))).toBe(false);
  });
});

it('debug lines name the task, not its settings', () => {
  const debug = jest.spyOn(Logger, 'debug').mockResolvedValue(undefined);
  const task: TeamTask = new Task({ name: 'named', description: 'A.', variables: { token: 'value-to-keep-out' } });
  expect(task.name).toBe('named');
  expect(debug.mock.calls.length).toBeGreaterThan(0);
  expect(JSON.stringify(debug.mock.calls)).not.toContain('value-to-keep-out');
});
