/**
 * `praisonai-ts workflow` must not report success for work it did not do.
 *
 * The step loop was:
 *
 *     for (const step of steps) {
 *       // For now, we'll simulate step execution
 *       results[step.name] = { status: 'completed', output: `Step ${step.name} completed` };
 *     }
 *
 * No Agent was constructed and no model was called, so every run returned
 * success: true and exit 0 -- including a workflow naming agents that do not
 * exist, a step with no task, and a file that was not workflow YAML at all.
 * A CI job gating on this command passed unconditionally.
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const startMock = jest.fn();

jest.mock('../../src/agent', () => ({
  Agent: jest.fn().mockImplementation(() => ({ start: startMock })),
}));

import { execute as workflowCommand } from '../../src/cli/commands/workflow';
import { Agent } from '../../src/agent';

function writeWorkflow(body: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'wf-'));
  const file = path.join(dir, 'wf.yaml');
  fs.writeFileSync(file, body);
  return file;
}

const REAL = `name: Demo
steps:
  - name: step_one
    agent: writer
    task: Write something
`;

describe('workflow command actually executes', () => {
  let exitSpy: jest.SpyInstance;
  let logSpy: jest.SpyInstance;

  beforeEach(() => {
    startMock.mockReset();
    (Agent as unknown as jest.Mock).mockClear();
    exitSpy = jest.spyOn(process, 'exit').mockImplementation(((code?: number) => {
      throw new Error(`EXIT:${code ?? 0}`);
    }) as any);
    logSpy = jest.spyOn(console, 'log').mockImplementation(() => {});
  });

  afterEach(() => {
    exitSpy.mockRestore();
    logSpy.mockRestore();
  });

  const run = async (file: string, opts: any = {}) => {
    try {
      await workflowCommand([file], { json: true, ...opts });
      return 0;
    } catch (e: any) {
      const m = /^EXIT:(\d+)$/.exec(e?.message || '');
      if (m) return Number(m[1]);
      throw e;
    }
  };

  it('builds an agent and runs the step', async () => {
    startMock.mockResolvedValue('the answer');
    const code = await run(writeWorkflow(REAL));
    expect(Agent).toHaveBeenCalledTimes(1);
    expect(startMock).toHaveBeenCalledTimes(1);
    expect(code).toBe(0);
  });

  it('passes the declared task to the agent', async () => {
    startMock.mockResolvedValue('ok');
    await run(writeWorkflow(REAL));
    expect(startMock.mock.calls[0][0]).toContain('Write something');
  });

  it('fails when a step throws', async () => {
    startMock.mockRejectedValue(new Error('OPENAI_API_KEY is missing'));
    const code = await run(writeWorkflow(REAL));
    expect(code).not.toBe(0);
  });

  it('fails on a file with no steps', async () => {
    const code = await run(writeWorkflow('this is not yaml at all\n'));
    expect(code).not.toBe(0);
    expect(Agent).not.toHaveBeenCalled();
  });

  it('fails on a step with no task', async () => {
    const code = await run(writeWorkflow('name: X\nsteps:\n  - name: one\n    agent: writer\n'));
    expect(code).not.toBe(0);
  });

  it('runs every step of a multi-step workflow', async () => {
    startMock.mockResolvedValue('ok');
    const code = await run(writeWorkflow(
      `name: Two\nsteps:\n  - name: a\n    agent: w\n    task: first\n  - name: b\n    agent: w\n    task: second\n`));
    expect(startMock).toHaveBeenCalledTimes(2);
    expect(code).toBe(0);
  });

  it('stops a sequential run at the first failure', async () => {
    startMock
      .mockRejectedValueOnce(new Error('boom'))
      .mockResolvedValue('never reached');
    await run(writeWorkflow(
      `name: Two\nsteps:\n  - name: a\n    agent: w\n    task: first\n  - name: b\n    agent: w\n    task: second\n`));
    expect(startMock).toHaveBeenCalledTimes(1);
  });

  it('builds the agent from its declared definition', async () => {
    startMock.mockResolvedValue('ok');
    await run(writeWorkflow(
      `name: Demo\nagents:\n  writer:\n    instructions: You write haiku\n    llm: gpt-4o\nsteps:\n  - name: step_one\n    agent: writer\n    task: Write something\n`));
    expect((Agent as unknown as jest.Mock).mock.calls[0][0]).toMatchObject({
      instructions: 'You write haiku',
      llm: 'gpt-4o',
    });
  });

  it('rejects a step that references an undeclared agent', async () => {
    startMock.mockResolvedValue('ok');
    const code = await run(writeWorkflow(
      `name: Demo\nagents:\n  writer:\n    instructions: hi\nsteps:\n  - name: step_one\n    agent: typo\n    task: Write something\n`));
    expect(code).not.toBe(0);
    expect(Agent).not.toHaveBeenCalled();
  });

  it('rejects a scalar steps value instead of throwing map errors', async () => {
    const code = await run(writeWorkflow('name: X\nsteps: not-a-list\n'));
    expect(code).not.toBe(0);
    expect(Agent).not.toHaveBeenCalled();
  });

  it('feeds only declared dependencies as context', async () => {
    startMock
      .mockResolvedValueOnce('A-out')
      .mockResolvedValueOnce('B-out')
      .mockResolvedValueOnce('C-out');
    await run(writeWorkflow(
      `name: Deps\nsteps:\n  - name: a\n    agent: w\n    task: first\n  - name: b\n    agent: w\n    task: second\n  - name: c\n    agent: w\n    task: third\n    depends_on: [a]\n`));
    expect(startMock).toHaveBeenCalledTimes(3);
    const cPrompt = startMock.mock.calls[2][0] as string;
    expect(cPrompt).toContain('A-out');
    expect(cPrompt).not.toContain('B-out');
  });

  it('reads quotes, blocks, comments and lists as YAML does', async () => {
    startMock.mockResolvedValueOnce('A-out').mockResolvedValueOnce('B-out').mockResolvedValueOnce('C-out');
    const code = await run(writeWorkflow(
      `name: "Demo" # a comment\nagents:\n    writer:\n        instructions: |\n            You write.\n            Two lines.\n    editor: gpt-4o\n` +
      `steps:\n- name: "a"\n  agent: "writer"\n  task: |\n    Compare: cats\n    and dogs\n- name: b\n  agent: editor\n  task: 'second: one'\n` +
      `- name: c\n  agent: writer\n  task: third\n  depends_on:\n    - b\n`));
    expect(code).toBe(0);
    const agents = (Agent as unknown as jest.Mock).mock.calls.map(([config]) => config);
    expect(agents[0].instructions.trim()).toBe('You write.\nTwo lines.');
    expect(agents[1].llm).toBe('gpt-4o');
    expect(startMock.mock.calls.map(([prompt]) => prompt)).toEqual([
      'Compare: cats\nand dogs', 'A-out\n\nsecond: one', 'B-out\n\nthird',
    ]);
  });

  it('reads quotes, comments, blocks of text and lists as YAML does', async () => {
    startMock.mockResolvedValue('ok');
    const code = await run(writeWorkflow(`name: Text
agents:
  w:
    instructions: "Write well"  # style
  short: gpt-4o
steps:
  - name: a
    agent: w
    task: "first"
  - name: b
    agent: short
    task: |
      one
      two
    depends_on:
      - a
`));
    expect(code).toBe(0);
    expect((Agent as unknown as jest.Mock).mock.calls.map(([config]) => config)).toMatchObject([{ instructions: 'Write well' }, { llm: 'gpt-4o' }]);
    expect(startMock.mock.calls.map(([prompt]) => prompt)).toEqual(['first', 'ok\n\none\ntwo']);
  });

  it('means the declared dependency with previous_output and result', async () => {
    startMock.mockResolvedValueOnce('A-out').mockResolvedValueOnce('B-out').mockResolvedValue('ok');
    const code = await run(writeWorkflow('steps:\n  - name: a\n    task: first\n  - name: b\n    task: second\n'
      + '  - name: c\n    task: "about {{previous_output}} and {{result}}"\n    depends_on: [a]\n    condition: "{{previous_output}} == A-out"\n'));
    expect(code).toBe(0);
    expect(startMock.mock.calls[2][0]).toContain('about A-out and A-out');
  });

  describe('--parallel', () => {
    const answers = () => JSON.parse(String(logSpy.mock.calls.at(-1)[0]));
    const prompts = () => startMock.mock.calls.map(([prompt]) => prompt);

    it('starts a step when the steps it depends on are done, and gives it their answers', async () => {
      let running = 0;
      let most = 0;
      startMock.mockImplementation(async (prompt: string) => {
        most = Math.max(most, ++running);
        await new Promise((done) => setTimeout(done, 10));
        running--;
        return prompt === 'Classify' ? 'It is a bug' : `did ${prompt}`;
      });
      const code = await run(writeWorkflow(`variables: { result: green }
steps:
  - { name: three, task: Escalate, condition: "{{one}} contains bug", depends_on: [one] }
  - { name: one, task: Classify }
  - { name: free, task: 'Free {{result}}' }
  - { name: two, task: "Explain {{one}}" }
  - { name: bare, task: Bare, condition: "one contains zebra" }
  - { name: last, task: "Sum up {{previous_output}}" }
`), { parallel: true });
      expect(code).toBe(0);
      expect(prompts().slice(0, 2)).toEqual(['Classify', 'Free green']);
      expect(prompts()).toEqual(expect.arrayContaining(['It is a bug\n\nEscalate', 'Explain It is a bug']));
      expect(prompts().at(-1)).toMatch(/^did It is a bug\n\nEscalate\n\nIt is a bug\n\ndid Free green\n\ndid Explain It is a bug\n\nSum up did Explain It is a bug$/);
      expect(Object.entries<any>(answers().data.results).map(([name, { status }]) => [name, status])).toEqual([
        ['three', 'completed'], ['one', 'completed'], ['free', 'completed'], ['two', 'completed'], ['bare', 'skipped'], ['last', 'completed'],
      ]);
      expect(most).toBeGreaterThan(1);
    });

    it('does not ask a step whose dependency failed, and carries on with the others', async () => {
      startMock.mockImplementation(async (prompt: string) => { if (prompt === 'bad') throw new Error('no answer'); return 'ok'; });
      const code = await run(writeWorkflow(
        'steps:\n  - { name: a, task: bad }\n  - { name: b, task: next, depends_on: [a] }\n  - { name: c, task: after, depends_on: [b] }\n  - { name: d, task: other }\n'), { parallel: true });
      expect(code).not.toBe(0);
      expect(prompts()).toEqual(['bad', 'other']);
      expect(answers().error.message).toBe('1 of 4 step(s) failed: a: no answer');
      expect(Object.keys(answers().error.details.results)).toEqual(['a', 'd']);
    });

    it('refuses steps that wait for each other', async () => {
      const code = await run(writeWorkflow('steps:\n  - { name: a, task: x, depends_on: [b] }\n  - { name: b, task: y, depends_on: [a] }\n  - { name: c, task: z }\n'), { parallel: true });
      expect(code).not.toBe(0);
      expect(answers().error.message).toMatch(/wait for each other.*: a, b$/);
      expect(Agent).not.toHaveBeenCalled();
    });
  });

  it('rejects a dependency on a step that is not there', async () => {
    const code = await run(writeWorkflow('steps:\n  - name: a\n    task: first\n    depends_on: [b]\n'));
    expect(code).not.toBe(0);
    expect(Agent).not.toHaveBeenCalled();
  });
});
