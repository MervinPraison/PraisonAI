/** Whole YAML files, run against a local model server, and what they may say. */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent, YAMLWorkflowParser, createWorkflowFromYAML, loadWorkflowFromFile, parseYAMLWorkflow, validateWorkflowDefinition } from '../../../src';

let server: ModelServer;
let env: NodeJS.ProcessEnv;
let warned: jest.SpyInstance;
beforeEach(async () => {
  env = { ...process.env };
  server = await startModelServer((_request, index) => ({ text: `answer ${index + 1}` }));
  Object.assign(process.env, { OPENAI_BASE_URL: server.url, OPENAI_API_KEY: 'dummy' });
  warned = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
});
afterEach(async () => { warned.mockRestore(); process.env = env; await server.close(); });

const sent = (index: number, role: string) => server.requests[index].messages.filter((m) => m.role === role).map((m) => m.content).pop();
const warnings = () => warned.mock.calls.map(([line]) => String(line)).join('\n');

const ROLES = `
framework: praisonai
topic: tea
roles:
  researcher:
    role: "{topic} researcher"
    goal: Find facts about {topic}
    backstory: You know {topic}, {unknown} and {{topic}}
    llm: { model: gpt-4o-mini }
    max_iter: 3
    tasks:
      find:
        description: Research {topic} and {{topic}}
  writer:
    role: Writer
    backstory: You write
    llm: gpt-4o-mini
    tasks:
      write:
        description: Write it up
`;

it('runs a roles file: fills in {topic}, tells role and goal, and hands on the previous answer', async () => {
  const { output, results } = await new YAMLWorkflowParser().parseString(ROLES).run('');
  expect(sent(0, 'system')).toContain('You know tea, {unknown} and {{topic}}\n\nYour Role: tea researcher\n\nYour Goal: Find facts about tea');
  expect(sent(0, 'user')).toBe('Research tea and tea');
  expect(sent(1, 'user')).toBe('Write it up\n\nContext from previous step:\nanswer 1');
  expect([output, results.map((step) => step.stepName)]).toEqual(['answer 2', ['find', 'write']]);
  expect(warnings()).toBe('');
});

it('uses `input:` when run() gets none, `workflow.llm`, the short form of an agent, and a name for each step', async () => {
  const flow = new YAMLWorkflowParser().parseString(`
name: demo
input: "tea with {{tone}}"
workflow: { llm: gpt-4o }
variables: { tone: calm }
agents:
  r: gpt-4o-mini
  w: { name: W, instructions: Write }
steps:
  - { agent: r, action: "Find {{input}}", output_variable: facts }
  - { agent: w, action: "Use {{facts}}" }
  - { agent: w, action: Shorten }
`);
  const { results } = await flow.run('');
  expect(sent(0, 'user')).toBe('Find tea with calm');
  expect(sent(1, 'user')).toBe('Use answer 1');
  expect(server.requests.map((request) => request.body.model)).toEqual(['gpt-4o-mini', 'gpt-4o', 'gpt-4o']);
  expect(results.map((step) => step.stepName)).toEqual(['r', 'W', 'W_3']);
  await flow.run('milk');
  expect(sent(3, 'user')).toBe('Find milk');
});

it('gives the last answer of an agent under its name, and the answer of each step under the name of the step', async () => {
  const parse = (steps: string) => new YAMLWorkflowParser().parseString(`
agents: { w: { role: W }, r: { role: R } }
steps:
${steps}`);
  const flow = parse(`
  - { agent: w, action: Draft }
  - { agent: r, action: "Review {{w}}" }
  - { agent: w, action: Final }
  - { agent: w, action: Never, condition: "1 > 2" }
  - { agent: r, action: "{{w}} {{w_output}} {{w_3}}", condition: "w contains 3" }
`);
  const { results, context } = await flow.run('x');
  expect(results.map((step) => step.stepName)).toEqual(['w', 'r', 'w_3', 'w_4', 'r_5']);
  expect([sent(1, 'user'), sent(3, 'user')]).toEqual([expect.stringMatching(/^Review answer 1/), expect.stringMatching(/^answer 3 answer 1 answer 3/)]);
  expect(['w', 'w_3', 'r', 'r_5'].map((name) => context.get(name))).toEqual(['answer 3', 'answer 3', 'answer 4', 'answer 4']);

  // In a loop, that is the answer of this round.
  await parse(`
  - loop: { over: items }
    steps:
      - { agent: w, action: Draft }
      - { agent: r, action: "Review {{w}}" }
      - { agent: w, action: Final }
`).run('x', { variables: { items: ['a', 'b'] } });
  expect([sent(5, 'user'), sent(8, 'user')]).toEqual([expect.stringMatching(/^Review answer 5/), expect.stringMatching(/^Review answer 8/)]);

  // A step that was given the name keeps it.
  const named = await parse(`
  - { name: w, agent: r, action: Named }
  - { agent: w, action: Other }
`).run('x');
  expect(named.context.get('w')).toBe('answer 11');
});

it.each([['continue', ['skipped', 'completed']], ['stop', ['failed']], ['sometimes', ['failed']]])('on_error: %s', async (policy, statuses) => {
  const fail = jest.fn(() => { throw new Error('no'); });
  const parser = new YAMLWorkflowParser({ fail });
  const { results } = await parser.parseString(`
steps:
  - { name: bad, tool: fail, on_error: ${policy}, max_retries: 2 }
  - { name: next, action: Go on }
`).run('x');
  expect(results.map((step) => step.status)).toEqual(statuses);
  expect(fail).toHaveBeenCalledTimes(3);
  expect(warnings()).toContain(policy === 'sometimes' ? "on_error 'sometimes' is not" : '');
});

it('calls the functions named in `callbacks:` and keeps `history:`', async () => {
  const seen: string[] = [];
  const parser = new YAMLWorkflowParser({ up: (text: string) => text.toUpperCase() });
  parser.registerCallback('log', (step: string, result: any) => { seen.push(`${step} ${result}`); });
  const flow = parser.parseString(`
history: true
callbacks: { on_step_complete: log, on_step_start: missing }
steps: [{ name: s, tool: up }]
`);
  await flow.run('hi');
  expect(seen).toEqual(['s HI']);
  expect(flow.getHistory()).toMatchObject([{ step: 's', success: true, output: 'HI' }]);
  expect(warnings()).toContain("no function named 'missing'");
});

it('reads agent options, and says which ones have no effect', async () => {
  const parser = new YAMLWorkflowParser({ look: [() => 'x'][0] });
  const flow = parser.parseString(`
process: hierarchical
agents:
  a: { instructions: A, llm: { model: gpt-4o-mini }, tools: [look, nope], tool_choice: required, max_rpm: 3 }
steps: [{ agent: a, action: Go, guardrail: Be kind }]
`);
  server.setScript([{ tools: [{ name: 'look', args: {} }] }, { text: 'done' }]);
  await flow.run('x');
  expect(server.requests[1].toolMessages[0].content).toBe('x');
  expect(server.requests[0].body.tool_choice).toBe('required');
  expect(server.requests[0].toolNames).toEqual(['look']);
  for (const text of ["process 'hierarchical'", "no tool named 'nope'", "'max_rpm' has no effect", "'guardrail' has no effect"]) expect(warnings()).toContain(text);
});

it.each([
  ['at the top', 'durable: true\n', "Workflow 'W'"],
  ['in the settings', 'workflow: { durable: true }\n', "Workflow 'W'"],
  ['in a step', '', "Step 's'"],
])('says that `durable` %s has no effect, so that nobody counts on it after a crash', (_, line, place) => {
  new YAMLWorkflowParser({ up: (text: string) => text }).parseString(`name: W\n${line}steps: [{ name: s, tool: up, durable: ${!line} }]`);
  expect(warnings()).toContain(`${place}: 'durable' has no effect in a YAML workflow of the JavaScript SDK`);
});

describe('a slip in a key', () => {
  const names = (yaml: string) => {
    const parser = new YAMLWorkflowParser({ up: (text: string) => text });
    for (const name of ['a', 'b']) parser.registerAgent(name, { chat: async (text: string) => text });
    parser.parseString(yaml);
    return warned.mock.calls.map(([line]) => String(line)).filter((line) => / (is|are) not (a key|keys) of /.test(line)).map((line) => line.replace(/^.*?(?=(Workflow|Step|Task|A step) )/, ''));
  };

  it.each([
    ['in a step', 'steps: [{ agent: a, actoin: Write the report }]', "Step 'a': 'actoin' is not a key of a step. Did you mean 'action'?"],
    ['two in one step', 'steps: [{ name: s, agent: a, max_retrys: 2, expected_ouput: x }]', "Step 's': 'max_retrys', 'expected_ouput' are not keys of a step. Did you mean 'max_retries', 'expected_output'?"],
    ['that is like no key', 'steps: [{ name: s, agent: a, colour: red }]', "Step 's': 'colour' is not a key of a step."],
    ['at the top', 'topicc: tea\nsteps: [{ agent: a }]', "Workflow 'W': 'topicc' is not a key of a workflow. Did you mean 'topic'?"],
    ['in the settings', 'workflow: { verbos: true }\nsteps: [{ agent: a }]', "Workflow 'W': 'verbos' is not a key of 'workflow:'. Did you mean 'verbose'?"],
    ['in the task of a role', 'roles: { r: { role: R, backstory: B, tasks: { t: { descripton: Go } } } }', "Task 't': 'descripton' is not a key of a task. Did you mean 'description'?"],
    ['in a loop', 'steps: [{ loop: { ovr: xs, from_csv: x.csv }, agent: a }]', "Step 'a': 'ovr' is not a key of 'loop:'. Did you mean 'over'?"],
    ['in the step of a loop', 'steps: [{ loop: { over: xs }, step: { agent: a, acton: x } }]', "Step 'a': 'acton' is not a key of a step. Did you mean 'action'?"],
    ['in a repeat', 'steps: [{ repeat: { untl: ok }, agent: a }]', "Step 'a': 'untl' is not a key of 'repeat:'. Did you mean 'until'?"],
    ['in a list of parallel steps', 'steps: [{ parallel: [{ agent: a, acton: x }, { agent: b }] }]', "Step 'a': 'acton' is not a key of a step. Did you mean 'action'?"],
    ['in parallel', 'steps: [{ parallel: { max_worker: 2, steps: [{ agent: a }] } }]', "Step 'parallel': 'max_worker' is not a key of 'parallel:'. Did you mean 'max_workers'?"],
    ['in an if', 'steps: [{ if: { condition: "1 > 0", than: [{ agent: a }], then: [{ agent: b }] } }]', "Step 'if': 'than' is not a key of 'if:'. Did you mean 'then'?"],
    ['behind an if', 'steps: [{ if: { condition: "1 > 0", then: [{ agent: b, acton: x }] } }]', "Step 'b': 'acton' is not a key of a step. Did you mean 'action'?"],
    ['next to a condition', 'steps: [{ condition: "1 > 0", nme: x, route: { x: a } }]', "Step 'route': 'nme' is not a key of a step. Did you mean 'name'?"],
  ])('is named: %s', (_, yaml, said) => {
    expect(names(`name: W\n${yaml}`)).toEqual([said]);
  });

  it('is not seen in notes of your own, in keys that only Python reads, or in the names of routes', () => {
    expect(names(`
name: W
x-owner: me
_draft: true
metadata: { any: thing }
steps:
  - { agent: a, x-note: later, _why: because, context: [b], callback: none }
  - { name: r, route: { anything: a, default: b } }
  - { include: { recipe: other, input: x } }
`)).toEqual([]);
  });

  it('is in the list of validateWorkflowDefinition()', () => {
    expect(validateWorkflowDefinition(parseYAMLWorkflow('name: W\nsteps:\n  - name: s\n    typ: agent\n    agent: a\n')))
      .toEqual(["Step 's': 'typ' is not a key of a step. Did you mean 'type'?"]);
    expect(validateWorkflowDefinition({ name: 'W', steps: [{ name: 's', type: 'agent', agent: 'a', outptu: 'x' } as any] }))
      .toEqual(["Step 's': 'outptu' is not a key of a step. Did you mean 'output'?"]);
  });
});

it('reads conditions, a repeat over steps and `until` with a variable', async () => {
  const parser = new YAMLWorkflowParser({ add: (text: string) => `${text}a` });
  const { output, results } = await parser.parseString(`
variables: { level: 3 }
steps:
  - { name: no, tool: add, condition: "{{level}} > 5" }
  - { name: yes, tool: add, condition: level >= 3 }
  - repeat: { until: "{{repeat_iterations}} >= 2", max_iterations: 9 }
    steps: [{ name: one, tool: add }, { name: two, tool: add }]
`).run('x');
  expect(output).toBe('xaaaaa');
  expect(results[0].status).toBe('skipped');
});

it('`condition: false` skips a step, a pattern and a task of a role; `if:` needs no braces', async () => {
  const parser = new YAMLWorkflowParser({ add: (text: string) => `${text}a`, no: () => 'never' });
  const { output } = await parser.parseString(`
variables: { level: 3 }
steps:
  - { name: one, tool: add, condition: true }
  - { name: two, tool: no, condition: false }
  - { name: three, tool: no, condition: off }
  - { name: four, tool: no, condition: "{{previous_output}} contains z" }
  - { repeat: { max_iterations: 2 }, steps: [{ name: five, tool: no }], condition: level > 5 }
  - if: { condition: level == 3, then: [{ name: six, tool: add }], else: [{ name: seven, tool: no }] }
  - if: { condition: false, then: [{ name: eight, tool: no }] }
`).run('x');
  expect(output).toBe('xaa');
  const { results } = await new YAMLWorkflowParser().parseString(`
topic: tea
roles: { writer: { role: Writer, goal: Write, backstory: You write, tasks: { draft: { description: Write, condition: false } } } }
`).run('x');
  expect(results[0].status).toBe('skipped');
  expect(server.requests).toHaveLength(0);
});

it('`timeout:` counts in seconds, and says so when it is not a number', async () => {
  // It never ends, so each run that ends was ended by its limit.
  const slow = () => new Promise(() => undefined);
  const parser = new YAMLWorkflowParser({ slow, quick: () => 'quick' });
  const { results } = await parser.parseString('steps:\n  - { name: a, tool: slow, timeout: 0.05, on_error: continue }\n  - { name: b, tool: quick, timeout: soon }\n').run('x');
  expect(results.map(({ status }) => status)).toEqual(['skipped', 'completed']);
  expect(results[0].error?.message).toBe('Step a timed out after 50ms');
  expect(warnings()).toContain("Step 'b': timeout 'soon' is not a number of seconds");
  await expect(parser.parseString('steps:\n  - { parallel: [{ name: a, tool: slow }], timeout: 0.05 }\n').run('x')).rejects.toThrow('timed out after 50ms');
});

it('writes `output_file` and reads `output_json`', async () => {
  const folder = process.env.PRAISONAI_PROJECT_ROOT = fs.mkdtempSync(path.join(os.tmpdir(), 'yaml-flow-'));
  server.setScript([{ text: '{"n":1}' }]);
  const { output } = await new YAMLWorkflowParser().parseString(`
agents: { a: { instructions: A, llm: gpt-4o-mini } }
steps: [{ agent: a, output_json: true, output_file: out/{{input}}.json, create_directory: true }]
`).run('x');
  expect(output).toEqual({ n: 1 });
  expect(JSON.parse(fs.readFileSync(path.join(folder, 'out/x.json'), 'utf8'))).toEqual({ n: 1 });
  fs.rmSync(folder, { recursive: true });
});

it.each([
  ['a schema', '{ type: object, properties: { n: { type: integer } }, required: [n] }'],
  ['`field: type` pairs, as the docs write them', '{ n: integer }'],
])('sends `output_json` to the model: %s', async (_kind, asked) => {
  server.setScript([{ text: '{"n":1}' }]);
  const { output } = await new YAMLWorkflowParser().parseString(`
agents: { a: { instructions: A, llm: gpt-4o-mini } }
steps: [{ agent: a, output_json: ${asked} }]
`).run('x');
  expect(output).toEqual({ n: 1 });
  expect(server.requests[0].body.response_format?.json_schema?.schema)
    .toEqual({ type: 'object', properties: { n: { type: 'integer' } }, required: ['n'] });
});

describe('parseYAMLWorkflow and createWorkflowFromYAML', () => {
  it('read quotes, comments, `input:` and `output:`', async () => {
    const writer = new Agent({ name: 'writer', instructions: 'W', llm: 'gpt-4o-mini', verbose: false });
    const definition = parseYAMLWorkflow(`
name: "review"  # the name
steps:
  - name: write
    type: agent
    agent: 'writer' # who
    input: "About {{input}}: {{tone}}"
    output: draft
  - name: check
    type: tool
    tool: check
    input: "{{draft}}!"
`);
    const { workflow, errors } = createWorkflowFromYAML(definition, { writer }, { check: (text: string) => text });
    expect([definition.name, errors]).toEqual(['review', []]);
    expect((await workflow.run('tea', { variables: { tone: 'calm' } })).output).toBe('answer 1!');
    expect(sent(0, 'user')).toBe('About tea: calm');
  });

  it('say which step types they do not run', () => {
    const { errors, workflow } = createWorkflowFromYAML({ name: 'x', steps: [{ name: 'all', type: 'parallel' }] });
    expect(errors).toEqual([expect.stringContaining("type 'parallel' is not supported")]);
    expect(workflow.stepCount).toBe(0);
  });
});

it('runs the tasks that stand under `agents:`, and says when a file has nothing to run', async () => {
  const parser = new YAMLWorkflowParser();
  await parser.parseString(ROLES.replace('roles:', 'agents:')).run('');
  expect(sent(0, 'user')).toBe('Research tea and tea');
  expect(sent(1, 'user')).toBe('Write it up\n\nContext from previous step:\nanswer 1');
  expect(warnings()).toBe('');
  parser.parseString('name: empty\nagents: { a: { instructions: A } }');
  expect(warnings()).toContain("Workflow 'empty' has no steps");
  expect(() => parser.parseString('steps:\n  write it')).toThrow("'steps' must be a list");
});

it('uses `model:`, `temperature:` and the limits of an agent, and names the settings it does not use', async () => {
  await new YAMLWorkflowParser().parseString(`
agents:
  a: { instructions: A, model: gpt-4o-mini, max_execution_time: 60, skills: [x], execution: { max_iter: 2, durable: true } }
  b: { instructions: B, llm: { model: gpt-4o, temperature: 0.1, max_tokens: 50, seed: 4 } }
steps: [{ agent: a, action: Go }, { agent: b, action: Go on }]
`).run('x');
  expect(server.requests.map(({ body }) => body.model)).toEqual(['gpt-4o-mini', 'gpt-4o']);
  expect(server.requests[1].body).toMatchObject({ temperature: 0.1, max_tokens: 50 });
  expect(warnings()).toContain("Agent 'a': 'skills', 'execution.durable' has no effect");
  expect(warnings()).toContain("Agent 'b': 'llm.seed' has no effect");
  expect(warnings()).not.toContain('max_execution_time');
});

it('tells the agent the `expected_output` of its task', async () => {
  await new YAMLWorkflowParser({ up: (text: string) => text }).parseString(`
topic: tea
roles:
  r:
    role: R
    backstory: You write
    tasks:
      find: { description: "Find {topic}", expected_output: "Three points about {{topic}}" }
      write: { expected_output: One line }
`).run();
  expect(sent(0, 'user')).toBe('Find tea\n\nExpected output: Three points about tea');
  expect(sent(1, 'user')).toBe('answer 1\n\nExpected output: One line');
  expect(warnings()).toBe('');
  new YAMLWorkflowParser({ up: (text: string) => text }).parseString('steps: [{ name: s, tool: up, expected_output: Text }]');
  expect(warnings()).toContain("Step 's': 'expected_output' has no effect without an agent");
});

it('reads yes, no, on and off as Python does where a setting is on or off', async () => {
  const cwd = process.cwd();
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'yaml-on-off-'));
  process.chdir(folder);
  try {
    const parser = new YAMLWorkflowParser({ bad: () => { throw new Error('no'); } });
    const flow = parser.parseString(`
history: yes
agents: { a: { instructions: A, planning: no, verbose: Off } }
steps:
  - { name: bad, tool: bad, skip_on_failure: On }
  - { agent: a, action: Go, output_file: out/a.md, create_directory: yes, output_json: no }
  - { agent: a, action: "Say {{item}}", loop: { over: words, parallel: yes } }
`);
    const { output, results } = await flow.run('x', { variables: { words: ['yes', 'no'] } });
    expect(results.map(({ status }) => status)).toEqual(['skipped', 'completed', 'completed', 'completed']);
    expect(fs.readFileSync('out/a.md', 'utf-8')).toBe('answer 1');
    expect(output.split('\n---\n')).toHaveLength(2);
    expect([1, 2].map((index) => sent(index, 'user')).sort()).toEqual(['Say no', 'Say yes'].map((text) => expect.stringContaining(text)));
    expect(flow.getHistory()).toHaveLength(4);
    expect((flow as any).steps[2].config.parallel).toBe(true);
    expect(warnings()).toBe('');
  } finally {
    process.chdir(cwd);
    fs.rmSync(folder, { recursive: true });
  }
});

it.each([
  ['agents: { r: { role: R } }\nsteps:\n  - agent: r\n    action: Do\n', '1 of 1'],
  ['steps:\n  - name: a\n    agent: r\n  - agent: r\n    action: Do\n', '1 of 2'],
  ['roles:\n  r:\n    tasks:\n      t1: { description: Do }\n', '1 of 1'],
  ['name: ok\nsteps:\n  - name: a\n    agent: r\n', undefined],
  ['name: ok\nsteps:\n  - name: a\n    agent: r\n   odd: [\n', undefined],
])('loadWorkflowFromFile() names the parser for the steps it cannot read (%#)', async (yaml, expected) => {
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'yaml-load-'));
  fs.writeFileSync(path.join(folder, 'flow.yaml'), yaml);
  const { errors } = await loadWorkflowFromFile(path.join(folder, 'flow.yaml'), { r: { chat: async () => 'ok' } });
  expect(errors).toEqual(expected ? [expect.stringMatching(new RegExp(`^${expected} step.*YAMLWorkflowParser\\(\\)\\.parseFile`))] : []);
  fs.rmSync(folder, { recursive: true });
});
