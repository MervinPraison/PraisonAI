/** `praisonai-ts workflow` with a file in the format of AgentFlow, which is also Python's. */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { startModelServer, type ModelServer } from '../helpers/http-model-server';
import { execute as flow } from '../../src/cli/commands/flow';
import { execute } from '../../src/cli/commands/workflow';

let server: ModelServer;
let folder: string;
const before = { ...process.env };
beforeEach(async () => {
  server = await startModelServer((request: any) => {
    const system = String(request.messages[0].content);
    return { text: system.includes('classify') ? 'billing' : system.includes('money') ? 'refunded' : 'other' };
  });
  Object.assign(process.env, { OPENAI_API_KEY: 'test', OPENAI_BASE_URL: server.url });
  folder = fs.mkdtempSync(path.join(os.tmpdir(), 'flow-file-'));
});
afterEach(async () => {
  process.env = { ...before };
  jest.restoreAllMocks();
  fs.rmSync(folder, { recursive: true });
  await server.close();
});

async function run(yaml: string, options: object = {}, ...text: string[]) {
  const file = path.join(folder, 'flow.yaml');
  fs.writeFileSync(file, yaml);
  const said: string[] = [];
  jest.spyOn(console, 'log').mockImplementation((text) => { said.push(String(text)); });
  jest.spyOn(process, 'exit').mockImplementation(((code: number) => { throw new Error(`EXIT:${code}`); }) as any);
  const failed = await execute([file, ...text], { json: true, ...options }).then(() => undefined, (error) => error.message);
  return { failed, answer: JSON.parse(said.join('\n')) };
}

const FLOW = `name: Support
input: I want my money back
agents:
  sorter:
    instructions: You classify requests
  billing:
    instructions: You handle money
steps:
  - agent: sorter
    action: "Classify: {{input}}"
  - name: decide
    route:
      billing: [billing]
      default: [sorter]
`;

it('runs actions and patterns', async () => {
  const { failed, answer } = await run(FLOW, { model: 'gpt-4o-mini' });
  expect(failed).toBeUndefined();
  expect(server.requests).toHaveLength(2);
  expect(server.requests[0].messages.at(-1).content).toContain('Classify: I want my money back');
  expect(server.requests[0].body.model).toBe('gpt-4o-mini');
  expect(Object.values<any>(answer.data.results).map(({ status, output }) => [status, output])).toEqual([['completed', 'billing'], ['completed', 'refunded']]);
});

it('runs a roles file', async () => {
  const { failed } = await run('topic: tea\nroles:\n  writer:\n    role: Writer\n    goal: Write\n    backstory: You write\n    tasks:\n      draft:\n        description: Write about {topic}.\n');
  expect(failed).toBeUndefined();
  expect(server.requests[0].messages.at(-1).content).toContain('Write about tea.');
});

it('fails when a step fails, and when it cannot do what was asked', async () => {
  expect((await run(FLOW.replace('billing: [billing]', 'billing: [nobody]'))).failed).toBe('EXIT:1');
  expect((await run(FLOW, { parallel: true })).answer.error.message).toContain("Put the steps under a 'parallel:' step");
  expect(server.requests).toHaveLength(0);
});

const TASKS = 'name: T\nsteps:\n  - { name: one, task: Do one }\n  - { name: two, task: Do two }\n';

it('gives the text after the file to the steps', async () => {
  const asked = () => server.requests.map(({ messages }) => messages.at(-1).content);
  await run(FLOW, {}, 'Where is', 'my parcel?');
  expect(asked()[0]).toContain('Classify: Where is my parcel?');
  await run('topic: tea\nroles:\n  writer:\n    role: Writer\n    goal: Write\n    backstory: You write\n    tasks:\n      draft:\n        description: Write about {topic}.\n', {}, 'coffee');
  expect(asked().at(-1)).toContain('Write about coffee.');
  await run(TASKS, {}, 'coffee');
  expect(asked().slice(-2)).toEqual(['Do one\n\nInput: coffee', 'other\n\nDo two']);
  await run(TASKS.replace('Do two', 'Do {{input}}'), {}, 'coffee');
  expect(asked().slice(-2)).toEqual(['Do one', 'other\n\nDo coffee']);
});

it('a failed run keeps the answers so far in the JSON', async () => {
  const script = ({ messages }: any) => (String(messages.at(-1).content).includes('two') ? { status: 400, error: { message: 'no' } } : { text: 'one is done' });
  jest.spyOn(console, 'error').mockImplementation(() => undefined);
  for (const yaml of [TASKS, `agents: { a: { instructions: A } }\n${TASKS.replace(/name: (one|two), task/g, 'name: $1, agent: a, action')}`]) {
    server.setScript(script);
    const { failed, answer } = await run(yaml);
    expect(failed).toBe('EXIT:1');
    expect(answer.error.details.results).toMatchObject({ one: { status: 'completed', output: 'one is done' }, two: { status: 'failed' } });
  }
});

it('--trace prints what ran to stderr, and --json stays JSON', async () => {
  const said = jest.spyOn(console, 'error').mockImplementation(() => undefined);
  const { answer } = await run(FLOW, { trace: true });
  expect(answer.success).toBe(true);
  const lines = said.mock.calls.map(([line]) => line);
  expect(lines).toEqual(expect.arrayContaining([expect.stringMatching(/^ +workflow Support: completed, \d+ms$/), expect.stringMatching(/^ +agent sorter: completed/)]));
});

it('flow show and flow dot draw the steps of a file', async () => {
  const said: string[] = [];
  jest.spyOn(console, 'log').mockImplementation((text) => { said.push(String(text)); });
  const files = [FLOW, TASKS].map((yaml, i) => {
    const file = path.join(folder, `draw${i}.yaml`);
    fs.writeFileSync(file, yaml);
    return file;
  });
  for (const file of files) await flow(['show', file], {});
  await flow(['dot', files[0]], {});
  const [patterns, tasks, dot] = said;
  expect(patterns).toMatch(/Start[\s\S]*sorter[\s\S]*route[\s\S]*\[billing\][\s\S]*\(to join\)/);
  expect(patterns).not.toContain('yaml');
  expect(tasks.split('\n').map((line) => line.replace(/^\W+/, ''))).toEqual(['Start', 'one', 'two', 'End']);
  expect(dot).toContain('[label="billing"]');
  expect(server.requests).toHaveLength(0);
});
