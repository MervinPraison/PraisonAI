/** `praisonai-ts workflow` with a file in the format of AgentFlow, which is also Python's. */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { startModelServer, type ModelServer } from '../helpers/http-model-server';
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

async function run(yaml: string, options: object = {}) {
  const file = path.join(folder, 'flow.yaml');
  fs.writeFileSync(file, yaml);
  const said: string[] = [];
  jest.spyOn(console, 'log').mockImplementation((text) => { said.push(String(text)); });
  jest.spyOn(process, 'exit').mockImplementation(((code: number) => { throw new Error(`EXIT:${code}`); }) as any);
  const failed = await execute([file], { json: true, ...options }).then(() => undefined, (error) => error.message);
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
