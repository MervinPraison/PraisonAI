/** `praisonai-ts run --durable`, `--interrupted` and `--resume`, with the model on a real local socket. */
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { RunJournal } from '../../../src/runtime';
import { execute, type RunOptions } from '../../../src/cli/commands/run';
import { Agent } from '../../../src/agent/simple';
import { mockModel, toolCall } from '../../../src/testing';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';

let server: ModelServer;
let home: string;
let printed: string;
const saved = { ...process.env };

beforeEach(async () => {
  home = mkdtempSync(join(tmpdir(), 'cli-resume-'));
  server = await startModelServer();
  Object.assign(process.env, { PRAISONAI_HOME: home, OPENAI_API_KEY: 'test', OPENAI_BASE_URL: server.url });
  const keep = (chunk: unknown) => { printed += String(chunk); return true; };
  jest.spyOn(process.stdout, 'write').mockImplementation(keep as never);
  for (const name of ['log', 'warn', 'error'] as const) jest.spyOn(console, name).mockImplementation((...args: unknown[]) => { keep(`${args[0] ?? ''}\n`); });
  jest.spyOn(process, 'exit').mockImplementation(((code: number) => { throw new Error(`exit ${code}`); }) as never);
});
afterEach(async () => {
  jest.restoreAllMocks();
  process.env = { ...saved };
  await server.close();
  rmSync(home, { recursive: true, force: true });
});

const run = async (task: string, options: RunOptions = {}): Promise<string> => {
  printed = '';
  await execute(task ? [task] : [], { model: 'gpt-4o-mini', ...options }).catch((error) => { printed += error.message; });
  return printed;
};
const down = () => server.setScript(() => ({ status: 503, error: 'down' }) as any);
const up = () => server.setScript(() => ({ text: 'Paris' }));

it('goes on with a run that did not end', async () => {
  expect(await run('', { interrupted: true })).toBe('No run was interrupted.\n');
  down();
  const failed = await run('What is\nthe capital of France? '.repeat(5), { durable: true, output: 'text' });
  const id = /Go on with it: praisonai-ts run --resume (\S+)/.exec(failed)![1];

  const list = await run('', { interrupted: true });
  expect(list).toContain(id);
  expect(list).toContain('CLI Agent');
  expect(list).toMatch(/ What is the capital of France\? What is the capital of France\s*$/);
  const { data } = JSON.parse(await run('', { interrupted: true, json: true }));
  expect(data).toMatchObject({ count: 1, runs: [{ id, agent: 'CLI Agent', task: 'What is\nthe capital of France? '.repeat(5) }] });
  expect(data.runs[0]).toMatchObject({ attempts: 1, lastError: expect.stringContaining('503') });
  expect(Math.abs(data.runs[0].startedAt - Date.now())).toBeLessThan(60_000);

  up();
  expect(await run('Another task', { resume: id, output: 'text' })).toContain('Resume prompt does not match');
  expect(JSON.parse(await run('', { resume: id, json: true })).data).toMatchObject({ result: 'Paris', runId: id });
  expect(await run('', { resume: id, output: 'text' })).toContain(`Cannot resume terminal durable run '${id}' (status='succeeded')`);
  expect(await run('', { interrupted: true })).toBe('No run was interrupted.\n');
});

it('removes the runs that have ended', async () => {
  down();
  const id = /--resume (\S+)/.exec(await run('Open', { durable: true, output: 'text' }))![1];
  up();
  await run('Done', { durable: true, output: 'text' });
  expect(await run('', { deleteEnded: true })).toBe('Removed 1 ended run.\n');
  expect(JSON.parse(await run('', { deleteEnded: true, json: true })).data).toEqual({ deleted: 0 });
  expect(await run('', { interrupted: true })).toContain(id);
});

it('removes nothing when it was asked for something else as well', async () => {
  up();
  await run('Done', { durable: true, output: 'text' });
  for (const [task, more] of [['Capital of France?', {}], ['yes', {}], ['', { resume: 'x' }], ['', { interrupted: true }], ['', { durable: true }], ['', { agent: 'shop.yaml' }]] as const) {
    const said = await run(task, { deleteEnded: true, ...more });
    expect(said).toContain('--delete-ended stands alone');
    expect(said).toContain('exit 2');
  }
  expect(await run('', { deleteEnded: true })).toBe('Removed 1 ended run.\n');
});

it('does not go on with the run of another agent, or one that nobody knows', async () => {
  const file = join(home, 'shop.yaml');
  writeFileSync(file, 'name: Shop\ninstructions: You sell.\n');
  down();
  const id = /--resume (\S+)/.exec(await run('Sell it', { durable: true, agent: file }))![1];
  up();
  expect(await run('', { resume: id })).toContain("is one of the agent 'Shop', and this one is 'CLI Agent'");
  expect(await run('Sell it', { resume: id })).toContain("is one of the agent 'Shop'");
  expect(await run('', { resume: id, agent: file, output: 'text' })).toBe('Paris\n');
  const journal = new RunJournal();
  await journal.openRun('t1', { agent: 'Shop', task: 'Sell it', metadata: { team: {} } });
  await journal.close();
  expect(await run('', { resume: 't1', agent: file })).toContain("is one of the team 'Shop'");
  expect(await run('', { resume: 'x' })).toContain("Cannot resume unknown durable run 'x'");
  expect(await run('')).toContain('Please provide a task');
});

it('does not say to go on with a run that waits for a person, which would wait again', async () => {
  const pay = { name: 'pay', description: 'x', execute: () => 'paid' };
  const agent = new Agent({ name: 'CLI Agent', instructions: 'x', verbose: false, llm: mockModel([toolCall('pay', {})]), tools: [pay], approval: true, durable: true, onApproval: 'suspend' });
  const { runId } = await agent.start('Pay', { returnOutcome: true });
  up();
  const text = await run('', { resume: runId, output: 'text' });
  expect(text).toContain('waits for an approval of "pay"');
  expect(text).not.toContain('Go on with it');
});

it('writes nothing down unless it is asked to', async () => {
  up();
  expect(JSON.parse(await run('Hi', { json: true })).data).not.toHaveProperty('runId');
  expect(await run('', { interrupted: true })).toBe('No run was interrupted.\n');
});
