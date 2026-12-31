/** The hosted code tool. The run with the real @vercel/sandbox package needs that package, so its shape stands in here. */
const created: any[] = [];
const commands: any[] = [];
let stopped = 0;
let answer: (command: any) => Promise<{ exitCode: number; out?: string; err?: string }>;

jest.mock('@vercel/sandbox', () => ({
  Sandbox: {
    create: async (options: any) => {
      created.push(options);
      return {
        runCommand: async (command: any) => {
          commands.push(command);
          const { exitCode, out = '', err = '' } = await answer(command);
          return { exitCode, stdout: async () => out, stderr: async () => err };
        },
        stop: async () => { stopped++; },
      };
    },
  },
}), { virtual: true });

import { codeExecution } from '../../../src/tools/builtins/code-execution';
import { loadTools } from '../../../src/agent/features/toolsets';
import { ApprovalManager, getApprovalManager, setApprovalManager } from '../../../src/ai/tool-approval';

const KEYS = ['VERCEL_OIDC_TOKEN', 'VERCEL_TOKEN', 'VERCEL_TEAM_ID', 'VERCEL_PROJECT_ID'];
beforeEach(() => {
  created.length = commands.length = stopped = 0;
  KEYS.forEach((key) => delete process.env[key]);
  answer = async () => ({ exitCode: 0, out: '42\n' });
});
afterAll(() => KEYS.forEach((key) => delete process.env[key]));

it('runs the code in a sandbox of its own, and returns what it printed', async () => {
  Object.assign(process.env, { VERCEL_TOKEN: 't', VERCEL_TEAM_ID: 'team', VERCEL_PROJECT_ID: 'project' });
  expect(await codeExecution().execute({ code: 'print(42)' })).toEqual({ result: '42\n', stdout: '42\n', stderr: '', success: true });
  expect(created[0]).toMatchObject({ runtime: 'python3.13', persistent: false, token: 't', teamId: 'team', projectId: 'project' });
  expect(commands[0]).toMatchObject({ cmd: 'python3', args: ['-c', 'print(42)'] });
  expect(stopped).toBe(1);
});

it('reports a failing program, a time limit and a cancelled run, and always stops the sandbox', async () => {
  process.env.VERCEL_OIDC_TOKEN = 'oidc';
  answer = async () => ({ exitCode: 1, err: 'NameError' });
  expect(await codeExecution().execute({ code: 'x' })).toMatchObject({ success: false, stderr: 'NameError' });

  answer = ({ signal }) => new Promise((_, reject) => signal.addEventListener('abort', () => reject(new Error('aborted'))));
  expect(await codeExecution({ timeoutMs: 20 }).execute({ code: 'x' })).toMatchObject({ success: false, stderr: 'Stopped after 0.02 seconds' });
  expect(await codeExecution({ timeout: 10 }).execute({ code: 'x' })).toMatchObject({ stderr: 'Stopped after 0.01 seconds' });
  const cancel = new AbortController();
  setTimeout(() => cancel.abort(new Error('stop it')), 20);
  await expect(codeExecution().execute({ code: 'x' }, { signal: cancel.signal })).rejects.toThrow('stop it');
  expect(stopped).toBe(4);
});

it('asks for credentials before it starts anything', async () => {
  await expect(codeExecution().execute({ code: '1' })).rejects.toThrow(/VERCEL_OIDC_TOKEN/);
  expect(created).toHaveLength(0);
});

it('execute_code of the code toolset uses the sandbox when it is set up', async () => {
  const previous = getApprovalManager();
  const yes = new ApprovalManager();
  yes.addAutoApprove('execute_code');
  setApprovalManager(yes);
  try {
    process.env.VERCEL_OIDC_TOKEN = 'oidc';
    const { execute_code } = await loadTools(['execute_code']);
    expect(await execute_code.execute({ code: 'import os\nprint(42)' })).toMatchObject({ result: '42\n', success: true });
    expect(created).toHaveLength(1);
  } finally {
    setApprovalManager(previous);
  }
});
