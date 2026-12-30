/** Python 3 has another name on Windows. What runs Python code has to ask for that one. */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { createSubprocessExecutor } from '../../../src/agent/code';
import { createSubprocessRunner, resolveSandbox } from '../../../src/agent/features/sandbox';

const platform = Object.getOwnPropertyDescriptor(process, 'platform')!;
const { PATH, PRAISONAI_PYTHON } = process.env;
let empty: string;

beforeEach(() => {
  // With nothing on the PATH, the error names the program that was looked for.
  empty = fs.mkdtempSync(path.join(os.tmpdir(), 'no-programs-'));
  process.env.PATH = empty;
  delete process.env.PRAISONAI_PYTHON;
});
afterEach(() => {
  Object.defineProperty(process, 'platform', platform);
  process.env.PATH = PATH;
  if (PRAISONAI_PYTHON !== undefined) process.env.PRAISONAI_PYTHON = PRAISONAI_PYTHON;
  fs.rmSync(empty, { recursive: true, force: true });
});

it.each([['win32', 'python'], ['linux', 'python3']])('on %s the program is %s', async (system, program) => {
  Object.defineProperty(process, 'platform', { ...platform, value: system });
  const config = resolveSandbox({ timeout: 10 })!;
  expect((await createSubprocessRunner(config).execute('print(1)', { language: 'python', config })).stderr).toBe(`spawn ${program} ENOENT`);
  const context = { timeout: 10, maxOutputLength: 100, workingDirectory: empty, environment: {} };
  expect((await createSubprocessExecutor()('print(1)', 'python', context as any)).error).toBe(`spawn ${program} ENOENT`);
});
