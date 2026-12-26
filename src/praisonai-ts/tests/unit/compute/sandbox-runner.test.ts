import { ComputeSandboxRunner } from '../../../src/compute/sandbox-runner';
import { defaultSandboxConfig } from '../../../src/agent/features/sandbox';

const system = Object.getOwnPropertyDescriptor(process, 'platform')!;
afterEach(() => { Object.defineProperty(process, 'platform', system); });

it.each([['win32', 32_767], ['linux', 128 * 1024]])('long code is sent in parts that a command line of %s can hold', async (platform, limit) => {
  Object.defineProperty(process, 'platform', { ...system, value: platform });
  const commands: string[] = [];
  const provider: any = {
    isAvailable: async () => true,
    provision: async () => ({ id: 'one' }),
    execute: async (_id: string, command: string) => { commands.push(command); return { exitCode: 0, stdout: '', stderr: '' }; },
    shutdown: async () => {},
  };
  const code = `print("${'é'.repeat(100_000)}")`;
  await new ComputeSandboxRunner('docker', provider).execute(code, { language: 'python', config: defaultSandboxConfig() });
  expect(Math.max(...commands.map((command) => command.length))).toBeLessThan(limit);
  const sent = commands.map((command) => /^printf %s '?([A-Za-z0-9+/=]*)'? >>/.exec(command)?.[1] ?? '').join('');
  expect(Buffer.from(sent, 'base64').toString()).toBe(code);
});
