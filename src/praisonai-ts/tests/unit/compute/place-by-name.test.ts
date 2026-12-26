/**
 * `toolsRunOn: 'local'` and `'docker'` name the compute places, also in a
 * program that never imported `praisonai/compute`: from `praisonai/core`,
 * `praisonai/mobile`, or a bundle that dropped the unused exports.
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { Agent } from '../../../src/agent/simple';
import { ApprovalManager, setApprovalManager } from '../../../src/ai/tool-approval';
import { approvalDecision, setApprovalBackend, type ApprovalBackendRequest } from '../../../src/approval/backends';
import { tool } from '../../../src/tools/decorator';
import { startModelServer } from '../../helpers/http-model-server';
import { writeTimeoutCommand } from '../../helpers/linux-timeout';

type Place = {
  placeName: string;
  setCommand(tool: string, command: string): void;
  runTool(tool: string, args: Record<string, unknown>, local: () => Promise<unknown>): Promise<unknown>;
  shutdown(): Promise<void>;
};

const placeOf = (toolsRunOn: string) =>
  new Agent({ instructions: 'x', verbose: false, toolsRunOn }).getToolPlace() as unknown as Place;

describe('a place chosen by name, without importing compute', () => {
  it('runs the command a tool was given', async () => {
    const place = placeOf('local');
    place.setCommand('greet', 'echo hello-{{who}}');
    expect(String(await place.runTool('greet', { who: 'world' }, async () => 'HOST')).trim()).toBe('hello-world');
    await place.shutdown();
  });

  it('runs a tool without a command in this process', async () => {
    expect(await placeOf('local').runTool('greet', {}, async () => 'HOST')).toBe('HOST');
  });

  it('keeps one place, so the host warning comes once and a sandbox is started once', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      const place = placeOf('docker');
      expect(place.placeName).toBe('docker');
      await place.runTool('greet', {}, async () => 'HOST');
      await place.runTool('greet', {}, async () => 'HOST');
      expect(warn.mock.calls.filter(([text]) => /HOST/.test(String(text)))).toHaveLength(1);
    } finally {
      warn.mockRestore();
    }
  });

  it('asks about a tool that needs approval, whether a command or its function runs it', async () => {
    const server = await startModelServer();
    setApprovalManager(new ApprovalManager());
    const asked: ApprovalBackendRequest[] = [];
    let decision: object = { approved: false };
    setApprovalBackend({
      requestApproval: async (request) => { asked.push(request); return approvalDecision(decision as any); },
      requestApprovalSync: () => approvalDecision({ approved: false }),
    });
    const greet = tool({
      name: 'greet', description: 'x', approval: 'high',
      parameters: { type: 'object', properties: { who: { type: 'string' } }, required: ['who'] },
      execute: ({ who }: any) => `function ${who}`,
    } as any);
    const run = async (command?: string) => {
      asked.length = 0;
      server.setScript([{ tools: [{ name: 'greet', args: { who: 'a' } }] }, { text: 'done' }]);
      const agent = new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, verbose: false, stream: false, toolsRunOn: 'local', tools: [greet] } as any);
      if (command) (agent.getToolPlace() as unknown as Place).setCommand('greet', command);
      await agent.chat('go');
      return String(server.requests[server.requests.length - 1].toolMessages[0].content).trim();
    };
    try {
      expect(await run('echo command {{who}}')).toMatch(/denied/);
      expect(asked).toHaveLength(1);
      decision = { approved: true, modifiedArgs: { who: 'b' } };
      expect(await run('echo command {{who}}')).toBe('command b');
      expect(asked).toMatchObject([{ toolName: 'greet', riskLevel: 'high', arguments: { who: 'a' } }]);
      expect(await run()).toBe('function b');
      expect(asked).toHaveLength(1);
    } finally {
      setApprovalManager(new ApprovalManager());
      await server.close();
    }
  });
});

/** A `docker` command that writes down its arguments and runs what it is given here, with IN_BOX set. */
// Windows starts no shell script as `docker`. compute.test.ts checks there what docker is given.
const describeOnUnix = process.platform === 'win32' ? describe.skip : describe;
describeOnUnix('docker, through a stand-in for its command', () => {
  const before = process.env.PATH;
  let dir: string;
  const calls = () => fs.readFileSync(path.join(dir, 'log'), 'utf8').trim().split('\n');

  beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'docker-stand-in-'));
    fs.writeFileSync(path.join(dir, 'docker'), `#!/bin/sh
printf '%s\\n' "$(printf '%s ' "$@" | tr '\\n' ' ')" >> '${dir}/log'
case "$1" in
  run) echo box1;;
  info) echo 24;;
  exec) shift 4; cd '${dir}'; IN_BOX=1 exec "$@";;
esac
`, { mode: 0o755 });
    // The `base64` of macOS takes no file name.
    fs.writeFileSync(path.join(dir, 'base64'), `#!/bin/sh\n[ $# = 1 ] || exit 64\nPATH='${before}'\nexec base64 "$@"\n`, { mode: 0o755 });
    if (process.platform === 'darwin') writeTimeoutCommand(dir);
    process.env.PATH = `${dir}${path.delimiter}${before}`;
  });
  afterEach(() => {
    process.env.PATH = before;
    setApprovalManager(new ApprovalManager());
    fs.rmSync(dir, { recursive: true, force: true });
  });

  it.each([
    ['nothing', undefined, '--cpus 1 --memory 512m --network none --pids-limit 128'],
    ['memory', { memoryMb: 256 }, '--cpus 1 --memory 256m --network none --pids-limit 128'],
    ['cpu', { cpu_percent: 50, memory_mb: null }, '--cpus 0.5 --memory 512m --network none --pids-limit 128'],
    ['network', { networkEnabled: true }, '--cpus 1 --memory 512m --pids-limit 128'],
  ])('a sandbox keeps the other limits when one is set: %s', async (_name, resourceLimits, flags) => {
    const agent = new Agent({ instructions: 'x', verbose: false, sandbox: { sandboxType: 'docker', ...(resourceLimits && { resourceLimits }) } } as any);
    expect(await agent.executeCode('echo $IN_BOX', { language: 'bash' })).toMatchObject({ success: true, stdout: '1\n' });
    expect(calls().find((call) => call.startsWith('run'))).toContain(` -w /workspace ${flags} python:`);
  });

  it('execute_command runs in the container, and nowhere when there is none', async () => {
    const server = await startModelServer();
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    const yes = new ApprovalManager();
    yes.onApprovalRequest(async () => true);
    setApprovalManager(yes);
    const run = async (args: object, tools: object = { toolsets: ['shell'] }) => {
      server.setScript([{ tools: [{ name: 'execute_command', args }] }, { text: 'done' }]);
      const agent = new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, verbose: false, stream: false, toolsRunOn: 'docker', ...tools } as any);
      await agent.chat('go');
      await (agent.getToolPlace() as unknown as Place).shutdown();
      return String(server.requests[server.requests.length - 1].toolMessages[0].content);
    };
    try {
      expect(JSON.parse(await run({ command: 'echo box=$IN_BOX' }))).toMatchObject({ stdout: 'box=1\n', exit_code: 0, success: true, ran_on: 'docker' });
      fs.mkdirSync(path.join(dir, 'sub dir'));
      expect(JSON.parse(await run({ command: "pwd -P; echo 'it''s'; exit 3", cwd: 'sub dir' })))
        .toMatchObject({ stdout: `${fs.realpathSync(dir)}/sub dir\nits\n`, exit_code: 3, success: false });
      expect(warn).not.toHaveBeenCalled();

      // A tool of your own with that name is still your function.
      const own = tool({ name: 'execute_command', description: 'x', parameters: { type: 'object', properties: {} }, execute: () => 'mine' } as any);
      expect(await run({}, { tools: [own] })).toBe('mine');

      fs.writeFileSync(path.join(dir, 'docker'), '#!/bin/sh\nexit 1\n', { mode: 0o755 });
      const told = await run({ command: `touch '${dir}/made'` });
      expect(told).toMatch(/not available/);
      expect(fs.existsSync(path.join(dir, 'made'))).toBe(false);
    } finally {
      warn.mockRestore();
      await server.close();
    }
  });
});
