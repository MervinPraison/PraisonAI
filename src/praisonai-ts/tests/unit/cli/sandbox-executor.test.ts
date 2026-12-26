import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { sleep, until } from '../../helpers/wait';
import { CommandValidator, SandboxExecutor } from '../../../src/cli/features/sandbox-executor';

describe('sandbox command filter', () => {
  const saved = { ...process.env };
  let dir: string;
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'sbx-')); });
  afterAll(() => fs.rmSync(dir, { recursive: true, force: true }));
  beforeEach(() => { process.env.HOME = '/home/someone'; });
  afterEach(() => { process.env = { ...saved }; });

  it.each([
    'echo ok\necho more',
    'echo ok\recho more',
    'cat $HOME/notes',
    'cat ~/.ssh/config',
    'cat "~/.ssh/config"',
    'cat /etc//passwd',
    'cat /etc/./passwd',
    'cat /etc/x/../passwd',
    'cat ../../../../../../../../../../etc/passwd',
    'cat /etc/pa\\sswd',
    'grep --file=/etc//passwd x',
  ])('refuses %j', (command) => {
    expect(new CommandValidator({ cwd: dir }).validate(command).valid).toBe(false);
  });

  it.each([
    'cat "/data/My Files/a"',
    'cat "/data//My Files/a"',
    'cat /data/My\\ Files/a',
    'cat "x y/../../../data/My Files/a"',
    'tool --file="/data//My Files/a"',
    'dd if="/data//My Files/a"',
  ])('refuses a listed path that has a space in it: %j', (command) => {
    const validator = new CommandValidator({ cwd: '/srv/app', blockedPaths: ['/data/My Files'] });
    expect(validator.validate(command).valid).toBe(false);
    expect(validator.validate(command.replace('My', 'Your')).valid).toBe(true);
  });

  it.each(['drop --all db', 'DROP --all db', 'drop  --all   db', '"drop" --all db', "d'ro'p --all db", 'd\\rop --all db', 'drop "--all" db'])(
    'refuses a listed command however it is quoted: %j',
    (command) => {
      const validator = new CommandValidator({ cwd: '/srv/app', blockedCommands: ['drop --all'] });
      expect(validator.validate(command)).toEqual({ valid: false, reason: 'Blocked command pattern: drop --all' });
      expect(validator.validate(command.replace('all', 'one')).valid).toBe(true);
    },
  );

  it.each(['ls -la', 'ls -la ./src', 'git log --oneline', 'cat ~/notes.txt', 'cat ../other/file.txt', 'echo "a b"', 'ls *.ts'])(
    'allows %j',
    (command) => {
      expect(new CommandValidator({ cwd: '/home/someone/project' }).validate(command)).toEqual({ valid: true });
    },
  );

  it('keeps relative paths usable when the working folder is below a listed one', () => {
    expect(new CommandValidator({ cwd: '/root/project' }).validate('cat ./src/a.ts').valid).toBe(true);
    expect(new CommandValidator({ cwd: '/root/project' }).validate('cat /root/x').valid).toBe(false);
    expect(new CommandValidator({ cwd: '/root/project' }).validate('cat /ro"ot"/x').valid).toBe(false);
  });

  it.each(['basic', 'strict'] as const)('stops a command, and what it started, at the time limit in %s mode', async (mode) => {
    const pidFile = path.join(dir, `pid-${mode}`);
    const script = path.join(dir, 'wait.sh');
    fs.writeFileSync(script, 'echo started\nsleep 60 &\necho $! > "$1"\nwait\n');
    const result = await new SandboxExecutor({ mode, cwd: dir, timeout: 2000 }).execute(`sh ${script} ${pidFile}`);
    expect(result).toMatchObject({ success: false, exitCode: 124, stdout: 'started\n', stderr: expect.stringContaining('2000 ms') });
    expect(result.duration).toBeLessThan(20_000);
    const child = Number(fs.readFileSync(pidFile, 'utf8'));
    await until(() => {
      // A process that has ended stays listed until it is collected.
      try { process.kill(child, 0); return /^\d+ \(.*\) Z/.test(fs.readFileSync(`/proc/${child}/stat`, 'utf8')); } catch { return true; }
    }, 'the end of the command that the script started');
  });

  it('runs without a shell in strict mode, and with one by default', async () => {
    fs.writeFileSync(path.join(dir, 'a.txt'), 'x');
    expect(await new SandboxExecutor({ cwd: dir, mode: 'strict' }).execute('echo *.txt')).toMatchObject({ success: true, stdout: '*.txt\n' });
    const plain = new SandboxExecutor({ cwd: dir });
    expect(plain.getMode()).toBe('basic');
    expect((await plain.execute('echo *.txt')).stdout).toBe('a.txt\n');
  });

  it.each([
    ['printf "[%s]" --name="a b" x"y z"w', '[--name=a b][xy zw]'],
    ['printf "[%s]" "it\'s" \'say "hi"\' ""', '[it\'s][say "hi"][]'],
    ['printf "[%s]" a\\ b "say \\"hi\\""', '[a b][say "hi"]'],
  ])('splits words as a shell does: %s', async (command, expected) => {
    for (const mode of ['strict', 'basic'] as const) {
      expect((await new SandboxExecutor({ cwd: dir, mode }).execute(command)).stdout).toBe(expected);
    }
  });

  it.each(['strict', 'basic', 'network-isolated'] as const)('passes only basic host variables in %s mode', async (mode) => {
    process.env.MY_SERVICE_TOKEN = 'host-value';
    process.env.MY_SETTING = 'allowed-value';
    process.env.PRAISONAI_SHELL_ENV_ALLOWLIST = 'MY_SETTING';
    const { stdout, success } = await new SandboxExecutor({ cwd: dir, mode, env: { GIVEN: 'explicit' } }).execute('env');
    expect(success).toBe(true);
    expect(stdout).not.toContain('host-value');
    expect(stdout).toContain('allowed-value');
    expect(stdout).toContain('GIVEN=explicit');
    expect(stdout).toContain(`PATH=${saved.PATH}`);
  });

  it('ends at the time limit, with everything the command started', async () => {
    // What it starts writes a file once it may, which is after the limit. It gives up by itself after a minute.
    fs.writeFileSync(path.join(dir, 's.sh'), '(i=0; while [ $i -lt 1200 ]; do [ -e go ] && echo late > late.txt && exit; i=$((i+1)); sleep 0.05; done) &\nwait\n');
    const started = Date.now();
    const result = await new SandboxExecutor({ cwd: dir, timeout: 300 }).execute('sh s.sh');
    expect(Date.now() - started).toBeLessThan(20_000);
    expect(result).toMatchObject({ success: false, exitCode: 124, stderr: 'The command was stopped after 300 ms' });
    fs.writeFileSync(path.join(dir, 'go'), '');
    await sleep(500); // ten looks of a survivor
    expect(fs.existsSync(path.join(dir, 'late.txt'))).toBe(false);
  });
});
