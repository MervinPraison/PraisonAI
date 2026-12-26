import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { CommandValidator, SandboxExecutor } from '../../../src/cli/features/sandbox-executor';

const SHOW_WORDS = "process.stdout.write(process.argv.slice(2).map((word) => '[' + word + ']').join(''))";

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
    // Node on both sides, as the shell of Windows has process numbers of its own.
    fs.writeFileSync(path.join(dir, 'wait.js'), `
      const { pid } = require('child_process').spawn(process.execPath, ['-e', 'setTimeout(() => {}, 20000)'], { stdio: 'inherit' });
      require('fs').writeFileSync(process.argv[2], String(pid));
      console.log('started');`);
    const result = await new SandboxExecutor({ mode, cwd: dir, timeout: 1500 }).execute(`node wait.js pid-${mode}`);
    expect(result).toMatchObject({ success: false, exitCode: 124, stdout: 'started\n', stderr: expect.stringContaining('1500 ms') });
    expect(result.duration).toBeLessThan(6000);
    const child = Number(fs.readFileSync(path.join(dir, `pid-${mode}`), 'utf8'));
    expect(child).toBeGreaterThan(0);
    let alive = true;
    for (let i = 0; i < 100 && alive; i++) {
      await new Promise((resolve) => setTimeout(resolve, 10));
      try { process.kill(child, 0); } catch { alive = false; }
      // On Linux a process that has ended may stay listed until it is collected.
      if (alive && process.platform === 'linux') {
        try { alive = !/^\d+ \(.*\) Z/.test(fs.readFileSync(`/proc/${child}/stat`, 'utf8')); } catch { alive = false; }
      }
    }
    expect(alive).toBe(false);
  });

  it('runs without a shell in strict mode, and with one by default', async () => {
    fs.writeFileSync(path.join(dir, 'a.txt'), 'x');
    fs.writeFileSync(path.join(dir, 'words.js'), SHOW_WORDS);
    // Not `echo`: the one of Git for Windows fills in the names itself.
    expect(await new SandboxExecutor({ cwd: dir, mode: 'strict' }).execute('node words.js *.txt')).toMatchObject({ success: true, stdout: '[*.txt]' });
    const plain = new SandboxExecutor({ cwd: dir });
    expect(plain.getMode()).toBe('basic');
    expect((await plain.execute('node words.js *.txt')).stdout).toBe('[a.txt]');
  });

  it.each([
    ['node words.js --name="a b" x"y z"w', '[--name=a b][xy zw]'],
    ['node words.js "it\'s" \'say "hi"\' ""', '[it\'s][say "hi"][]'],
    ['node words.js a\\ b "say \\"hi\\""', '[a b][say "hi"]'],
  ])('splits words as a shell does: %s', async (command, expected) => {
    fs.writeFileSync(path.join(dir, 'words.js'), SHOW_WORDS);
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
    // The `env` of Git for Windows writes the folders its own way: /c/Windows.
    if (process.platform === 'win32') expect(stdout).toMatch(/^PATH=./im);
    else expect(stdout).toContain(`PATH=${saved.PATH}`);
  });

  it('ends at the time limit, with everything the command started', async () => {
    fs.writeFileSync(path.join(dir, 's.sh'), '(sleep 2; echo late > late.txt) &\nwait\n');
    const started = Date.now();
    const result = await new SandboxExecutor({ cwd: dir, timeout: 300 }).execute('sh s.sh');
    expect(result).toMatchObject({ success: false, exitCode: 124, stderr: 'The command was stopped after 300 ms' });
    expect(Date.now() - started).toBeLessThan(1800);
    await new Promise((done) => setTimeout(done, 2200));
    expect(fs.existsSync(path.join(dir, 'late.txt'))).toBe(false);
  });
});
