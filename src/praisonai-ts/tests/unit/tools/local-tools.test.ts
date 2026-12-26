/** File, coding, shell and Python tools, on real files and real processes. */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { ApprovalManager, getApprovalManager, setApprovalManager } from '../../../src/ai/tool-approval';
import { loadTools } from '../../../src/agent/features/toolsets';
import { splitCommand } from '../../../src/tools/local/shell';
import { globMatcher } from '../../../src/tools/local/walk';

let root: string;
let outside: string;
let tools: Record<string, any>;
let asked: string[];
let previous: ApprovalManager;
const write = (name: string, text: string | Buffer) => {
  fs.mkdirSync(path.dirname(path.join(root, name)), { recursive: true });
  fs.writeFileSync(path.join(root, name), text);
};
const read = (name: string) => fs.readFileSync(path.join(root, name), 'utf8');
const NAMES = ['files', 'coding', 'system', 'code'];

beforeEach(async () => {
  root = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'local-tools-')));
  outside = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'local-tools-outside-')));
  process.env.PRAISONAI_HOME = path.join(root, '.home');
  asked = [];
  previous = getApprovalManager();
  const manager = new ApprovalManager();
  manager.onApprovalRequest(async (request) => {
    asked.push(request.toolName);
    return true;
  });
  setApprovalManager(manager);
  tools = await loadTools(NAMES, { root });
});
afterEach(() => {
  setApprovalManager(previous);
  delete process.env.PRAISONAI_HOME;
  for (const dir of [root, outside]) fs.rmSync(dir, { recursive: true, force: true });
});

describe('file tools', () => {
  it('writes, reads with line numbers and in parts, lists, copies, moves and deletes', async () => {
    expect(await tools.write_file.execute({ filepath: 'notes/a.txt', content: 'one\ntwo\nthree\n' })).toBe(true);
    expect(await tools.read_file.execute({ filepath: 'notes/a.txt' })).toBe('1\tone\n2\ttwo\n3\tthree');
    expect(await tools.read_file.execute({ filepath: 'notes/a.txt', offset: 2, limit: 1 }))
      .toBe('2\ttwo\n[Lines 2 to 2 of 3. Read on with offset=3.]');
    expect(await tools.read_file.execute({ filepath: 'notes/a.txt', line_numbers: false })).toBe('one\ntwo\nthree');
    await tools.copy_file.execute({ src: 'notes/a.txt', dst: 'b/copy.txt' });
    await tools.move_file.execute({ src: 'notes/a.txt', dst: 'b' });
    expect((await tools.list_files.execute({ directory: 'b' })).map((file: any) => file.path).sort()).toEqual(['b/a.txt', 'b/copy.txt']);
    expect(await tools.get_file_info.execute({ filepath: 'b/a.txt' })).toMatchObject({ name: 'a.txt', type: 'file', size: 14, extension: '.txt' });
    await tools.delete_file.execute({ filepath: 'b/a.txt' });
    expect(fs.existsSync(path.join(root, 'b/a.txt'))).toBe(false);
    expect(asked).toEqual(['write_file', 'copy_file', 'move_file', 'delete_file']);
  });

  it('reads a file of keys only after a person approved that call', async () => {
    write('.env', 'TOKEN=abc');
    write('.env.example', 'TOKEN=');
    write('tls/server.pem', 'KEY');
    fs.symlinkSync('.env', path.join(root, 'notes.txt'));
    expect(await tools.read_file.execute({ filepath: '.env.example' })).toBe('1\tTOKEN=');
    expect(asked).toEqual([]);
    for (const filepath of ['.env', 'notes.txt', 'tls/server.pem']) expect(await tools.read_file.execute({ filepath })).toMatch(/abc|KEY/);
    expect(await tools.grep.execute({ pattern: 'TOKEN', path: '.env' })).toBe('.env:1: TOKEN=abc');
    expect(asked).toEqual(['read_file', 'read_file', 'read_file', 'grep']);
    // An approval that was asked about notes.txt does not cover what it links to.
    await tools.read_file.execute({ filepath: '.env' }, { approved: true });
    expect(asked).toHaveLength(4);
    await tools.read_file.execute({ filepath: 'notes.txt' }, { approved: true });
    expect(asked).toHaveLength(5);

    const no = new ApprovalManager();
    no.onApprovalRequest(async () => false);
    setApprovalManager(no);
    for (const filepath of ['.env', 'notes.txt', 'tls/server.pem']) {
      await expect(tools.read_file.execute({ filepath })).rejects.toThrow(/denied.*can hold keys or passwords/);
    }
    await expect(tools.grep.execute({ pattern: 'TOKEN', path: 'notes.txt' })).rejects.toThrow(/\.env can hold keys/);
    await expect(tools.read_file.execute({ filepath: '.env.local' })).rejects.toThrow(/not found/);
    // A search of the folder goes on without them, and says so.
    expect(await tools.grep.execute({ pattern: 'TOKEN|KEY' })).toBe(
      '.env.example:1: TOKEN=\n[Not searched, because they can hold keys or passwords: .env, tls/server.pem. To ask for one, give it as path.]');
  });

  it('stays inside the working folder, also through links', async () => {
    fs.writeFileSync(path.join(outside, 'secret.txt'), 'secret');
    fs.symlinkSync(outside, path.join(root, 'link'));
    fs.symlinkSync(path.join(outside, 'new.txt'), path.join(root, 'dangling'));
    write('ok.txt', 'ok');
    for (const filepath of ['../x', '/etc/passwd', '~/x', path.join(outside, 'secret.txt'), 'link/secret.txt', 'a/../../x', 'dangling', '', 'a\0b']) {
      await expect(tools.read_file.execute({ filepath })).rejects.toThrow(/outside|Invalid|broken link/);
      await expect(tools.write_file.execute({ filepath, content: 'x' })).rejects.toThrow(/outside|Invalid|broken link/);
    }
    await expect(tools.copy_file.execute({ src: 'ok.txt', dst: 'link/ok.txt' })).rejects.toThrow(/outside/);
    await expect(tools.apply_patch.execute({ patch: '*** Add File: link/x.txt\nhi' })).rejects.toThrow(/outside/);
    await expect(tools.execute_command.execute({ command: 'ls', cwd: '..' })).rejects.toThrow(/outside/);
    expect(await tools.grep.execute({ pattern: 'secret' })).toBe('No matches found.');
    expect(fs.readdirSync(outside)).toEqual(['secret.txt']);
    // Absolute paths inside are fine.
    expect(await tools.read_file.execute({ filepath: path.join(root, 'ok.txt') })).toBe('1\tok');
  });

  it('deletes and moves a link itself, never the file it points at', async () => {
    write('real.txt', 'keep');
    write('other.txt', 'other');
    fs.writeFileSync(path.join(outside, 'far.txt'), 'far');
    const link = (target: string, name: string) => fs.symlinkSync(target, path.join(root, name));
    link('real.txt', 'one');
    link(path.join(outside, 'far.txt'), 'two');
    link('gone.txt', 'three');
    link(outside, 'four');
    for (const filepath of ['one', 'two', 'three', 'four']) await tools.delete_file.execute({ filepath });
    expect(fs.readdirSync(root).sort()).toEqual(['other.txt', 'real.txt']);

    link('real.txt', 'one');
    await tools.move_file.execute({ src: 'one', dst: 'moved' });
    expect(fs.readlinkSync(path.join(root, 'moved'))).toBe('real.txt');
    await expect(tools.move_file.execute({ src: 'moved', dst: 'real.txt' })).rejects.toThrow(/same file/);
    await tools.move_file.execute({ src: 'other.txt', dst: 'moved' }); // replaces the link
    expect([read('moved'), read('real.txt')]).toEqual(['other', 'keep']);

    link('real.txt', 'one');
    await tools.copy_file.execute({ src: 'one', dst: 'copy.txt' });
    expect(fs.lstatSync(path.join(root, 'copy.txt')).isFile()).toBe(true);

    // The folder of the link must be inside, and a link does not lead a file out.
    fs.symlinkSync('far.txt', path.join(outside, 'link'));
    link(outside, 'four');
    link(path.join(outside, 'far.txt'), 'two');
    await expect(tools.delete_file.execute({ filepath: 'four/link' })).rejects.toThrow(/outside/);
    await expect(tools.move_file.execute({ src: 'real.txt', dst: 'four' })).rejects.toThrow(/outside/);
    await expect(tools.copy_file.execute({ src: 'two', dst: 'x' })).rejects.toThrow(/outside/);
    await expect(tools.copy_file.execute({ src: 'real.txt', dst: 'two' })).rejects.toThrow(/outside/);
    expect([fs.readdirSync(outside).sort(), read('real.txt')]).toEqual([['far.txt', 'link'], 'keep']);
  });

  it('does not overwrite a file that changed after it was read, unless forced', async () => {
    write('a.txt', 'one');
    await tools.read_file.execute({ filepath: 'a.txt' });
    write('a.txt', 'changed by a person');
    await expect(tools.write_file.execute({ filepath: 'a.txt', content: 'x' })).rejects.toThrow(/changed since it was read/);
    await expect(tools.edit_file.execute({ filepath: 'a.txt', old_string: 'changed', new_string: 'x' })).rejects.toThrow(/changed since/);
    await expect(tools.delete_file.execute({ filepath: 'a.txt' })).rejects.toThrow(/changed since/);
    await tools.write_file.execute({ filepath: 'a.txt', content: 'x', force: true });
    expect(read('a.txt')).toBe('x');
  });

  it('says what is wrong with a file it cannot read', async () => {
    write('picture.png', Buffer.from([0x89, 0x50, 0, 1]));
    write('report.md', 'x');
    await expect(tools.read_file.execute({ filepath: 'picture.png' })).rejects.toThrow(/not a UTF-8 text file/);
    await expect(tools.read_file.execute({ filepath: 'report.txt' })).rejects.toThrow('Did you mean report.md?');
    await expect(tools.read_file.execute({ filepath: '.' })).rejects.toThrow(/is a folder/);
  });
});

describe('coding tools', () => {
  it('edit_file replaces one place, and refuses an unclear one', async () => {
    write('a.ts', '\uFEFFfunction a() {\r\n  return 1;\r\n}\r\nfunction b() {\r\n  return 1;\r\n}\r\n');
    await expect(tools.edit_file.execute({ filepath: 'a.ts', old_string: 'return 1;', new_string: 'x' })).rejects.toThrow(/2 times/);
    await expect(tools.edit_file.execute({ filepath: 'a.ts', old_string: 'return 3;', new_string: 'x' })).rejects.toThrow(/not found/);
    // Spaces that differ are accepted; `$&` is text; BOM and line ends stay.
    const report = await tools.edit_file.execute({ filepath: 'a.ts', old_string: 'function b() {\nreturn 1;\n', new_string: 'function b() {\n  return "$&";\n' });
    expect(report).toContain('+  return "$&";');
    expect(read('a.ts')).toBe('\uFEFFfunction a() {\r\n  return 1;\r\n}\r\nfunction b() {\r\n  return "$&";\r\n}\r\n');
    await tools.edit_file.execute({ filepath: 'a.ts', old_string: 'function', new_string: 'const', replace_all: true });
    expect(read('a.ts').match(/const/g)).toHaveLength(2);
  });

  it('apply_patch does everything or nothing', async () => {
    write('old.txt', 'a\nb\nc\n');
    write('gone.txt', 'x');
    write('move.txt', 'title\nbody\n');
    await tools.apply_patch.execute({ patch: `*** Begin Patch
*** Add File: new/file.txt
hello
world
*** Update File: old.txt
@@
b
===
B
B2

@@
c
===
*** Move File: move.txt -> moved/to.txt
@@
title
===
TITLE
*** Delete File: gone.txt
*** End Patch` });
    expect([read('new/file.txt'), read('old.txt'), read('moved/to.txt')]).toEqual(['hello\nworld\n', 'a\nB\nB2\n', 'TITLE\nbody\n']);
    expect([fs.existsSync(path.join(root, 'gone.txt')), fs.existsSync(path.join(root, 'move.txt'))]).toEqual([false, false]);

    await expect(tools.apply_patch.execute({ patch: '*** Add File: other.txt\nx\n*** Update File: old.txt\n@@\nnot there\n===\ny' })).rejects.toThrow(/not found/);
    expect(fs.existsSync(path.join(root, 'other.txt'))).toBe(false);
    await expect(tools.apply_patch.execute({ patch: '*** Update File: old.txt\n@@\n-a\n+b' })).rejects.toThrow(/"==="/);
    // The second file cannot be written: the first is put back.
    write('blocker', 'a file, not a folder');
    await expect(tools.apply_patch.execute({ patch: '*** Update File: old.txt\n@@\na\n===\nA\n*** Add File: blocker2/x\nx\n*** Add File: blocker2/x/y\nx' })).rejects.toThrow(/No file was changed/);
    expect(read('old.txt')).toBe('a\nB\nB2\n');
  });

  it('grep and glob search like ripgrep: ignored files left out, results limited', async () => {
    write('.gitignore', '*.log\n/out/\n');
    write('src/a.ts', 'const Alpha = 1;\nconst beta = 2;\n');
    write('src/deep/b.py', 'alpha = 1\n');
    for (const name of ['node_modules/x/index.js', 'debug.log', 'out/a.ts']) write(name, 'alpha');
    expect(await tools.grep.execute({ pattern: 'alpha', case_insensitive: true })).toBe('src/a.ts:1: const Alpha = 1;\nsrc/deep/b.py:1: alpha = 1');
    expect(await tools.grep.execute({ pattern: '(?i)ALPHA', glob: '*.py' })).toBe('src/deep/b.py:1: alpha = 1');
    expect(await tools.grep.execute({ pattern: 'const', max_results: 1 })).toMatch(/^src\/a\.ts:1: .*\n\[Only the first 1/);
    await expect(tools.grep.execute({ pattern: '(' })).rejects.toThrow(/Invalid pattern/);
    expect(await tools.glob.execute({ pattern: '**/*.{ts,py}' })).toContain('src/deep/b.py');
    expect((await tools.glob.execute({ pattern: '**/*' })).split('\n').sort()).toEqual(['.gitignore', 'src/a.ts', 'src/deep/b.py']);
    await expect(tools.glob.execute({ pattern: '../*' })).rejects.toThrow(/Invalid file pattern/);
    const matches = globMatcher('src/**/test_[a-c]?.py');
    expect(['src/test_a1.py', 'src/x/y/test_c1.py', 'src/test_d1.py', 'test_a1.py'].map(matches)).toEqual([true, true, false, false]);
  });

  it('does not read a very large file to search it', async () => {
    write('huge.txt', 'alpha');
    fs.truncateSync(path.join(root, 'huge.txt'), 6 * 1024 * 1024);
    const readFile = jest.spyOn(fs.promises, 'readFile');
    expect(await tools.grep.execute({ pattern: 'alpha' })).toBe('No matches found.\n[1 very large files were not searched.]');
    expect(readFile.mock.calls.filter(([file]) => /huge/.test(String(file)))).toEqual([]);
    readFile.mockRestore();
  });

  it('stops a pattern that would never end', async () => {
    write('a.txt', `${'a'.repeat(60)}!`);
    await expect(tools.grep.execute({ pattern: '^(a+)+$' })).rejects.toThrow(/takes too long/);
  });

  it('keeps a to-do list, with one task in progress', async () => {
    await Promise.all(['one', 'two', 'three'].map((task) => tools.todo_add.execute({ task })));
    await tools.todo_update.execute({ todo_id: 1, status: 'in_progress' });
    await tools.todo_update.execute({ todo_id: 2, status: 'in_progress' });
    const { todos } = await tools.todo_list.execute({});
    expect(todos.map((todo: any) => [todo.id, todo.status])).toEqual([[1, 'pending'], [2, 'in_progress'], [3, 'pending']]);
    await expect(tools.todo_update.execute({ todo_id: 9 })).rejects.toThrow(/No task/);
  });
});

describe('shell tools', () => {
  it('runs a command in the folder, without the keys of this process', async () => {
    write('sub/a.txt', 'x');
    process.env.TEST_SECRET_KEY = 'sk-secret';
    try {
      const script = 'console.log(process.cwd(), process.env.TEST_SECRET_KEY, process.argv[1])';
      const result = await tools.execute_command.execute({ command: `node -e "${script}" 'a > b'`, cwd: 'sub' });
      expect(result).toMatchObject({ exit_code: 0, success: true, stdout: `${path.join(root, 'sub')} undefined a > b\n` });
      const home = process.platform === 'win32' ? 'USERPROFILE' : 'HOME';
      const filled = `node -p "process.argv.slice(1).join()" [$TEST_SECRET_KEY] $${home}`;
      expect((await tools.execute_command.execute({ command: filled })).stdout).toBe(`[],${process.env[home]}\n`);
    } finally {
      delete process.env.TEST_SECRET_KEY;
    }
    expect(await tools.execute_command.execute({ command: 'node -e "process.exit(3)"' })).toMatchObject({ exit_code: 3, success: false });
    expect(asked).toEqual(['execute_command', 'execute_command', 'execute_command']);
  });

  it('refuses shell syntax instead of passing it on as text', () => {
    for (const command of ['ls | wc', 'a && b', 'a; b', 'a > b', 'echo "$(id)"', 'echo `id`', 'a\nb', 'a & b']) {
      expect(() => splitCommand(command, {})).toThrow(/without a shell/);
    }
    // On Windows a backslash separates folders.
    expect(splitCommand(`git commit -m "a > b" 'x;y' \${N}z "" a\\ b`, { N: 'n 1' })).toEqual(['git', 'commit', '-m', 'a > b', 'x;y', 'n 1z', '', ...(process.platform === 'win32' ? ['a\\', 'b'] : ['a b'])]);
  });

  it('stops a command, and what it started, after the timeout or when the run is cancelled', async () => {
    const started = Date.now();
    const nested = `node -e "require('child_process').spawn('sleep', ['31.7'], { stdio: 'inherit' }); setTimeout(() => {}, 30000)"`;
    expect(await tools.execute_command.execute({ command: nested, timeout: 0.4 })).toMatchObject({ success: false, error: 'Stopped after 0.4 seconds' });
    const { stdout } = await tools.execute_command.execute({ command: 'ps -A -o args' });
    expect(stdout).not.toContain('sleep 31.7');
    const cancel = new AbortController();
    setTimeout(() => cancel.abort(), 50);
    expect((await tools.execute_command.execute({ command: 'sleep 20' }, { signal: cancel.signal })).error).toMatch(/cancelled/);
    expect(Date.now() - started).toBeLessThan(8000);
  });

  it('keeps the start and end of a long output', async () => {
    const { stdout } = await tools.execute_command.execute({ command: `node -e "console.log('S' + 'x'.repeat(500000) + 'E')"`, max_output_size: 1000 });
    expect(stdout.length).toBeLessThan(1100);
    expect(stdout).toMatch(/^Sx+\n\.\.\. \[\d+ characters left out\] \.\.\.\nx+E\n$/);
  });

  it('lists processes, describes the computer, and does not kill itself', async () => {
    expect((await tools.list_processes.execute({})).some((one: any) => one.pid === process.pid || /node/.test(one.name))).toBe(true);
    expect(await tools.get_system_info.execute({})).toMatchObject({ platform: process.platform, memory: { total: os.totalmem() } });
    for (const pid of [0, -1, 1, process.pid]) await expect(tools.kill_process.execute({ pid })).rejects.toThrow();
  });
});

describe('Python tools', () => {
  it('returns the last value and the output', async () => {
    expect(await tools.execute_code.execute({ code: 'def f(n):\n    return n * 2\nprint("hi")\nf(21)' }))
      .toEqual({ result: '42', stdout: 'hi\n', stderr: '', success: true });
    expect(await tools.execute_code.execute({ code: '1/0' })).toMatchObject({ success: false, stderr: 'ZeroDivisionError: division by zero' });
    expect(await tools.execute_code.execute({ code: 'while True: pass', timeout: 0.5 })).toMatchObject({ success: false, stderr: 'Stopped after 0.5 seconds' });
  });

  it('refuses imports, files and ways around that', async () => {
    for (const code of [
      'import os', 'open("/etc/passwd")', '().__class__', 'getattr((), "__cl" + "ass__")', 'eval("1")', 'f = open\nf("x")',
      'f = "{0}".format', '__builtins__', 'print.__self__', '(x for x in ()).gi_frame',
      'class A: pass\nmatch 1:\n    case A(__class__=c): pass',
    ]) {
      expect(await tools.execute_code.execute({ code })).toMatchObject({ success: false });
    }
  });

  it('analyses code, and names a formatter that is not installed', async () => {
    expect(await tools.analyze_code.execute({ code: 'import os\nclass A(B):\n    def m(self, x):\n        if x: pass\ny = 1' })).toMatchObject({
      imports: ['os'], functions: [{ name: 'm', args: ['self', 'x'] }], classes: [{ name: 'A', bases: ['B'] }], variables: ['y'],
      complexity: { lines: 5, functions: 1, classes: 1, branches: 1 },
    });
    const formatted = await tools.format_code.execute({ code: 'x=1' }).catch((error: Error) => error.message);
    expect(formatted).toMatch(/^x = 1\n$|pip install black/);
  });
});

describe('approval', () => {
  it('nothing that changes or runs something happens without a yes', async () => {
    const manager = new ApprovalManager();
    manager.onApprovalRequest(async () => false);
    setApprovalManager(manager);
    write('a.txt', 'a');
    const calls: Array<[string, object]> = [
      ['write_file', { filepath: 'b.txt', content: '' }], ['copy_file', { src: 'a.txt', dst: 'b.txt' }], ['move_file', { src: 'a.txt', dst: 'b.txt' }],
      ['delete_file', { filepath: 'a.txt' }], ['edit_file', { filepath: 'a.txt', old_string: 'a', new_string: 'b' }],
      ['apply_patch', { patch: '*** Delete File: a.txt' }], ['execute_command', { command: 'touch b.txt' }],
      ['kill_process', { pid: 999999 }], ['execute_code', { code: '1' }], ['todo_add', { task: 'x' }],
    ];
    for (const [name, args] of calls) await expect(tools[name].execute(args)).rejects.toThrow(/denied|not approved|approval/i);
    expect(fs.readdirSync(root)).toEqual(['a.txt']);
    expect(read('a.txt')).toBe('a');
  });
});
