/**
 * The file, coding and Python tools in the place of `toolsRunOn`. The place here is a real `sh` in a folder of its own,
 * so that a command that a container could not run fails here too.
 */
import { spawn, spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { Agent } from '../../../src/agent/simple';
import { loadTools } from '../../../src/agent/features/toolsets';
import { ApprovalManager, getApprovalManager, setApprovalManager } from '../../../src/ai/tool-approval';
import { ComputeToolPlace } from '../../../src/compute/tool-place';
import type { ComputeProvider } from '../../../src/compute/types';
import { mockModel, toolCall } from '../../../src/testing';

let base: string, host: string, there: string;
let tools: Record<string, any>;
let place: ComputeToolPlace;
let commands: string[];
let asked: string[];
let approve: boolean;
let previous: ApprovalManager;

const HOSTILE = `it's "quoted" $HOME \`id\` \\n \\\\ %s\n\ttabbed\n\n🎉 ünï\n!0 outside\nlast//\n`;

function shell(folder: () => string): ComputeProvider {
  const instance = { id: 'one', provider: 'box', status: 'running' as const, createdAt: 0 };
  return {
    name: 'box',
    isAvailable: async () => true,
    provision: async () => instance,
    shutdown: async () => undefined,
    listInstances: async () => [instance],
    getStatus: async () => instance,
    execute: (_id, command, config) => new Promise((resolve, reject) => {
      commands.push(command);
      const child = spawn('sh', ['-c', command], {
        cwd: folder(), env: { PATH: process.env.PATH, HOME: path.join(base, 'home') }, detached: true, stdio: ['ignore', 'pipe', 'pipe'],
      });
      const out: Buffer[] = [], err: Buffer[] = [];
      let timedOut = false;
      const timer = setTimeout(() => { timedOut = true; process.kill(-child.pid!, 'SIGKILL'); }, (config?.timeoutSeconds ?? 60) * 1000);
      child.stdout.on('data', (chunk) => out.push(chunk));
      child.stderr.on('data', (chunk) => err.push(chunk));
      child.on('error', reject);
      child.on('close', (exitCode) => {
        clearTimeout(timer);
        resolve({ stdout: Buffer.concat(out).toString(), stderr: Buffer.concat(err).toString(), exitCode, timedOut, durationMs: 1 });
      });
    }),
  };
}

const call = (name: string, args: Record<string, unknown>): Promise<any> =>
  place.runTool(name, args, async () => { throw new Error(`${name} ran on the host`); }, tools[name], { agentName: 'a' } as any);
const at = (name: string) => path.join(there, name);
const put = (folder: string, name: string, text: string | Buffer) => {
  fs.mkdirSync(path.dirname(path.join(folder, name)), { recursive: true });
  fs.writeFileSync(path.join(folder, name), text);
};
const text = (name: string) => fs.readFileSync(at(name), 'utf8');

beforeEach(async () => {
  base = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'on-place-')));
  [host, there] = ['host', 'the work folder'].map((name) => path.join(base, name));
  for (const dir of [host, there, path.join(base, 'home')]) fs.mkdirSync(dir);
  commands = [];
  asked = [];
  approve = true;
  previous = getApprovalManager();
  const manager = new ApprovalManager();
  manager.onApprovalRequest(async (request) => {
    asked.push(request.toolName);
    return approve;
  });
  setApprovalManager(manager);
  tools = await loadTools(['files', 'coding', 'system', 'code'], { root: host });
  place = new ComputeToolPlace(shell(() => there));
});
afterEach(() => {
  setApprovalManager(previous);
  fs.rmSync(base, { recursive: true, force: true });
});

describe('writing and reading', () => {
  it.each([
    ['quotes, line breaks and emoji', 'a.txt', HOSTILE],
    ['a name with spaces and quotes', `my dir/it's $(id) "x".txt`, HOSTILE],
    ['nothing', 'empty.txt', ''],
    ['no line break at the end', 'deep/er/file', 'x'],
    ['1 MB', 'big.txt', 'line 🎉\n'.repeat(100_000)],
  ])('%s', async (_what, name, content) => {
    expect(await call('write_file', { filepath: name, content })).toBe(true);
    expect(text(name)).toBe(content);
    expect(fs.readdirSync(host)).toEqual([]);
    expect(fs.readdirSync(path.dirname(at(name)))).toEqual([path.basename(name)]); // no temporary file is left
    put(host, name, content);
    expect(await call('read_file', { filepath: name, limit: 5 })).toBe(await tools.read_file.execute({ filepath: name, limit: 5 }));
  });

  it('is what the commands of the agent see', async () => {
    await call('write_file', { filepath: 'data.txt', content: 'from the file tool\n' });
    expect(JSON.stringify(await call('execute_command', { command: 'cat data.txt' }))).toContain('from the file tool');
  });

  it('reads a file that is larger than what one command may print', async () => {
    const content = 'x'.repeat(99).concat('\n').repeat(70_000);
    put(there, 'large.txt', content);
    expect(await call('read_file', { filepath: 'large.txt', offset: 69_999, line_numbers: false })).toBe(`${'x'.repeat(99)}\n${'x'.repeat(99)}`);
  });

  it('names a similar file, and refuses a folder, bytes and a path outside', async () => {
    put(there, 'src/Main.ts', 'x');
    put(there, 'bytes', Buffer.from([0, 1, 2, 255]));
    // Another ending, not another case: a Mac's disk finds main.ts as Main.ts.
    await expect(call('read_file', { filepath: 'src/Main.js' })).rejects.toThrow('File not found: src/Main.js. Did you mean src/Main.ts?');
    await expect(call('read_file', { filepath: 'src' })).rejects.toThrow('src is a folder, not a file');
    await expect(call('read_file', { filepath: 'bytes' })).rejects.toThrow('bytes is not a UTF-8 text file');
    put(base, 'secret.txt', 'outside');
    fs.symlinkSync(base, at('out'));
    fs.symlinkSync('missing', at('broken'));
    for (const filepath of ['../secret.txt', path.join(base, 'secret.txt'), 'out/secret.txt', '~/x', 'src/../../secret.txt']) {
      await expect(call('read_file', { filepath })).rejects.toThrow(`Path ${JSON.stringify(filepath)} is outside the working folder`);
      await expect(call('write_file', { filepath, content: 'x' })).rejects.toThrow('is outside the working folder');
    }
    await expect(call('read_file', { filepath: 'broken' })).rejects.toThrow('broken is a broken link');
    expect(fs.readFileSync(path.join(base, 'secret.txt'), 'utf8')).toBe('outside');
    expect(fs.readdirSync(path.join(base, 'home'))).toEqual([]);
  });

  it('keeps the mode of a file, and takes an absolute path in the folder', async () => {
    put(there, 'run.sh', 'old');
    fs.chmodSync(at('run.sh'), 0o755);
    await call('write_file', { filepath: at('run.sh'), content: 'new' });
    expect([text('run.sh'), fs.statSync(at('run.sh')).mode & 0o777]).toEqual(['new', 0o755]);
  });

  it('asks before it reads a file of keys', async () => {
    put(there, '.env', 'KEY=1');
    expect(await call('read_file', { filepath: '.env' })).toContain('KEY=1');
    expect(asked).toEqual(['read_file']);
    approve = false;
    await expect(call('read_file', { filepath: '.env' })).rejects.toThrow();
    fs.symlinkSync('.env', at('notes.txt'));
    await expect(call('read_file', { filepath: 'notes.txt' })).rejects.toThrow();
  });

  it('sends nothing of a file of keys before the yes', async () => {
    approve = false;
    put(there, '.env', 'KEY=1');
    fs.symlinkSync('.env', at('notes.txt'));
    const sent: string[] = [];
    const provider = shell(() => there);
    place = new ComputeToolPlace({ ...provider, execute: async (...given) => {
      const result = await provider.execute(...given);
      sent.push(result.stdout);
      return result;
    } });
    for (const filepath of ['.env', 'notes.txt']) await expect(call('read_file', { filepath })).rejects.toThrow('can hold keys');
    expect(asked).toEqual(['read_file', 'read_file']);
    expect(sent.join()).not.toContain(Buffer.from('KEY=1').toString('base64'));
    put(there, '.env', Buffer.alloc(21 * 1024 * 1024));
    await expect(call('read_file', { filepath: '.env' })).rejects.toThrow('can hold keys');
  });

  it('compares only files that the agent knows', async () => {
    put(there, 'known.txt', 'x');
    put(there, 'folder/a.txt', 'x');
    for (const name of ['large.bin', 'other.bin']) put(there, name, Buffer.alloc(21 * 1024 * 1024));
    await call('read_file', { filepath: 'known.txt' });
    await call('delete_file', { filepath: 'large.bin' });
    await call('move_file', { src: 'other.bin', dst: 'moved.bin' });
    await call('move_file', { src: 'folder', dst: 'moved' });
    expect(fs.readdirSync(there).sort()).toEqual(['known.txt', 'moved', 'moved.bin']);
  });

  it('finds the newest file first, also within one second', async () => {
    ['a.txt', 'c.txt', 'b.txt'].forEach((name, i) => {
      put(there, name, 'x');
      fs.utimesSync(at(name), 1_700_000_000 + i / 10, 1_700_000_000 + i / 10);
    });
    const newest = await call('glob', { pattern: '*.txt', max_results: 1 });
    // The `stat` of a small image may know whole seconds only.
    if (spawnSync('sh', ['-c', `stat -c %y '${at('b.txt')}' 2>/dev/null || stat -f %Fm '${at('b.txt')}'`]).stdout.includes('.2')) expect(newest).toContain('b.txt');
  });

  it('does not lose a change that the agent has not seen', async () => {
    put(there, 'a.txt', 'one\n');
    await call('read_file', { filepath: 'a.txt' });
    put(there, 'a.txt', 'two\n');
    for (const [name, args] of [
      ['write_file', { filepath: 'a.txt', content: 'x' }],
      ['edit_file', { filepath: 'a.txt', old_string: 'two', new_string: 'x' }],
      ['delete_file', { filepath: 'a.txt' }],
      ['move_file', { src: 'a.txt', dst: 'b.txt' }],
      ['apply_patch', { patch: '*** Delete File: a.txt' }],
    ] as const) await expect(call(name, args)).rejects.toThrow('a.txt changed since');
    expect(text('a.txt')).toBe('two\n');
    await call('write_file', { filepath: 'a.txt', content: 'x', force: true });
    await call('write_file', { filepath: 'a.txt', content: 'its own change is known' });
    expect(text('a.txt')).toBe('its own change is known');
  });

  it('keeps what it knows of a file that a failed patch deleted and brought back', async () => {
    put(there, 'a.txt', 'one');
    fs.chmodSync(at('a.txt'), 0o640);
    put(there, 'block', 'a file');
    await call('read_file', { filepath: 'a.txt' });
    await expect(call('apply_patch', { patch: '*** Delete File: a.txt\n*** Add File: block/new.txt\nx' })).rejects.toThrow('No file was changed');
    expect([text('a.txt'), fs.statSync(at('a.txt')).mode & 0o777, fs.readdirSync(there).sort()]).toEqual(['one', 0o640, ['a.txt', 'block']]);
    put(there, 'a.txt', 'changed by somebody');
    await expect(call('write_file', { filepath: 'a.txt', content: 'two' })).rejects.toThrow('a.txt changed since it was read');
  });

  it('brings back a file that a failed patch had replaced with a folder', async () => {
    put(there, 'a', 'one');
    put(there, 'block', 'a file');
    const patch = '*** Delete File: a\n*** Add File: a/deep/child.txt\nx\n*** Add File: block/x\nx';
    await expect(call('apply_patch', { patch })).rejects.toThrow('No file was changed');
    expect([text('a'), fs.readdirSync(there).sort()]).toEqual(['one', ['a', 'block']]);
  });

  it('deletes a large file with a patch, but not one that has changed', async () => {
    const patch = '*** Delete File: big.bin\n*** Add File: b.txt\nx';
    put(there, 'big.bin', 'small');
    await call('read_file', { filepath: 'big.bin' });
    await call('write_file', { filepath: 'nul.bin', content: '\0' });
    for (const name of ['big.bin', 'nul.bin']) put(there, name, Buffer.alloc(21 * 1024 * 1024));
    await expect(call('delete_file', { filepath: 'nul.bin' })).rejects.toThrow('nul.bin changed since it was read');
    fs.unlinkSync(at('nul.bin'));
    await expect(call('apply_patch', { patch })).rejects.toThrow('big.bin changed since it was read');
    await expect(call('delete_file', { filepath: 'big.bin' })).rejects.toThrow('big.bin changed since it was read');
    await call('apply_patch', { patch, force: true });
    expect(fs.readdirSync(there)).toEqual(['b.txt']);
    put(there, 'other.bin', Buffer.alloc(21 * 1024 * 1024));
    await call('apply_patch', { patch: '*** Delete File: other.bin' });
    expect(fs.readdirSync(there)).toEqual(['b.txt']);
  });

  it('brings back a large file that a failed patch had replaced', async () => {
    const large = Buffer.alloc(21 * 1024 * 1024, 7);
    put(there, 'big.bin', large);
    fs.chmodSync(at('big.bin'), 0o750);
    const mode = () => fs.statSync(at('big.bin')).mode & 0o777;
    put(there, 'block', 'a file');
    const replace = '*** Delete File: big.bin\n*** Add File: big.bin\nsmall';
    await expect(call('apply_patch', { patch: `${replace}\n*** Add File: block/x\nx` })).rejects.toThrow('No file was changed');
    expect([fs.readFileSync(at('big.bin')).equals(large), mode()]).toEqual([true, 0o750]);
    await call('apply_patch', { patch: replace });
    expect([text('big.bin').trim(), mode(), fs.readdirSync(there).sort()]).toEqual(['small', 0o750, ['big.bin', 'block']]);
    put(there, 'big.bin', 'changed by somebody');
    await expect(call('write_file', { filepath: 'big.bin', content: 'x' })).rejects.toThrow('changed since it was read');
  });

  it('keeps the files of two places with the same name apart', async () => {
    put(there, 'a.txt', 'one');
    const second = new ComputeToolPlace(shell(() => there));
    const readThere = (tool: string, args: object) => second.runTool(tool, args as any, async () => undefined, tools[tool], { agentName: 'b' } as any);
    await call('read_file', { filepath: 'a.txt' });
    put(there, 'a.txt', 'two');
    await readThere('read_file', { filepath: 'a.txt' });
    await expect(call('write_file', { filepath: 'a.txt', content: 'x' })).rejects.toThrow('changed since it was read');
    await readThere('write_file', { filepath: 'a.txt', content: 'x' });
    expect(text('a.txt')).toBe('x');
  });

  it('does all changes that are asked for together, in one instance', async () => {
    let started = 0;
    const provider = shell(() => there);
    place = new ComputeToolPlace({ ...provider, provision: async () => { started++; return provider.provision(); } });
    put(there, 'a.txt', 'one\ntwo\nthree\n');
    await Promise.all([['one', '1'], ['two', '2'], ['nowhere', ''], ['three', '3']]
      .map(([old_string, new_string]) => call('edit_file', { filepath: 'a.txt', old_string, new_string }).catch(() => undefined)));
    expect([text('a.txt'), started]).toEqual(['1\n2\n3\n', 1]);
  });

  it('says so when arguments are missing', async () => {
    await expect(call('write_file', { filepath: 'a.txt' })).rejects.toThrow(/content/);
    expect(commands).toEqual([]);
  });
});

describe('the same answers as on the host', () => {
  const FILES: Record<string, string | Buffer> = {
    'readme.md': 'Hello World\nhello again\n', 'src/a.ts': 'const hello = 1;\r\nlet x;\r\n', 'src/deep/b.ts': 'hello\n',
    'src/z.ts': 'nothing', 'node_modules/m/index.js': 'hello', 'dist/out.js': 'hello', '.gitignore': 'dist/\n*.log\n!keep.log\n',
    'run.log': 'hello', 'keep.log': 'hello', '.env': 'hello=1', 'image.png': Buffer.from([0, 255, 1]), "od'd name.txt": 'hello $1',
  };
  beforeEach(() => {
    let time = 1_700_000_000;
    for (const [name, content] of Object.entries(FILES)) {
      for (const folder of [host, there]) {
        put(folder, name, content);
        fs.utimesSync(path.join(folder, name), time, time);
      }
      time += 60;
    }
  });

  it.each([
    ['grep', { pattern: 'hello' }],
    ['grep', { pattern: 'HELLO', case_insensitive: true, max_results: 3 }],
    ['grep', { pattern: '^h\\w+o$' }],
    ['grep', { pattern: 'hello', glob: '*.ts' }],
    ['grep', { pattern: 'hello', path: 'src', glob: 'deep/*' }],
    ['grep', { pattern: 'hello', path: 'src/a.ts' }],
    ['grep', { pattern: 'hello', path: '.env' }],
    ['grep', { pattern: "'quoted'" }],
    ['grep', { pattern: '-n' }],
    ['grep', { pattern: 'hello', path: 'nowhere' }],
    ['glob', { pattern: '**/*.ts' }],
    ['glob', { pattern: '*' }],
    ['glob', { pattern: '**', max_results: 2 }],
    ['glob', { pattern: '*.py' }],
    ['list_files', { directory: '.', pattern: '*.ts' }],
    ['list_files', { directory: '.', pattern: '**/*.ts' }],
    ['list_files', { directory: 'nowhere' }],
    ['get_file_info', { filepath: 'nowhere' }],
    ['get_file_info', { filepath: 'readme.md' }],
    ['read_file', { filepath: 'src/a.ts' }],
    ['read_file', { filepath: 'readme.md', offset: 9 }],
    ['edit_file', { filepath: 'src/a.ts', old_string: 'hello = 1;\nlet', new_string: "it's = `$x`;\nvar" }],
    ['edit_file', { filepath: 'readme.md', old_string: 'nowhere', new_string: '' }],
    ['copy_file', { src: 'readme.md', dst: 'src' }],
    ['copy_file', { src: 'readme.md', dst: 'new/name.md' }],
    ['copy_file', { src: 'readme.md', dst: './readme.md' }],
    ['copy_file', { src: 'src', dst: 'other' }],
    ['copy_file', { src: 'nowhere', dst: 'other' }],
    ['move_file', { src: "od'd name.txt", dst: 'src/deep' }],
    ['move_file', { src: 'src', dst: 'lib' }],
    ['move_file', { src: '.', dst: 'lib' }],
    ['delete_file', { filepath: 'src/z.ts' }],
    ['delete_file', { filepath: 'src' }],
    ['delete_file', { filepath: 'nowhere' }],
    ['apply_patch', { patch: '*** Update File: src/a.ts\n@@\nconst hello = 1;\n===\nconst bye = "$2";\n*** Add File: n/new.txt\nit\'s\n*** Delete File: src/z.ts\n*** Move File: readme.md -> docs/readme.md\n@@\nhello again\n===\nbye' }],
    ['apply_patch', { patch: '*** Delete File: src/z.ts\n*** Update File: readme.md\n@@\nnot there\n===\nx' }],
    ['apply_patch', { patch: '*** Add File: readme.md\nx' }],
  ])('%s %j', async (name, args) => {
    const outcome = async (run: () => Promise<unknown>) => {
      try {
        return { answer: await run() };
      } catch (error) {
        return { error: (error as Error).message };
      }
    };
    const tree = (folder: string) => (fs.readdirSync(folder, { recursive: true }) as string[]).sort()
      .map((entry) => [entry, fs.statSync(path.join(folder, entry)).isFile() ? fs.readFileSync(path.join(folder, entry), 'latin1') : '']);
    const plain = (value: unknown) => JSON.parse(JSON.stringify(value).split(there).join('<root>').split(host).join('<root>'),
      (key, inner) => (key === 'ran_on' ? undefined : inner));
    const expected = await outcome(async () => tools[name].execute(args));
    // An error about the call itself would be the same on both sides, and compare nothing.
    expect(String(expected.error)).not.toMatch(/Invalid|patch is empty/);
    expect(plain(await outcome(() => call(name, args)))).toEqual(plain(expected));
    expect(tree(there)).toEqual(tree(host));
  });

  it('lists a folder with what is in it', async () => {
    const names = (files: any[]) => files.map(({ name, path: where, type }) => [name, where, type]).sort();
    const expected = names(await tools.list_files.execute({ directory: '.' }));
    expect(expected.length).toBeGreaterThan(8);
    expect(names(await call('list_files', { directory: '.' }))).toEqual(expected);
  });

  it('finds an empty file, and says so when it did not look at all files', async () => {
    put(there, 'some/empty.txt', '');
    put(host, 'some/empty.txt', '');
    const args = { pattern: '^$', path: 'some' };
    expect(await call('grep', args)).toBe(await tools.grep.execute(args));
    expect(await call('grep', args)).toContain('some/empty.txt');
    const provider = shell(() => there);
    place = new ComputeToolPlace({ ...provider, execute: async (id, command, config) => {
      const result = await provider.execute(id, command, config);
      const more = Array.from({ length: 50_000 }, (_, i) => `81a4 1 1 x ${at(`some/${i}.md`)}//\n`).join('');
      return command.includes('find ') ? { ...result, stdout: result.stdout + more } : result;
    } });
    const some = await call('list_files', { directory: 'some', pattern: '*.txt' });
    expect(some).toEqual([expect.objectContaining({ name: 'empty.txt' }), { note: expect.stringContaining('not all were looked at') }]);
    expect(await call('list_files', { directory: 'some', pattern: '*.py' })).toEqual([{ note: expect.stringContaining('not all were looked at') }]);
  });

  it('says so when the list of files itself is too long', async () => {
    put(there, 'deep/a.md', '');
    const provider = shell(() => there);
    const long = `81a4 1 1 x ${at(`deep/${'d'.repeat(800)}.md`)}//`;
    place = new ComputeToolPlace({ ...provider, execute: (id, command, config) =>
      provider.execute(id, `find() { yes '${long}' | head -n 20000; }\n${command}`, config) });
    expect(await call('glob', { pattern: '*.txt', path: 'deep' })).toContain('not all were looked at');
  });

  it('searches many files with few commands', async () => {
    for (let i = 0; i < 1500; i++) put(there, `many/${'n'.repeat(60)}-${i}.txt`, i % 500 ? 'x' : 'needle');
    commands = [];
    expect((await call('grep', { pattern: 'needle', path: 'many' })).split('\n')).toHaveLength(3);
    // The number depends on how long the paths are, so it is a few more where the temporary folder has a long name.
    expect(commands.length).toBeLessThan(12);
  });
});

describe('links', () => {
  it('writes through a link, and removes or moves the link itself', async () => {
    put(there, 'real.txt', 'one');
    fs.symlinkSync('real.txt', at('link'));
    await call('write_file', { filepath: 'link', content: 'two' });
    expect([text('real.txt'), fs.lstatSync(at('link')).isSymbolicLink()]).toEqual(['two', true]);
    await call('move_file', { src: 'link', dst: 'moved' });
    expect(fs.lstatSync(at('moved')).isSymbolicLink()).toBe(true);
    await call('delete_file', { filepath: 'moved' });
    expect(fs.readdirSync(there)).toEqual(['real.txt']);
  });
});

describe('execute_code', () => {
  it('runs in the place, leaves nothing there, and reports errors', async () => {
    const answer = await call('execute_code', { code: `print("it's", 'é')\n6 * 7` });
    expect(answer).toMatchObject({ success: true, ran_on: 'box' });
    expect(answer.stdout).toContain("it's é");
    const wrong = await call('execute_code', { code: '1/0' });
    expect(wrong.success).toBe(false);
    expect(wrong.stderr).toContain('ZeroDivisionError');
    expect(fs.readdirSync(there)).toEqual([]);
  });

  it('names an interpreter that is missing', async () => {
    const provider = shell(() => there);
    place = new ComputeToolPlace({ ...provider, execute: (id, command, config) => provider.execute(id, `PATH=/none\n${command}`, config) });
    await expect(call('execute_code', { code: '1' })).rejects.toThrow('python3 is not installed in the image');
  });

  it('stops after its time', async () => {
    const answer = await call('execute_code', { code: 'while True: pass', timeout: 1 });
    expect(answer).toMatchObject({ success: false, ran_on: 'box' });
    expect(answer.stderr).toMatch(/1 second/);
  }, 20_000);
});

describe('a cancelled run', () => {
  const cancel = (name: string, args: Record<string, unknown>, when: (command: string) => boolean) => {
    const run = new AbortController();
    const provider = shell(() => there);
    place = new ComputeToolPlace({ ...provider, execute: (id, command, config) => {
      const work = provider.execute(id, command, config);
      if (when(command) && !run.signal.aborted) setTimeout(() => run.abort(new Error('cancelled by the test')), 300);
      return work;
    } });
    return place.runTool(name, args, async () => undefined, tools[name], { agentName: 'a', signal: run.signal } as any);
  };
  const temporary = () => fs.readdirSync(os.tmpdir()).filter((name) => name.startsWith('praisonai-') && fs.existsSync(path.join(os.tmpdir(), name, 'program.py')));

  it('ends Python at once, and leaves nothing there', async () => {
    const before = temporary();
    const start = Date.now();
    await expect(cancel('execute_code', { code: 'while True: pass' }, (command) => command.includes('program.py'))).rejects.toThrow();
    expect(Date.now() - start).toBeLessThan(10_000);
    expect(commands.at(-1)).toContain('kill -9');
    expect(temporary()).toEqual(before);
  }, 20_000);

  it('does not start Python after the run has ended', async () => {
    const run = new AbortController();
    const provider = shell(() => there);
    let late: Promise<any> | undefined;
    place = new ComputeToolPlace({ ...provider, execute: (id, command, config) => {
      if (late) return provider.execute(id, command, config);
      // The provider is slow: the command starts when everything else is over.
      late = new Promise((resolve) => setTimeout(resolve, 1500)).then(() => provider.execute(id, command, config));
      setTimeout(() => run.abort(new Error('cancelled by the test')), 50);
      return late;
    } });
    const before = fs.readdirSync(os.tmpdir()).filter((name) => /^praisonai-[0-9a-f]{8}-/.test(name));
    await expect(place.runTool('execute_code', { code: `open(${JSON.stringify(at('ran'))}, 'w')` }, async () => undefined, tools.execute_code, { agentName: 'a', signal: run.signal } as any)).rejects.toThrow();
    expect((await late).exitCode).not.toBe(0);
    expect(fs.existsSync(at('ran'))).toBe(false);
    expect(fs.readdirSync(os.tmpdir()).filter((name) => /^praisonai-[0-9a-f]{8}-/.test(name))).toEqual(before);
  });

  it('does not start Python when it is cancelled just before', async () => {
    const folders = () => fs.readdirSync(os.tmpdir()).filter((name) => /^praisonai-[0-9a-f]{8}-/.test(name));
    const before = folders();
    const run = new AbortController();
    const provider = shell(() => there);
    let first: Promise<any> | undefined;
    place = new ComputeToolPlace({ ...provider, execute: (id, command, config) => {
      // The program is in its folder, but has not begun when the other command looks for it.
      const work = provider.execute(id, first ? command : command.replace("sh -c 'echo", "sleep 1; sh -c 'echo"), config);
      if (!first) setTimeout(() => run.abort(new Error('cancelled by the test')), 400);
      first ??= work;
      return work;
    } });
    await expect(place.runTool('execute_code', { code: `open(${JSON.stringify(at('ran'))}, 'w')` }, async () => undefined, tools.execute_code, { agentName: 'a', signal: run.signal } as any)).rejects.toThrow();
    expect(commands[0]).toContain('sleep 1');
    expect((await first!).exitCode).not.toBe(0);
    expect(fs.existsSync(at('ran'))).toBe(false);
    expect(folders()).toEqual(before);
  });

  it('leaves no folder when Python had just finished', async () => {
    const folders = () => fs.readdirSync(os.tmpdir()).filter((name) => /^praisonai-[0-9a-f]{8}-/.test(name));
    const before = folders();
    const run = new AbortController();
    const provider = shell(() => there);
    let count = 0;
    let answer: () => void;
    place = new ComputeToolPlace({ ...provider, execute: async (...given) => {
      const nth = ++count;
      const result = await provider.execute(...given);
      if (nth === 1) {
        // Its answer is still on the way when the run is cancelled, and arrives during the first cleanup.
        run.abort(new Error('cancelled by the test'));
        await new Promise<void>((resolve) => { answer = resolve; });
      } else if (nth === 2) {
        answer();
        await new Promise((resolve) => setTimeout(resolve, 20));
      }
      return result;
    } });
    await expect(place.runTool('execute_code', { code: '1' }, async () => undefined, tools.execute_code, { agentName: 'a', signal: run.signal } as any)).rejects.toThrow();
    expect(folders()).toEqual(before);
  });

  it('leaves no part of a file that was on its way', async () => {
    put(there, 'a.txt', 'old');
    let count = 0;
    const slow = shell(() => there);
    const run = new AbortController();
    place = new ComputeToolPlace({ ...slow, execute: (...given) => {
      if (++count === 2) run.abort(new Error('cancelled by the test'));
      return slow.execute(...given);
    } });
    await expect(place.runTool('write_file', { filepath: 'a.txt', content: 'x'.repeat(400_000) }, async () => undefined, tools.write_file, { agentName: 'a', signal: run.signal } as any)).rejects.toThrow();
    expect(fs.readdirSync(there)).toEqual(['a.txt']);
    expect(text('a.txt')).toBe('old');
  });

  it('takes back the files of a patch that was not done to its end', async () => {
    put(there, 'a.txt', 'a\n');
    put(there, 'b.txt', 'b\n');
    const run = new AbortController();
    const provider = shell(() => there);
    place = new ComputeToolPlace({ ...provider, execute: async (...given) => {
      const result = await provider.execute(...given);
      if (given[1].includes('mv -f')) run.abort(new Error('cancelled by the test'));
      return result;
    } });
    const patch = '*** Update File: a.txt\n@@\na\n===\nx\n*** Update File: b.txt\n@@\nb\n===\nx';
    await expect(place.runTool('apply_patch', { patch }, async () => undefined, tools.apply_patch, { agentName: 'a', signal: run.signal } as any)).rejects.toThrow('No file was changed');
    expect([text('a.txt'), text('b.txt')]).toEqual(['a\n', 'b\n']);
    expect(fs.readdirSync(there).sort()).toEqual(['a.txt', 'b.txt']);
  });
});

it('an agent with toolsRunOn writes there and warns about nothing', async () => {
  const warned = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
  const llm = mockModel([toolCall('write_file', { filepath: 'a.txt', content: 'hi' }), toolCall('read_file', { filepath: 'a.txt' }), 'done']);
  const agent = new Agent({ instructions: 'x', llm, tools: Object.values(tools), toolsRunOn: place, output: 'silent' } as any);
  expect(await agent.start('go')).toBe('done');
  expect(text('a.txt')).toBe('hi');
  expect(fs.readdirSync(host)).toEqual([]);
  expect(warned).not.toHaveBeenCalled();
  warned.mockRestore();
});
