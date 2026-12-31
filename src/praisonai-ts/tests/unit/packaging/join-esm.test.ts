/**
 * scripts/join-esm.js and lazy-index.js, on a small package. What they do to the
 * real one is checked in dual-build.test.ts.
 */
import { execFileSync } from 'child_process';
import * as esbuild from 'esbuild';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { runNpm } from '../../helpers/run-npm';

const SCRIPT = path.resolve(__dirname, '..', '..', '..', 'scripts', 'join-esm.js');

const ESM: Record<string, string> = {
  'index.js': "export { Agent, Agent as Bot } from './agent.js';\nexport * from './extra.js';\nexport * from './memory.js';\nexport { TABLE } from './table.js';\n",
  'core.js': "export { Agent } from './agent.js';\nexport { Team } from './team.js';\n",
  'mobile.js': "export { Agent } from './agent.js';\n",
  'agent.js': "import { log } from './log.js';\nexport class Agent {\n  static made = 0;\n  constructor() { Agent.made++; log(); }\n  async memory() { return (await import('./memory.js')).Memory; }\n}\n",
  'log.js': 'export let lines = 0;\nexport function log() { lines++; }\n',
  'team.js': "import { Agent } from './agent.js';\nclass Task {}\nexport class Team { task = new Task(); agent = new Agent(); }\n",
  'memory.js': "import { log } from './log.js';\nexport class Memory { constructor() { log(); } }\n",
  'table.js': `export const TABLE = '${'x'.repeat(8000)}';\n`,
  'extra.js': "import { Team } from './team.js';\nexport var Level;\n(function (Level) { Level['LOW'] = 'low'; })(Level || (Level = {}));\nexport class Task { team = new Team(); }\nTask.KIND = Level.LOW;\nexport default Task;\n",
};

describe('joining the ES modules', () => {
  // Reached by a link, as the temporary folder of macOS always is.
  const real = fs.mkdtempSync(path.join(os.tmpdir(), 'praison-join-'));
  const dist = `${real}-link`;
  const esm = path.join(dist, 'esm');
  const read = (file: string): string => fs.readFileSync(path.join(esm, file), 'utf8');
  const run = (code: string): unknown =>
    JSON.parse(execFileSync(process.execPath, ['--input-type=module', '-e', code], { cwd: esm, encoding: 'utf8' }));

  beforeAll(() => {
    fs.symlinkSync(real, dist, 'junction');
    fs.mkdirSync(esm);
    fs.writeFileSync(path.join(esm, 'package.json'), '{"type":"module","sideEffects":false}');
    for (const [file, code] of Object.entries(ESM)) fs.writeFileSync(path.join(esm, file), code);
    // tsc wrote these two, and the script puts its own in their place.
    for (const file of ['index.js', 'core.js']) fs.writeFileSync(path.join(dist, file), '');
    execFileSync(process.execPath, [SCRIPT, esm]);
  });
  afterAll(() => {
    fs.unlinkSync(dist);
    fs.rmSync(real, { recursive: true });
  });

  it('puts each module in the file of the smallest entry that needs it', () => {
    expect(read('joined/agent.js')).toContain('// agent.js');
    expect(read('joined/team.js')).toContain('// team.js');
    expect(read('joined/rest.js')).toContain('// extra.js');
    expect(read('agent.js')).toBe("export { Agent } from './joined/agent.js';\n");
  });

  it('leaves alone what an agent loads later', () => {
    expect(read('memory.js')).toContain('class Memory');
    expect(read('memory.js')).toContain("import { log } from './joined/agent.js';");
    expect(read('joined/agent.js')).toMatch(/import\(["']\.\.\/memory\.js["']\)/);
  });

  it('leaves alone a large module that needs no other', () => {
    expect(read('table.js')).toBe(ESM['table.js']);
    expect(read('index.js')).toContain("from './table.js'");
  });

  it('keeps one copy of everything, live values, and the names of classes', () => {
    expect(run(`
      const [all, agent, log, extra] = await Promise.all(['index', 'agent', 'log', 'extra'].map((name) => import('./' + name + '.js')));
      const task = new all.Task();
      console.log(JSON.stringify([
        all.Bot === agent.Agent, extra.default === all.Task, agent.Agent.made, log.lines, await new all.Agent().memory() === all.Memory,
        all.Agent.name, all.Task.name, task.team.task.constructor.name, all.Task.KIND, Object.keys(all).sort().join(),
      ]));`)).toEqual([true, true, 1, 1, true, 'Agent', 'Task', 'Task', 'low', 'Agent,Bot,Level,Memory,TABLE,Task']);
  });

  it('lets a bundler leave out what an app does not use', async () => {
    const { outputFiles: [{ text }] } = await esbuild.build({
      stdin: { contents: "export { Level } from './index.js';", resolveDir: esm }, bundle: true, write: false, format: 'esm', minify: true,
    });
    expect(text.length).toBeLessThan(120);
  });

  it('writes a CommonJS index that knows where every name is', () => {
    const index = fs.readFileSync(path.join(dist, 'index.js'), 'utf8');
    expect(index).toContain("from(() => require('./agent.js'), 'Agent Agent:Bot');");
    expect(index).toContain("from(() => require('./extra.js'), 'Level Task');");
    expect(index).toContain("from(() => require('./memory.js'), 'Memory');");
    expect(fs.readFileSync(path.join(dist, 'core.js'), 'utf8')).toContain("from(() => require('./team.js'), 'Team');");
  });
});

describe('npm run build:esm alone', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'praison-esm-only-'));
  const own = path.resolve(__dirname, '..', '..', '..');
  afterAll(() => fs.rmSync(root, { recursive: true }));

  it('works without a CommonJS build, and has whole types', () => {
    for (const name of ['package.json', 'tsconfig.json', 'tsconfig.esm.json', 'scripts']) fs.cpSync(path.join(own, name), path.join(root, name), { recursive: true });
    fs.symlinkSync(path.join(own, 'node_modules'), path.join(root, 'node_modules'), 'junction');
    fs.mkdirSync(path.join(root, 'src'));
    fs.writeFileSync(path.join(root, 'src', 'agent.ts'), 'export class Agent { name = "a"; }\n');
    for (const entry of ['index', 'core', 'mobile']) fs.writeFileSync(path.join(root, 'src', `${entry}.ts`), "export { Agent } from './agent';\n");
    runNpm(['run', 'build:esm'], { cwd: root, stdio: 'pipe' });

    expect(fs.readdirSync(path.join(root, 'dist')).sort()).toEqual(['esm', 'mobile.native.js']);
    expect(fs.readFileSync(path.join(root, 'dist', 'esm', 'agent.d.ts'), 'utf8')).toContain('class Agent');
    expect(execFileSync(process.execPath, ['--input-type=module', '-e', "console.log(new (await import('./dist/esm/index.js')).Agent().name)"],
      { cwd: root, encoding: 'utf8' })).toBe('a\n');
  }, 60000);
});
