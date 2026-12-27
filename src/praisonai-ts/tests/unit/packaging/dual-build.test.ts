/**
 * Dual ESM+CJS build — behavioural packaging tests.
 *
 * These tests exercise the *emitted* build output, not just declarations, to
 * guard the concrete regression in the issue: a CJS-only build downlevels every
 * `await import()` into a `require()`, which browser/React-Native bundlers cannot
 * resolve. The dual ESM build must instead preserve dynamic `import()` so it
 * survives as a lazy chunk.
 *
 * The tests build the ESM output on demand (idempotent) and then:
 *   1. Assert emitted ESM modules keep `import(` (not `require(`) for the lazy
 *      boundaries their source used — this FAILS on the old CJS-only build.
 *   2. Actually load the ESM entry point via native dynamic import() and
 *      construct an Agent — proving the entry works, not merely that it exists.
 */

import { execFileSync, spawnSync } from 'child_process';
import * as esbuild from 'esbuild';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { pathToFileURL } from 'url';
import { runNpm } from '../../helpers/run-npm';

const PKG_ROOT = path.resolve(__dirname, '..', '..', '..');
const ESM_DIR = path.join(PKG_ROOT, 'dist', 'esm');
const ESM_ENTRY = path.join(ESM_DIR, 'index.js');

function buildDist(): void {
  // Always rebuild both CJS and ESM so the suite validates the CURRENT sources
  // and shim — never stale artifacts from an earlier revision.
  runNpm(['run', 'build'], {
    cwd: PKG_ROOT,
    stdio: 'inherit',
  });
}

function walk(dir: string): string[] {
  const out: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...walk(full));
    else if (entry.isFile() && full.endsWith('.js')) out.push(full);
  }
  return out;
}

describe('praisonai dual ESM+CJS packaging', () => {
  beforeAll(() => {
    buildDist();
  }, 300000);

  it('emits an ESM entry point and marks dist/esm as a module', () => {
    expect(fs.existsSync(ESM_ENTRY)).toBe(true);
    const esmPkg = JSON.parse(
      fs.readFileSync(path.join(ESM_DIR, 'package.json'), 'utf8')
    );
    expect(esmPkg.type).toBe('module');
  });

  it('preserves dynamic import() in emitted ESM instead of downleveling to require()', () => {
    // Pick a representative module whose source uses `await import(`.
    // simple.ts (the Agent) uses lazy dynamic imports; its ESM output must keep them.
    // scripts/join-esm.js puts it in this file.
    const simpleEsm = path.join(ESM_DIR, 'joined', 'agent.js');
    expect(fs.existsSync(simpleEsm)).toBe(true);

    const code = fs.readFileSync(simpleEsm, 'utf8');

    // The behavioural guarantee: dynamic import() survives (lazy chunk for bundlers).
    expect(code).toMatch(/\bimport\s*\(/);

    // And it was NOT downleveled into a synchronous require() at those sites,
    // which is exactly what the CJS-only build produced and what browser/RN
    // bundlers choke on. Any require() present must come only from the shim
    // banner (createRequire), never as `Promise.resolve().then(() => require(`.
    expect(code).not.toMatch(/Promise\.resolve\(\)\.then\([^)]*require\(/);
    expect(code).not.toMatch(/=\s*require\(/);
  });

  it('rewrites relative specifiers to explicit .js paths for native ESM resolution', () => {
    // Statements only: a line of a comment starts with ' *' or '//'.
    const offenders = walk(ESM_DIR).flatMap((file) =>
      [...fs.readFileSync(file, 'utf8').matchAll(/^(?:import|export|\})(?:[^'"\n]*\bfrom)?\s*['"](\.[^'"]+)['"]/gm)]
        .filter(([, spec]) => !/\.[a-zA-Z0-9]+$/.test(spec))
        .map(([, spec]) => `${path.relative(ESM_DIR, file)}: ${spec}`)
    );
    expect(offenders).toEqual([]);
  });

  it('joins what an import loads, and keeps every module path, name and class name', () => {
    const script = [
      `import * as root from ${JSON.stringify(pathToFileURL(ESM_ENTRY).href)};`,
      ...['agent/simple', 'tools/decorator', 'memory/file-memory', 'knowledge/adapters'].map((name, i) =>
        `import * as m${i} from ${JSON.stringify(pathToFileURL(path.join(ESM_DIR, `${name}.js`)).href)};`),
      // esbuild tells two things of one name apart as `loop2` or `_Agent`. No export may show that.
      `const { createRequire } = await import('node:module');`,
      `const cjs = createRequire(${JSON.stringify(ESM_ENTRY)})(${JSON.stringify(path.join(PKG_ROOT, 'dist', 'index.js'))});`,
      `const bad = Object.keys(root).filter((k) => typeof root[k] === 'function' && root[k].name !== cjs[k].name);`,
      `console.log(JSON.stringify([m0.Agent === root.Agent, m1.FunctionTool === root.FunctionTool, m2.FileMemory === root.FileMemory,`,
      `  root.Agent.name, new root.HandoffError('x').constructor.name, bad, m3.listKnowledgeAdapters().sort()]));`,
    ].join('\n');
    const out = execFileSync(process.execPath, ['--input-type=module', '-e', script], { encoding: 'utf8' });
    expect(JSON.parse(out)).toEqual([
      true, true, true, 'Agent', 'HandoffError', [], ['chroma', 'pinecone', 'qdrant', 'sqlite', 'weaviate'],
    ]);
    for (const file of ['agent.js', 'team.js', 'rest.js']) expect(fs.existsSync(path.join(ESM_DIR, 'joined', file))).toBe(true);
  }, 60000);

  it('loads for `require` only what is used, under every name', () => {
    const script = [
      `const own = () => Object.keys(require.cache).filter((file) => file.includes('dist')).length;`,
      `const all = require(${JSON.stringify(path.join(PKG_ROOT, 'dist', 'index.js'))});`,
      `const first = own();`,
      `const { createTool } = all;`,
      `const one = own();`,
      `const missing = Object.keys(all).filter((name) => all[name] === undefined);`,
      `import(${JSON.stringify(pathToFileURL(ESM_ENTRY).href)}).then((esm) => console.log(JSON.stringify([first, one < 20, typeof createTool, missing,`,
      `  Object.keys(esm).filter((name) => !(name in all)), Object.keys(all).filter((name) => !(name in esm)), all.Team === all.AgentTeam])));`,
    ].join('\n');
    const out = execFileSync(process.execPath, ['-e', script], { encoding: 'utf8' });
    expect(JSON.parse(out)).toEqual([1, true, 'function', [], [], [], true]);
  }, 60000);

  it('loads the ESM entry in native Node ESM and constructs an Agent', () => {
    // Run in a real child Node process so ts-jest cannot rewrite the dynamic
    // import() into a require(). This proves the *published ESM* actually works
    // under native ESM resolution, not merely that a symbol is declared.
    const entryUrl = pathToFileURL(ESM_ENTRY).href;
    const script = [
      `const { Agent } = await import(${JSON.stringify(entryUrl)});`,
      `if (typeof Agent !== 'function') { console.error('NO_AGENT'); process.exit(2); }`,
      `const a = new Agent({ instructions: 'hi', sessionId: 'packaging-esm-test' });`,
      `if (a.getSessionId() !== 'packaging-esm-test') { console.error('BAD_SESSION'); process.exit(3); }`,
      `console.log('ESM_OK');`,
    ].join('\n');

    const scriptFile = path.join(
      fs.mkdtempSync(path.join(os.tmpdir(), 'praison-esm-')),
      'load.mjs'
    );
    fs.writeFileSync(scriptFile, script);

    const out = execFileSync(process.execPath, [scriptFile], {
      cwd: PKG_ROOT,
      encoding: 'utf8',
    });
    expect(out).toContain('ESM_OK');
  }, 120000);

  it('runs an Agent with `learn` in native Node ESM, where a folder cannot be imported', () => {
    const script = [
      `const { Agent } = await import(${JSON.stringify(pathToFileURL(ESM_ENTRY).href)});`,
      `const body = { choices: [{ index: 0, message: { role: 'assistant', content: 'ANSWERED' }, finish_reason: 'stop' }] };`,
      `const fetch = async () => new Response(JSON.stringify(body), { headers: { 'content-type': 'application/json' } });`,
      `const a = new Agent({ instructions: 'x', learn: true, stream: false, verbose: false, apiKey: 'test', fetch });`,
      `console.log(await a.chat('hi'));`,
    ].join('\n');
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'praison-learn-'));
    fs.writeFileSync(path.join(dir, 'learn.mjs'), script);
    const out = execFileSync(process.execPath, ['learn.mjs'], {
      cwd: dir,
      encoding: 'utf8',
      env: { ...process.env, HOME: dir },
    });
    expect(out).toContain('ANSWERED');
  }, 120000);

  it('runs a team in ESM without loading a second, CommonJS copy of the SDK', () => {
    const script = [
      `import { createRequire } from 'module';`,
      `const { Agent, AgentTeam, VERSION } = await import(${JSON.stringify(pathToFileURL(ESM_ENTRY).href)});`,
      `const { Task } = await import(${JSON.stringify(pathToFileURL(path.join(ESM_DIR, 'agent', 'types.js')).href)});`,
      `const body = { choices: [{ index: 0, message: { role: 'assistant', content: 'ANSWERED' }, finish_reason: 'stop' }] };`,
      `const fetch = async () => new Response(JSON.stringify(body), { headers: { 'content-type': 'application/json' } });`,
      `const options = { instructions: 'x', stream: false, verbose: false, apiKey: 'test', fetch };`,
      `const task = new Task({ name: 't', description: 'd', agentConfig: options, config: { memory_config: {} } });`,
      `const team = new AgentTeam({ agents: [new Agent(options)], tasks: [task, { description: 'plain' }], verbose: false,`,
      `  autonomy: 'suggest', toolsRunOn: 'local' });`,
      `const answers = await team.start();`,
      `const cjs = Object.keys(createRequire(import.meta.url).cache).filter((f) => f.startsWith(${JSON.stringify(path.join(PKG_ROOT, 'dist'))}));`,
      `process.stdout.write('\\n' + JSON.stringify({ cjs, answers, sameClass: task.agent instanceof Agent, memory: !!task.memory, VERSION }));`,
    ].join('\n');
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'praison-team-'));
    fs.writeFileSync(path.join(dir, 'team.mjs'), script);
    const out = execFileSync(process.execPath, ['team.mjs'], { cwd: dir, encoding: 'utf8', env: { ...process.env, HOME: dir } });
    const { version } = JSON.parse(fs.readFileSync(path.join(PKG_ROOT, 'package.json'), 'utf8'));
    expect(JSON.parse(out.trim().split('\n').pop()!)).toEqual({
      cjs: [], answers: ['ANSWERED', 'ANSWERED'], sameClass: true, memory: true, VERSION: version,
    });
  }, 120000);

  it('loads in ESM what must load synchronously: Express, a plugin file, a local tool', () => {
    // In an address the rest of this name would be left out, as a drive letter of Windows would be a protocol.
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'praison-sync-#'));
    fs.mkdirSync(path.join(dir, 'plugins'));
    fs.writeFileSync(path.join(dir, 'plugins', 'p.cjs'), "exports.plugin = new globalThis.PluginBase({ name: 'p', version: '1' });");
    fs.writeFileSync(path.join(dir, 'tool.cjs'), "module.exports = { name: 'mine', execute: () => 1 };");
    fs.writeFileSync(path.join(dir, 'sync.mjs'), [
      `const { AgentOS, Plugin, PluginManager, registerLocalTool } = await import(${JSON.stringify(pathToFileURL(ESM_ENTRY).href)});`,
      `globalThis.PluginBase = Plugin;`,
      `const app = typeof new AgentOS({}).getApp().listen;`,
      `const plugins = new PluginManager().loadFromDirectory('plugins');`,
      `const tool = (await registerLocalTool('./tool.cjs')).name;`,
      `console.log(JSON.stringify([app, plugins, tool]));`,
    ].join('\n'));
    const out = execFileSync(process.execPath, ['sync.mjs'], { cwd: dir, encoding: 'utf8', env: { ...process.env, HOME: dir } });
    expect(JSON.parse(out)).toEqual(['function', 1, 'mine']);
  }, 120000);

  it('finds a package for ES modules only from CommonJS', () => {
    const script = [
      `const { validateToolInstall } = require(${JSON.stringify(path.join(PKG_ROOT, 'dist', 'tools', 'registry', 'index.js'))});`,
      `require(${JSON.stringify(path.join(PKG_ROOT, 'dist', 'tools', 'tools.js'))}).registerBuiltinTools();`,
      `validateToolInstall('bedrock-code-interpreter').then(({ installed }) => console.log(installed));`,
    ].join('\n');
    expect(execFileSync(process.execPath, ['-e', script], { encoding: 'utf8' }).trim()).toBe('true');
    const built = fs.readFileSync(path.join(PKG_ROOT, 'dist', 'tools', 'builtins', 'bedrock-agentcore.js'), 'utf8');
    expect(built).toContain("import('bedrock-agentcore/code-interpreter')");
  }, 60000);

  describe('bundled by esbuild in an app without any optional package', () => {
    let app: string;

    beforeAll(() => {
      app = fs.mkdtempSync(path.join(os.tmpdir(), 'praison-bundle-'));
      const modules = path.join(app, 'node_modules');
      fs.mkdirSync(path.join(modules, 'praisonai'), { recursive: true });
      fs.copyFileSync(path.join(PKG_ROOT, 'package.json'), path.join(modules, 'praisonai', 'package.json'));
      fs.cpSync(path.join(PKG_ROOT, 'dist'), path.join(modules, 'praisonai', 'dist'), { recursive: true });
      const { dependencies } = JSON.parse(fs.readFileSync(path.join(PKG_ROOT, 'package.json'), 'utf8'));
      for (const name of Object.keys(dependencies)) {
        fs.mkdirSync(path.dirname(path.join(modules, name)), { recursive: true });
        fs.symlinkSync(fs.realpathSync(path.join(PKG_ROOT, 'node_modules', name)), path.join(modules, name), 'junction');
      }
      // One extra that is installed: a bundler must still take it in.
      fs.mkdirSync(path.join(modules, 'pg'));
      fs.writeFileSync(path.join(modules, 'pg', 'index.js'),
        "exports.Pool = class { on() {} query() { throw new Error('BUNDLED_PG'); } };");
    });

    afterAll(() => fs.rmSync(app, { recursive: true, force: true }));

    const use = [
      `const audio = new AudioAgent({ verbose: false, provider: 'deepgram' }).speak('hi').catch((e) => e.message);`,
      `const pg = createPostgresTool({ connectionUrl: 'x' }).catch((e) => e.message);`,
      `Promise.all([audio, pg]).then((seen) => console.log(JSON.stringify([VERSION, ...seen])));`,
    ].join('\n');

    it.each([
      ['import', `import { AudioAgent, createPostgresTool, VERSION } from 'praisonai';\n${use}`],
      ['require', `const { AudioAgent, createPostgresTool, VERSION } = require('praisonai');\n${use}`],
    ])('%s: builds to CommonJS, starts, and names what to install', (name, code) => {
      const entry = path.join(app, `${name}.js`);
      const outfile = path.join(app, 'out', `${name}.cjs`);
      fs.writeFileSync(entry, code);
      esbuild.buildSync({ entryPoints: [entry], bundle: true, platform: 'node', format: 'cjs', outfile, logLevel: 'silent' });
      fs.renameSync(path.join(app, 'node_modules'), path.join(app, 'gone'));
      try {
        const out = execFileSync(process.execPath, [outfile], { cwd: app, encoding: 'utf8', env: { ...process.env, HOME: app } });
        const [version, audio, pg] = JSON.parse(out.trim().split('\n').pop()!);
        expect(version).toMatch(/^\d+\.\d+\.\d+/);
        expect(audio).toContain('npm install ai @ai-sdk/deepgram');
        expect(pg).toContain('BUNDLED_PG');
      } finally {
        fs.renameSync(path.join(app, 'gone'), path.join(app, 'node_modules'));
      }
    }, 120000);
  });

  it('passes the cases of tests/runtimes in both module formats', () => {
    // Here too, and not only from scripts/check-package.mjs: what they check, the source does not show.
    const app = fs.mkdtempSync(path.join(os.tmpdir(), 'praison-cases-'));
    try {
      fs.cpSync(path.join(PKG_ROOT, 'tests', 'runtimes'), app, { recursive: true });
      fs.mkdirSync(path.join(app, 'node_modules'));
      fs.symlinkSync(PKG_ROOT, path.join(app, 'node_modules', 'praisonai'), 'junction');
      const { NODE_TEST_CONTEXT: _, ...env } = process.env;
      const { status, stdout } = spawnSync(process.execPath, ['--test', '--test-reporter=tap', 'esm.mjs', 'commonjs.cjs'],
        { cwd: app, encoding: 'utf8', env: { ...env, HOME: app } });
      expect(stdout.match(/^not ok .*/gm) ?? []).toEqual([]);
      expect(status).toBe(0);
    } finally {
      fs.rmSync(app, { recursive: true });
    }
  }, 120000);

  it('an Agent does not take the installed AI SDK into a bundle', async () => {
    // It could not use it there: the provider packages are looked up at run time.
    const { metafile } = await esbuild.build({
      stdin: { contents: `export { Agent } from './core.js';`, resolveDir: ESM_DIR },
      // A minifier writes constants into `import()`, which takes the package in again.
      minify: true,
      bundle: true, platform: 'node', format: 'esm', write: false, metafile: true, logLevel: 'silent',
    });
    const files = Object.keys(metafile.inputs);
    expect(files.some((file) => file.includes('node_modules/openai/'))).toBe(true);
    expect(files.filter((file) => /node_modules\/(ai|@ai-sdk)\//.test(file))).toEqual([]);
  });

  it('leaves the AI SDK imports with a computed name to Node in a webpack or Next.js build', () => {
    // Without the comment webpack puts "Cannot find module" in their place, and
    // `llm: 'groq/...'` asks to install packages that are installed.
    const files = fs.readdirSync(path.join(ESM_DIR, 'llm'), { recursive: true }) as string[];
    const computed = files.filter((file) => file.endsWith('.js')).flatMap((file) =>
      fs.readFileSync(path.join(ESM_DIR, 'llm', file), 'utf8').match(/(await|return) import\((?!['"]).*/g) ?? []);
    expect(computed.length).toBeGreaterThan(3);
    expect(computed.filter((line) => !line.includes('/* webpackIgnore: true */ /* turbopackIgnore: true */'))).toEqual([]);
  });

  it('resolves documented deep-import subpaths under native ESM', () => {
    // The exports map must not hide public subpaths documented in JSDoc
    // (praisonai/ai, praisonai/tools, praisonai/integrations/*). Resolve them via
    // the built ESM files directly (the published paths those subpaths map to).
    const subpaths = [
      path.join(ESM_DIR, 'ai', 'index.js'),
      path.join(ESM_DIR, 'tools', 'index.js'),
      path.join(ESM_DIR, 'integrations', 'slack.js'),
    ];
    const script = subpaths
      .map((p) => `await import(${JSON.stringify(pathToFileURL(p).href)});`)
      .concat([`console.log('SUBPATHS_OK');`])
      .join('\n');

    const scriptFile = path.join(
      fs.mkdtempSync(path.join(os.tmpdir(), 'praison-subpath-')),
      'load.mjs'
    );
    fs.writeFileSync(scriptFile, script);

    const out = execFileSync(process.execPath, [scriptFile], {
      cwd: PKG_ROOT,
      encoding: 'utf8',
    });
    expect(out).toContain('SUBPATHS_OK');
  }, 120000);

  it('does not load the MCP SDK, the XML parser or axios when the package is required', () => {
    // These only serve MCP connections and arXiv search, and load on first use.
    // One static import on the root import path would quietly undo that.
    const script = [
      `require(${JSON.stringify(path.join(PKG_ROOT, 'dist', 'index.js'))});`,
      'const heavy = Object.keys(require.cache).filter((k) =>',
      // Compare with forward slashes so the check also holds on Windows paths.
      "  /node_modules\\/(@modelcontextprotocol\\/sdk|fast-xml-parser|axios)\\//.test(k.split(String.fromCharCode(92)).join('/')));",
      'process.stdout.write(JSON.stringify(heavy));',
    ].join('\n');
    const out = execFileSync(process.execPath, ['-e', script], { cwd: os.tmpdir(), encoding: 'utf8' });
    expect(JSON.parse(out)).toEqual([]);

    // The ESM build keeps them behind dynamic import() too.
    for (const rel of ['tools/mcp.js', 'tools/mcpSse.js', 'tools/mcpHttpStreaming.js', 'tools/arxivTools.js']) {
      const code = fs.readFileSync(path.join(ESM_DIR, rel), 'utf8');
      expect(code).not.toMatch(/^import\s+(?!type\b)[^;]*from\s+['"](@modelcontextprotocol\/sdk|fast-xml-parser|axios)/m);
    }
  });
});

/**
 * The published `praisonai/mobile` entry must be buildable for the WebView floor
 * the mobile app declares (Android minSdkVersion 26 => Chrome 58). `npm test`
 * runs in Node, where nothing else would notice.
 */
describe('praisonai/mobile entry', () => {
  it('bundles dist/esm/mobile.js for chrome58 (scripts/webview-gate.mjs floor check)', () => {
    // The gate owns the esbuild configuration (browser platform, bare specifiers
    // external) and the floor target; run it rather than restate it. It exits
    // non-zero on any failure, which execFileSync turns into a thrown error
    // carrying esbuild's own diagnosis (file:line of the top-level await).
    const out = execFileSync(process.execPath, ['scripts/webview-gate.mjs'], {
      cwd: PKG_ROOT,
      encoding: 'utf8',
    });
    expect(out).toContain('OK   dist/esm/mobile.js: bundles for chrome58');
    expect(out).toContain('OK   dist/esm/mobile.js: loadable in a webview');
  }, 120000);

  it('is checked also when the path of the script has backslashes, as on Windows', () => {
    const gate = pathToFileURL(path.join(PKG_ROOT, 'scripts/webview-gate.mjs')).href;
    // In a folder without the package, so that it stops at the first entry.
    const { stdout, status } = spawnSync(process.execPath, ['--input-type=module', '-e', 'await import(process.argv[2])', 'C:\\sdk\\scripts\\webview-gate.mjs', gate], {
      cwd: os.tmpdir(),
      encoding: 'utf8',
    });
    expect(stdout).toContain('dist/ is not built');
    expect(status).not.toBe(0);
  }, 60000);
});
