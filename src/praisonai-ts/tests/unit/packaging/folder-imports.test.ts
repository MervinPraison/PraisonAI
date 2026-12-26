/**
 * Every source folder with an index file must import as `praisonai/<folder>`,
 * the form the docs use, and not only as `praisonai/<folder>/index`.
 *
 * The check builds a stand-in for the installed package: the real package.json
 * over tiny files laid out exactly as the build lays them out. Node's own
 * resolver (ESM and CommonJS) and TypeScript's resolver then answer, so no
 * build is needed and a folder added later is covered on the day it is added.
 */

import { execFileSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import * as ts from 'typescript';

const PKG_ROOT = path.resolve(__dirname, '..', '..', '..');
const SRC = path.join(PKG_ROOT, 'src');

/** Source files as extensionless paths relative to src/, with forward slashes. */
function sourceModules(dir = SRC): string[] {
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) return sourceModules(full);
    if (!/\.tsx?$/.test(entry.name) || entry.name.endsWith('.d.ts')) return [];
    return [path.relative(SRC, full).split(path.sep).join('/').replace(/\.tsx?$/, '')];
  });
}

const modules = sourceModules();
const folders = modules
  .filter((m) => m.endsWith('/index'))
  .map((m) => m.slice(0, -'/index'.length))
  .sort();

/** Import paths that worked before folder imports did, and must keep working. */
const OTHER_PATHS = ['llm/index', 'llm/embeddings', 'agent/simple', 'integrations/slack', 'core', 'mobile'];

const subpaths = [...folders, ...OTHER_PATHS];

describe('folder imports', () => {
  let app: string;
  let dist: string;

  beforeAll(() => {
    app = fs.realpathSync.native(fs.mkdtempSync(path.join(os.tmpdir(), 'praison-folders-')));
    const pkg = path.join(app, 'node_modules', 'praisonai');
    dist = path.join(pkg, 'dist');
    for (const m of modules) {
      // Each file exports its own address, so an import shows which one it got.
      for (const [file, code] of [
        [`${m}.js`, `module.exports = require('url').pathToFileURL(__filename).href;`],
        [`${m}.d.ts`, 'export {};'],
        [`esm/${m}.js`, 'export default import.meta.url;'],
        [`esm/${m}.d.ts`, 'export {};'],
      ]) {
        fs.mkdirSync(path.dirname(path.join(dist, file)), { recursive: true });
        fs.writeFileSync(path.join(dist, file), code);
      }
    }
    fs.writeFileSync(path.join(dist, 'esm', 'package.json'), '{"type":"module"}');
    fs.copyFileSync(path.join(PKG_ROOT, 'package.json'), path.join(pkg, 'package.json'));
  });

  afterAll(() => fs.rmSync(app, { recursive: true, force: true }));

  /** Resolve every subpath in one child process; returns path or error code. */
  function resolveInNode(file: string, code: string): Record<string, string> {
    const script = path.join(app, file);
    fs.writeFileSync(script, code);
    return JSON.parse(execFileSync(process.execPath, [script, JSON.stringify(subpaths)], { encoding: 'utf8' }));
  }

  /** TypeScript writes a path with forward slashes, on Windows too. */
  const native = (file?: string) => file && path.normalize(file);

  /** The file each subpath should give, under dist/ or dist/esm/. */
  function expected(base: string, ext: string): Record<string, string> {
    return Object.fromEntries(
      subpaths.map((s) => [s, path.join(base, folders.includes(s) ? `${s}/index${ext}` : `${s}${ext}`)])
    );
  }

  it('finds the folders to check', () => {
    expect(folders).toEqual(expect.arrayContaining(['ai', 'llm', 'observability', 'tools']));
    expect(folders.length).toBeGreaterThanOrEqual(46);
  });

  it('resolve with import', () => {
    const got = resolveInNode(
      'resolve.mjs',
      `import { fileURLToPath } from 'url';
       const out = {};
       for (const s of JSON.parse(process.argv[2])) {
         try {
           out[s] = fileURLToPath((await import('praisonai/' + s)).default);
         } catch (e) { out[s] = e.code ?? String(e); }
       }
       console.log(JSON.stringify(out));`
    );
    expect(got).toEqual(expected(path.join(dist, 'esm'), '.js'));
  });

  it('resolve with require', () => {
    const got = resolveInNode(
      'resolve.cjs',
      `const out = {};
       for (const s of JSON.parse(process.argv[2])) {
         try { out[s] = require.resolve('praisonai/' + s); } catch (e) { out[s] = e.code; }
       }
       console.log(JSON.stringify(out));`
    );
    expect(got).toEqual(expected(dist, '.js'));
  });

  // node10 is what `tsc` uses for a CommonJS project that sets nothing else. It
  // does not read "exports", so it depends on "typesVersions".
  // Each format gets the types of the file it loads.
  it.each([
    ['node10', ts.ModuleResolutionKind.Node10, ts.ModuleKind.CommonJS, undefined, ''],
    ['node16 (require)', ts.ModuleResolutionKind.Node16, ts.ModuleKind.Node16, ts.ModuleKind.CommonJS, ''],
    ['node16 (import)', ts.ModuleResolutionKind.Node16, ts.ModuleKind.Node16, ts.ModuleKind.ESNext, 'esm'],
    ['bundler', ts.ModuleResolutionKind.Bundler, ts.ModuleKind.ESNext, undefined, 'esm'],
  ] as const)('resolve in TypeScript with moduleResolution %s', (_name, moduleResolution, module, mode, folder) => {
    const find = (id: string) =>
      native(ts.resolveModuleName(id, path.join(app, 'main.ts'), { moduleResolution, module }, ts.sys, undefined, undefined, mode)
        .resolvedModule?.resolvedFileName);
    const got = Object.fromEntries(subpaths.map((s) => [s, find(`praisonai/${s}`)]));
    expect(got).toEqual(expected(path.join(dist, folder), '.d.ts'));
    expect(find('praisonai')).toBe(path.join(dist, folder, 'index.d.ts'));
  });

  it('keep the paths into the package that node10 projects could already import', () => {
    const options = { moduleResolution: ts.ModuleResolutionKind.Node10, resolveJsonModule: true };
    const find = (id: string) =>
      native(ts.resolveModuleName(id, path.join(app, 'main.ts'), options, ts.sys).resolvedModule?.resolvedFileName);
    expect(find('praisonai/package.json')).toBe(path.join(dist, '..', 'package.json'));
    expect(find('praisonai/dist/agent')).toBe(path.join(dist, 'agent', 'index.d.ts'));
    expect(find('praisonai/dist/agent/simple')).toBe(path.join(dist, 'agent', 'simple.d.ts'));
  });
});
