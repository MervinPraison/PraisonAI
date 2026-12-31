/**
 * Checks what a user gets from `npm install praisonai`: builds, packs, installs
 * the tarball in an empty project, runs an agent, a tool and a team there as
 * ESM and as CommonJS, and measures how heavy it is.
 *
 *   node scripts/check-package.mjs            # fails when over tests/runtimes/limits.json
 *   node scripts/check-package.mjs --write    # sets new limits, a little above what was measured
 *   node scripts/check-package.mjs --app DIR  # keeps the project in DIR (must not exist)
 *   node scripts/check-package.mjs --no-limits  # shows the sizes, and never fails because of them
 *
 * Then, for another Node version: `node --test esm.mjs commonjs.cjs` in DIR.
 */
import { execFileSync } from 'node:child_process';
import { cpSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';
import { build } from 'esbuild';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const limitsFile = join(root, 'tests', 'runtimes', 'limits.json');
const appArg = process.argv.indexOf('--app');
const app = appArg > 0 ? resolve(process.argv[appArg + 1]) : mkdtempSync(join(tmpdir(), 'praisonai-package-'));
if (appArg > 0) mkdirSync(app);

const run = (command, args, options = {}) =>
  execFileSync(command, args, { cwd: app, encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'], ...options });
// Node does not start `npm.cmd` without a shell, so on Windows it runs the npm that came with it.
const npm = (args, options) => (process.platform === 'win32'
  ? run(process.execPath, [join(dirname(process.execPath), 'node_modules', 'npm', 'bin', 'npm-cli.js'), ...args], options)
  : run('npm', args, options));

function sizeOf(path) {
  const info = statSync(path);
  if (!info.isDirectory()) return info.size;
  return readdirSync(path, { withFileTypes: true })
    .filter((entry) => !entry.isSymbolicLink())
    .reduce((sum, entry) => sum + sizeOf(join(path, entry.name)), 0);
}

/**
 * Gzipped size of an app that uses only `Agent`. Packages that are not installed stay out, as they do for a user.
 *
 * `start` counts what a web page loads before the first turn when its bundler splits the code: everything but
 * what an `import()` brings in. Those imports are left out here instead of using esbuild's own `splitting`,
 * which keeps every file that any other part of the package could load, and so counts code nobody downloads at
 * the start. Rolldown splits as a user's bundler does and agrees to 3% on the code; the many small files it
 * writes add about 10% when each is compressed by itself.
 */
async function bundleSize(from, { start = false } = {}) {
  const result = await build({
    stdin: { contents: `export { Agent } from '${from}';`, resolveDir: app },
    bundle: true, minify: true, write: false, platform: 'node', format: 'esm', logLevel: 'error',
    plugins: [{
      name: 'leave-out-missing-packages',
      setup({ onResolve, resolve: find }) {
        onResolve({ filter: /.*/ }, ({ path, kind }) => (start && kind === 'dynamic-import' ? { path, external: true } : undefined));
        onResolve({ filter: /^[^./]/ }, async ({ path, pluginData, ...from }) => {
          if (pluginData === 'checked') return undefined;
          const found = await find(path, { ...from, pluginData: 'checked' });
          return found.errors.length ? { path, external: true } : found;
        });
      },
    }],
  });
  return gzipSync(result.outputFiles[0].contents).length;
}

const kB = (bytes) => Math.round(bytes / 1000);
const MB = (bytes) => Math.round(bytes / 1e5) / 10;

try {
  // npm always runs `prepare`, the build, first; its output comes before the JSON.
  const output = npm(['pack', '--json', '--pack-destination', app], { cwd: root });
  const [packed] = JSON.parse(output.slice(output.search(/^\[$/m)));
  writeFileSync(join(app, 'package.json'), '{"private":true}');
  npm(['install', `./${packed.filename}`, '--ignore-scripts', '--no-audit', '--no-fund', '--loglevel=error']);
  cpSync(join(root, 'tests', 'runtimes'), app, { recursive: true });
  process.stdout.write(run(process.execPath, ['--test', '--test-reporter=spec', 'esm.mjs', 'commonjs.cjs']));
  process.stdout.write(run(process.execPath, [join(root, 'tests/types/compile.mjs'), join(app, 'node_modules/praisonai')]));

  const lock = JSON.parse(readFileSync(join(app, 'node_modules', '.package-lock.json'), 'utf8'));
  const measured = {
    'tarball kB': kB(packed.size),
    'unpacked kB': kB(packed.unpackedSize),
    'install MB': MB(sizeOf(join(app, 'node_modules'))),
    'installed packages': Object.keys(lock.packages).length,
    'files loaded by import': Number(run(process.execPath, ['count-modules.mjs', 'import'])),
    'files loaded by import of praisonai/core': Number(run(process.execPath, ['count-modules.mjs', 'import', 'praisonai/core'])),
    'files loaded by require': Number(run(process.execPath, ['count-modules.mjs', 'require'])),
    'start of praisonai, gzip kB': kB(await bundleSize('praisonai', { start: true })),
    'bundle of praisonai, gzip kB': kB(await bundleSize('praisonai')),
    'bundle of praisonai/core, gzip kB': kB(await bundleSize('praisonai/core')),
    'bundle of praisonai/mobile, gzip kB': kB(await bundleSize('praisonai/mobile')),
  };

  if (process.argv.includes('--write')) {
    // Other people's packages grow between our releases, so the installed size gets more room.
    const limits = Object.fromEntries(Object.entries(measured).map(([name, value]) =>
      [name, Math.ceil(value * (name.startsWith('install') ? 1.15 : 1.03))]));
    writeFileSync(limitsFile, `${JSON.stringify(limits, null, 2)}\n`);
  }
  const limits = JSON.parse(readFileSync(limitsFile, 'utf8'));
  const over = Object.keys(measured).filter((name) => !(measured[name] <= limits[name]));
  console.table(Object.fromEntries(Object.entries(measured).map(([name, value]) =>
    [name, { measured: value, limit: limits[name], ok: over.includes(name) ? 'NO' : 'yes' }])));
  if (over.length > 0 && !process.argv.includes('--no-limits')) {
    console.error(`Heavier than allowed: ${over.join(', ')}.`);
    console.error('Load or install less. If the growth is worth it, raise the limit in tests/runtimes/limits.json and say why.');
    process.exitCode = 1;
  }
} finally {
  if (appArg < 0) rmSync(app, { recursive: true, force: true });
}
