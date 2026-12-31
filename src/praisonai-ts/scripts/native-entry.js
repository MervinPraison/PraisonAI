// Writes dist/mobile.native.js: `praisonai/mobile` as one file for React Native.
//
// Its bundler, Metro, refuses a whole package over one `import(name)` with a
// computed name, and over an optional package that is not installed. The SDK
// has both, on paths that a phone never takes. In this file they are ordinary
// errors at the moment such a path is taken.

const fs = require('fs');
const path = require('path');
const esbuild = require('esbuild');

const ROOT = path.join(__dirname, '..');
const { dependencies } = require('../package.json');

const packageOf = (name) => name.split('/').slice(0, name.startsWith('@') ? 2 : 1).join('/');

const ABSENT = `function __absent(name) {
  throw Object.assign(new Error("Cannot find module '" + name + "': praisonai/mobile leaves it out in React Native"), { code: 'MODULE_NOT_FOUND' });
}`;

const onlyDependencies = {
  name: 'only-dependencies',
  setup(build) {
    // The entry is a file, also when Windows writes it as `C:\...`.
    build.onResolve({ filter: /^[^./]/ }, ({ path: name, kind }) => (kind === 'entry-point' ? undefined
      : packageOf(name) in dependencies ? { path: name, external: true } : { path: name, namespace: 'absent' }));
    build.onLoad({ filter: /.*/, namespace: 'absent' }, ({ path: name }) => ({ contents: `__absent(${JSON.stringify(name)});` }));
  },
};

async function buildNativeEntry(
  outfile = path.join(ROOT, 'dist', 'mobile.native.js'),
  entry = path.join(ROOT, 'dist', 'esm', 'mobile.js'),
) {
  const { outputFiles: [{ text }] } = await esbuild.build({
    entryPoints: [entry],
    bundle: true,
    write: false,
    platform: 'browser',
    format: 'cjs',
    target: 'es2020',
    // `import(x)` becomes `Promise.resolve().then(() => require(x))`.
    supported: { 'dynamic-import': false },
    logLevel: 'warning',
    minify: true,
    // Error and class names are read at run time.
    keepNames: true,
    banner: { js: ABSENT },
    plugins: [onlyDependencies],
  });
  // Metro works out what it can of a computed name, and then wants the package.
  fs.writeFileSync(outfile, text.replace(/(?<![.\w])require\((?!["'])/g, '__absent('));
}

module.exports = { buildNativeEntry, onlyDependencies };
