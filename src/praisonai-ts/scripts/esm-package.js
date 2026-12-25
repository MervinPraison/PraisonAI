// Finishes dist/esm after esm-shim.js, for tools that read the package instead
// of running it:
//   1. dist/esm/*.d.ts get the file names TypeScript needs for ES modules
//      ('./x' becomes './x.js' or './x/index.js'), so the `import` types in
//      package.json can point at them.
//   2. dist/esm/package.json repeats `sideEffects` and `browser` from the root.
//      Bundlers read the package.json nearest to a file, which is this one: on
//      the root alone, both would do nothing for `import`.
//   3. native-entry.js writes `praisonai/mobile` for React Native.

const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..');
const ESM_DIR = path.join(ROOT, 'dist', 'esm');

function resolveSpecifier(fileDir, spec) {
  if (/\.(js|json)$/.test(spec)) return spec;
  const target = path.resolve(fileDir, spec);
  if (fs.existsSync(`${target}.d.ts`)) return `${spec}.js`;
  if (fs.existsSync(path.join(target, 'index.d.ts'))) return `${spec.replace(/\/$/, '')}/index.js`;
  return spec;
}

/** Give the relative imports of a declaration file their file names. */
function rewriteDeclaration(code, fileDir) {
  return code.replace(
    /(\bfrom\s*|\bimport\s*\(\s*|\bimport\s+|\bdeclare module\s+)(['"])(\.{1,2}(?:\/[^'"]*)?)\2/g,
    (_, before, quote, spec) => `${before}${quote}${resolveSpecifier(fileDir, spec)}${quote}`
  );
}

/** What dist/esm/package.json says, for the root manifest `pkg`. */
const esmManifest = ({ sideEffects, browser }) => ({ type: 'module', sideEffects, browser });

function main() {
  for (const name of fs.readdirSync(ESM_DIR, { recursive: true })) {
    if (!name.endsWith('.d.ts')) continue;
    const file = path.join(ESM_DIR, name);
    const code = fs.readFileSync(file, 'utf8');
    const out = rewriteDeclaration(code, path.dirname(file));
    if (out !== code) fs.writeFileSync(file, out);
  }
  const manifest = esmManifest(require('../package.json'));
  fs.writeFileSync(path.join(ESM_DIR, 'package.json'), JSON.stringify(manifest, null, 2) + '\n');
}

if (require.main === module) {
  main();
  require('./native-entry').buildNativeEntry().catch((error) => {
    console.error(error);
    process.exit(1);
  });
}

module.exports = { rewriteDeclaration, esmManifest };
