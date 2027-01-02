// Finishes dist/esm after esm-shim.js, for tools that read the package instead
// of running it:
//   1. dist/esm/*.d.ts get the file names TypeScript needs for ES modules
//      ('./x' becomes './x.js' or './x/index.js'), so the `import` types in
//      package.json can point at them.
//      Most of them only point at the same file in dist, so that the package does
//      not hold every declaration twice. The ones that name types of `openai` or
//      the MCP SDK are whole: those packages have separate types for `import`.
//      After `build:esm` alone there is no dist to point at, and all are whole.
//   2. Declarations lose the docs of private members, which nobody can use.
//   3. dist/esm/package.json repeats `sideEffects` and `browser` from the root.
//      Bundlers read the package.json nearest to a file, which is this one: on
//      the root alone, both would do nothing for `import`.
//   4. native-entry.js writes `praisonai/mobile` for React Native.

const fs = require('fs');
const path = require('path');
const { builtinModules } = require('module');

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

const withoutComments = (code) => code.replace(/\/\*[\s\S]*?\*\//g, '');

/** Takes out the comments of `private x;`, in a declaration file. */
const withoutPrivateDocs = (code) =>
  code.replace(/^[ \t]*\/\*\*(?:(?!\*\/)[\s\S])*\*\/\n(?=[ \t]*(?:static |readonly )*private )/gm, '');

/** Drops leading indentation from declaration lines while keeping template literals intact. */
function compactDeclaration(code) {
  let out = '';
  let state = 'code';
  let atLineStart = true;
  const braceStack = [];
  for (let i = 0; i < code.length; i++) {
    const ch = code[i];
    const next = code[i + 1];
    if (atLineStart && state !== 'template' && (ch === ' ' || ch === '\t')) continue;
    atLineStart = ch === '\n';
    if (state === 'code') {
      if (ch === '/' && next === '/') { state = 'line'; out += '//'; i++; continue; }
      if (ch === '/' && next === '*') { state = 'block'; out += '/*'; i++; continue; }
      if (ch === "'") state = 'single';
      else if (ch === '"') state = 'double';
      else if (ch === '`') state = 'template';
      else if (ch === '{' && braceStack.length) braceStack[braceStack.length - 1]++;
      else if (ch === '}' && braceStack.length && --braceStack[braceStack.length - 1] === 0) {
        braceStack.pop();
        state = 'template';
      }
    } else if (state === 'line') {
      if (ch === '\n') state = 'code';
    } else if (state === 'block') {
      if (ch === '*' && next === '/') { state = 'code'; out += '*/'; i++; continue; }
    } else if (state === 'single' || state === 'double') {
      if (ch === '\\' && next !== undefined) { out += ch + next; i++; atLineStart = next === '\n'; continue; }
      if (ch === (state === 'single' ? "'" : '"') || ch === '\n') state = 'code';
    } else if (state === 'template') {
      if (ch === '\\' && next !== undefined) { out += ch + next; i++; atLineStart = next === '\n'; continue; }
      if (ch === '$' && next === '{') { braceStack.push(1); state = 'code'; out += '${'; i++; continue; }
      if (ch === '`') state = 'code';
    }
    out += ch;
  }
  return out;
}

/**
 * The declaration files that may hand on the types of dist: nothing that they
 * reach comes from another package, and a default export also has a name, because
 * `default` means something else in CommonJS.
 *
 * @param files - path in dist/esm to its text
 * @returns path to the name of its default export, or undefined
 */
function sharedDeclarations(files) {
  const reached = new Map();
  const whole = new Set();
  const defaults = new Map();
  for (const [file, text] of files) {
    const code = withoutComments(text);
    const specs = [...code.matchAll(/(?:\bfrom\s*|\bimport\s*\(\s*|\bimport\s+|\bdeclare module\s+)(['"])([^'"]+)\1/g)].map((match) => match[2]);
    reached.set(file, specs.filter((spec) => /^\./.test(spec)).map((spec) => path.posix.join(path.posix.dirname(file), spec).replace(/\.js$/, '.d.ts')));
    if (specs.some((spec) => !/^\./.test(spec) && !builtinModules.includes(spec.replace(/^node:/, '')))
      || !/^export /m.test(code) || /\bexport =|\bas default\b|\bdefault as\b|\{ default \}|\bdeclare (?:global|module)\b/.test(code)) whole.add(file);
    const [, main] = code.match(/^export default (.*);$/m) ?? [];
    if (main && !new RegExp(`^export (?:declare )?(?:abstract )?(?:class|const|function) ${main}\\b`, 'm').test(code)) whole.add(file);
    defaults.set(file, main);
  }
  for (let before = -1; before !== whole.size;) {
    before = whole.size;
    for (const [file, others] of reached) if (others.some((other) => whole.has(other) || !files.has(other))) whole.add(file);
  }
  return new Map([...defaults].filter(([file]) => !whole.has(file)));
}

/** What dist/esm/package.json says, for the root manifest `pkg`. */
const esmManifest = ({ sideEffects, browser }) => ({ type: 'module', sideEffects, browser });

function main() {
  const files = new Map();
  const hasCommonJs = fs.existsSync(path.join(ROOT, 'dist', 'index.d.ts'));
  for (const name of fs.readdirSync(ESM_DIR, { recursive: true })) {
    if (!name.endsWith('.d.ts')) continue;
    const file = path.join(ESM_DIR, name);
    files.set(name.split(path.sep).join('/'), withoutPrivateDocs(rewriteDeclaration(fs.readFileSync(file, 'utf8'), path.dirname(file))));
    if (!hasCommonJs) continue;
    const twin = path.join(ROOT, 'dist', name);
    fs.writeFileSync(twin, compactDeclaration(withoutPrivateDocs(fs.readFileSync(twin, 'utf8'))));
  }
  const shared = hasCommonJs ? sharedDeclarations(files) : new Map();
  for (const [name, code] of files) {
    if (shared.has(name)) {
      const mainExport = shared.get(name);
      const twin = path.posix.relative(path.posix.dirname(`esm/${name}`), name).replace(/\.d\.ts$/, '.js');
      fs.writeFileSync(path.join(ESM_DIR, name), `export * from '${twin}';\n${mainExport ? `export { ${mainExport} as default } from '${twin}';\n` : ''}`);
    } else {
      fs.writeFileSync(path.join(ESM_DIR, name), compactDeclaration(code));
    }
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

module.exports = { rewriteDeclaration, sharedDeclarations, withoutPrivateDocs, compactDeclaration, esmManifest };
