// Writes dist/index.js and dist/core.js, so that `require('praisonai')` loads only
// what is used of it: each name loads the module that makes it when the name is read, so
// `const { Agent } = require('praisonai')` loads 100 files, not all 400.
// They can be redefined, as in the file that tsc writes: `jest.spyOn(praisonai, 'Agent', 'get')` does that.
// (An ES module cannot do this: its names must exist before it runs. See join-esm.js.)

const fs = require('fs');
const path = require('path');
const ts = require('typescript');

/**
 * @param dist - the build, with src/index.ts still as tsc wrote it in dist/esm/index.js
 * @param entry - 'index.js' or 'core.js'
 * @param modules - each module's `names`, by its path in dist and in dist/esm
 */
function writeLazyIndex(dist, entry, modules) {
  const { names } = modules.get(entry);
  const lines = indexSources(path.join(dist, 'esm'), entry, modules).map(([target, list]) =>
    `from(() => require('./${target}'), '${list.map(([there, here]) => (there === here ? there : `${there}:${here}`)).join(' ')}');`);
  // The last line never runs. Node and bundlers read the names of a CommonJS file from its text, and know this form.
  fs.writeFileSync(path.join(dist, entry), `'use strict';
Object.defineProperty(exports, '__esModule', { value: true });
const from = (load, names) => names.split(' ').forEach((entry) => {
const [there, here = there] = entry.split(':');
Object.defineProperty(exports, here, { enumerable: true, configurable: true, get: () => load()[there] });
});
${lines.join('\n')}
0 && (module.exports = { ${names.join(', ')} });
`);
}

/** For each module, the names of `entry` that are made there: [name there, name here]. Folders' index.js files are passed by. */
function indexSources(root, entry, modules) {
  const handedOn = new Map();
  const readHandedOn = (file) => {
    if (!handedOn.has(file)) handedOn.set(file, exportsFrom(fs.readFileSync(path.join(root, file), 'utf8'), file));
    return handedOn.get(file);
  };
  const origin = (file, name) => {
    const { named, own, stars } = readHandedOn(file);
    const next = named.get(name);
    if (next) return origin(next.file, next.name);
    const star = name !== 'default' && stars.find((target) => modules.get(target)?.names.includes(name));
    return star && !own.has(name) ? origin(star, name) : [file, name];
  };
  const sources = new Map();
  for (const name of modules.get(entry).names) {
    const [file, there] = origin(entry, name);
    if (file === entry) throw new Error(`lazy-index: ${entry} may only hand on names, and makes ${name} itself`);
    sources.set(file, [...(sources.get(file) ?? []), [there, name]]);
  }
  return [...sources];
}

/** What an ES module gets from others and exports: `named`, `export * from` and the names it makes itself. */
function exportsFrom(code, file) {
  const named = new Map();
  const own = new Set();
  const stars = [];
  const imported = new Map();
  const at = (node) => {
    const spec = node.moduleSpecifier?.text;
    return /^\./.test(spec ?? '') ? path.posix.join(path.posix.dirname(file), spec) : undefined;
  };
  const { statements } = ts.createSourceFile(file, code, ts.ScriptTarget.Latest, true, ts.ScriptKind.JS);
  for (const node of statements) {
    const list = ts.isImportDeclaration(node) && at(node) && node.importClause?.namedBindings;
    if (list && ts.isNamedImports(list)) list.elements.forEach((e) => imported.set(e.name.text, { file: at(node), name: (e.propertyName ?? e.name).text }));
  }
  for (const node of statements) {
    if (ts.isExportDeclaration(node)) {
      if (!node.exportClause) stars.push(at(node));
      else if (ts.isNamespaceExport(node.exportClause)) own.add(node.exportClause.name.text);
      else {
        for (const e of node.exportClause.elements) {
          const name = (e.propertyName ?? e.name).text;
          const from = node.moduleSpecifier ? at(node) && { file: at(node), name } : imported.get(name);
          if (from) named.set(e.name.text, from);
          else own.add(e.name.text);
        }
      }
    } else if (node.modifiers?.some((m) => m.kind === ts.SyntaxKind.ExportKeyword)) {
      (node.declarationList?.declarations ?? [node]).forEach((d) => own.add(d.name?.text ?? 'default'));
    }
  }
  return { named, own, stars };
}

module.exports = { writeLazyIndex };
