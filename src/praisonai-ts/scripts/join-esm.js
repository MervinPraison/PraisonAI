// The last step of the build: puts the modules that `import 'praisonai'` always
// loads into three files. Node spends most of an import on finding and linking
// files: 400 of them took 110 ms, these take 60.
//
//   dist/esm/joined/agent.js  what `praisonai/mobile` loads: one agent, nothing of Node
//   dist/esm/joined/team.js   what `praisonai/core` loads besides
//   dist/esm/joined/rest.js   what `praisonai` loads besides
//
// Every module keeps its own path: its file now hands on the same names from the
// joined file. So `praisonai/tools/decorator` and `praisonai` still share one
// `FunctionTool`. A module that an agent loads with its first use stays in its
// own file, or that first use would load everything. So does a large module that
// nothing else has to be loaded for: to join it would save one file, 0.3 ms, and
// add its size to the download, which compresses the CommonJS twin beside it away.
//
// The CommonJS build stays in many files, with a lazy index: see lazy-index.js.

const fs = require('fs');
const path = require('path');
const esbuild = require('esbuild');
const ts = require('typescript');
const { stripComments } = require('./esm-shim');
const { writeLazyIndex } = require('./lazy-index');

/** Loads `../../${name}.js`, seen from its own place, for `loadNodeOnly('name')`. So it stays in that place. */
const LOADER = 'agent/features/node-only.js';
const loadedByName = (code) => [...code.matchAll(/\bloadNodeOnly\('([\w/-]+)'\)/g)].map((match) => `${match[1]}.js`);

/** From how many bytes a module is large. */
const LARGE = 7000;

const isRelative = (spec) => /^\.{1,2}\//.test(spec);
const slash = (file) => file.split(path.sep).join('/');
/** The import text for `file`, seen from the file `from`; both are relative to dist/esm. */
const specifier = (from, file) => slash(path.relative(path.dirname(from), file)).replace(/^(?!\.)/, './');

/** What each module loads at once (`now`) and with an import() (`later`), and the names it exports. */
async function readModules(root) {
  const files = fs.readdirSync(root, { recursive: true }).map(slash).filter((name) => name.endsWith('.js') && !name.startsWith('joined/'));
  const { metafile: { inputs, outputs } } = await esbuild.build({
    entryPoints: files.map((file) => path.join(root, file)),
    absWorkingDir: root, outdir: root, outbase: root, write: false, metafile: true,
    bundle: true, splitting: true, format: 'esm', platform: 'node', packages: 'external', logLevel: 'error', tsconfigRaw: {},
    plugins: [{
      name: 'leave-imports-for-later',
      setup: ({ onResolve }) => onResolve({ filter: /^\./ }, ({ path: spec, kind, resolveDir }) =>
        (kind === 'dynamic-import' ? { path: `./${slash(path.relative(root, path.resolve(resolveDir, spec)))}`, external: true } : undefined)),
    }],
  });
  const names = Object.fromEntries(Object.values(outputs).filter((o) => o.entryPoint).map((o) => [o.entryPoint, o.exports]));
  return new Map(files.map((file) => {
    const { imports } = inputs[file];
    return [file, {
      now: imports.filter((i) => i.kind !== 'dynamic-import' && !i.external).map((i) => i.path),
      later: [
        ...imports.filter((i) => i.kind === 'dynamic-import' && isRelative(i.path)).map((i) => i.path.slice(2)),
        ...loadedByName(fs.readFileSync(path.join(root, file), 'utf8')),
      ],
      names: names[file],
    }];
  }));
}

/** Everything that loading `file` loads, with or without what loads later. */
function reach(modules, file, withLater, seen = new Set()) {
  if (seen.has(file) || !modules.has(file)) return seen;
  seen.add(file);
  const { now, later } = modules.get(file);
  for (const next of withLater ? [...now, ...later] : now) reach(modules, next, withLater, seen);
  return seen;
}

const parse = (code) => ts.createSourceFile('x.js', code, ts.ScriptTarget.Latest, true, ts.ScriptKind.JS);

/** `export * from` a file outside the joined one gets its names, which esbuild would otherwise copy at run time. */
function nameStars(code, member, members, modules) {
  if (!/^export \* from/m.test(code)) return code;
  const taken = new Set();
  for (const node of parse(code).statements) {
    if (ts.isExportDeclaration(node)) node.exportClause?.elements?.forEach((e) => taken.add(e.name.text));
    else if (node.modifiers?.some((m) => m.kind === ts.SyntaxKind.ExportKeyword)) {
      (node.declarationList?.declarations ?? [node]).forEach((d) => taken.add(d.name?.text ?? 'default'));
    }
  }
  return code.replace(/^export \* from (['"])(.*?)\1;$/gm, (star, _, spec) => {
    const target = slash(path.join(path.dirname(member), spec));
    if (members.includes(target)) return star;
    const names = modules.get(target).names.filter((name) => name !== 'default' && modules.get(member).names.includes(name) && !taken.has(name));
    names.forEach((name) => taken.add(name));
    return `export { ${names.join(', ')} } from '${spec}';`;
  });
}

/**
 * Lets bundlers drop from a joined file what an app does not use, as `"sideEffects": false` does for whole files.
 * A value that is worked out on loading goes in a function call marked as pure, with the statements that finish it
 * (`Agent.DEFAULT = 1`, the body of an enum).
 */
function markUnused(code, ownNames) {
  const { statements } = parse(code);
  const pure = (name, body) => `var ${name} = /* @__PURE__ */ (() => {\n${body}\n${keptName(name)}return ${name};\n})();`;
  /** Two files had a class or function of this name, and esbuild wrote the second one as `Task2`. */
  const keptName = (name) => {
    const was = name.replace(/\d+$/, '');
    return ownNames.has(was) && !ownNames.has(name) ? `Object.defineProperty(${name}, 'name', { value: '${was}', configurable: true });\n` : '';
  };
  const out = [];
  let end = 0;
  for (let i = 0; i < statements.length; i++) {
    const name = declared(statements[i]);
    if (!name) continue;
    let last = i;
    while (last + 1 < statements.length && finishes(statements[last + 1]) === name) last++;
    const renamed = (isClass(statements[i]) || ts.isFunctionDeclaration(statements[i])) && keptName(name) !== '';
    if (last === i && !renamed && (ts.isFunctionDeclaration(statements[i]) || isPlain(statements[i]))) continue;
    const start = statements[i].getStart();
    out.push(code.slice(end, start), pure(name, code.slice(start, statements[last].end)));
    end = statements[last].end;
    i = last;
  }
  return out.join('') + code.slice(end);
}

/** The one name that a top-level `var x = ...`, `class X` or `function x` declares. */
function declared(node) {
  if (ts.isClassDeclaration(node) || ts.isFunctionDeclaration(node)) return node.name.text;
  const list = ts.isVariableStatement(node) ? node.declarationList.declarations : [];
  return list.length === 1 && ts.isIdentifier(list[0].name) ? list[0].name.text : undefined;
}

/** The name that a statement finishes: `X.a = ...`, `register(X)`, `(function (X) { ... })(X || (X = {}))`. */
function finishes(node) {
  if (!ts.isExpressionStatement(node)) return undefined;
  const { expression } = node;
  if (ts.isBinaryExpression(expression) && ts.isPropertyAccessExpression(expression.left)) return expression.left.expression.text;
  const argument = ts.isCallExpression(expression) ? expression.arguments[0] : undefined;
  return argument && (ts.isBinaryExpression(argument) ? argument.left : argument).text;
}

const isClass = (node) => ts.isClassDeclaration(node)
  || (ts.isVariableStatement(node) && Boolean(node.declarationList.declarations[0].initializer)
    && ts.isClassExpression(node.declarationList.declarations[0].initializer));

/** A class or a value that bundlers see is safe to drop. */
function isPlain(node) {
  if (ts.isClassDeclaration(node)) return !node.heritageClauses && node.members.every((m) => !ts.isPropertyDeclaration(m) && !ts.isClassStaticBlockDeclaration(m));
  const value = node.declarationList.declarations[0].initializer;
  const plain = (n) => !n || ts.isLiteralExpression(n) || ts.isIdentifier(n) || ts.isFunctionLike(n)
    || [ts.SyntaxKind.TrueKeyword, ts.SyntaxKind.FalseKeyword, ts.SyntaxKind.NullKeyword].includes(n.kind)
    || (ts.isArrayLiteralExpression(n) && n.elements.every(plain))
    || (ts.isObjectLiteralExpression(n) && n.properties.every((p) => !ts.isSpreadAssignment(p) && !ts.isComputedPropertyName(p.name) && (!p.initializer || plain(p.initializer))));
  return Boolean(plain(value));
}

/** esbuild writes `var Agent = class _Agent` for a class that names itself. `Agent.name` stays 'Agent'. */
function ownClassNames(code) {
  const edits = [];
  const visit = (node, from, to) => {
    if (ts.isIdentifier(node) && node.text === from && node.parent.name !== node) edits.push([node.getStart(), node.end, to]);
    ts.forEachChild(node, (child) => visit(child, from, to));
  };
  for (const node of parse(code).statements) {
    if (!isClass(node) || ts.isClassDeclaration(node)) continue;
    const { name, initializer } = node.declarationList.declarations[0];
    if (initializer.name?.text !== `_${name.text}`) continue;
    edits.push([initializer.name.getStart(), initializer.name.end, name.text]);
    visit(initializer, initializer.name.text, name.text);
  }
  return edits.sort((a, b) => b[0] - a[0]).reduce((text, [start, end, to]) => text.slice(0, start) + to + text.slice(end), code);
}

/** Joins `members` into `file`. Returns, for each member, the name in `file` of everything it exports. */
async function join(root, file, members, modules) {
  const alias = (index, name) => `m${index}$${name}`;
  const ownNames = new Set(members.flatMap((member) =>
    [...fs.readFileSync(path.join(root, member), 'utf8').matchAll(/^(?:export )?(?:default )?(?:async )?(?:class|function\*?) ([\w$]+)/gm)].map((match) => match[1])));
  const { outputFiles: [{ text }] } = await esbuild.build({
    stdin: {
      contents: members.map((member, i) =>
        `export { ${modules.get(member).names.map((name) => `${name} as ${alias(i, name)}`).join(', ')} } from './${member}';`).join('\n'),
      resolveDir: root,
    },
    absWorkingDir: root, write: false, bundle: true, format: 'esm', platform: 'node', packages: 'external',
    target: 'esnext', charset: 'utf8', treeShaking: true, logLevel: 'warning', tsconfigRaw: {},
    plugins: [{
      name: 'only-members',
      setup: ({ onResolve }) => onResolve({ filter: /^\./ }, ({ path: spec, kind, resolveDir }) => {
        const target = slash(path.relative(root, path.resolve(resolveDir, spec)));
        return kind !== 'dynamic-import' && members.includes(target) ? undefined : { path: specifier(file, target), external: true };
      }),
    }, {
      name: 'name-the-stars',
      setup: ({ onLoad }) => onLoad({ filter: /\.js$/ }, ({ path: full }) => {
        const member = slash(path.relative(root, full));
        return { contents: nameStars(fs.readFileSync(full, 'utf8'), member, members, modules) };
      }),
    }],
  });
  // esbuild ends the file with one `export { local as alias, ... }`, which tells which names are the same thing.
  const at = text.lastIndexOf('\nexport {');
  const local = new Map(pairs(text.slice(at)).map(([from, to]) => [to, from]));
  // What the file only hands on from another file is taken from there, or a bundler would keep this file for it.
  const handedOn = new Map([...text.slice(0, at).matchAll(/^import (\{[^}]*\}) from "(\..*?)";$/gm)].flatMap(([, list, spec]) =>
    pairs(list).map(([name, to]) => [to, { file: slash(path.join(path.dirname(file), spec)), name }])));
  const own = [...new Set(local.values())].filter((name) => !handedOn.has(name));
  // esbuild's line before each module, `// agent/simple.js`, stays: it tells where a stack trace points to.
  const code = stripComments(markUnused(ownClassNames(text.slice(0, at)), ownNames), file, /^\/\/ \S+\.js$/);
  fs.mkdirSync(path.dirname(path.join(root, file)), { recursive: true });
  fs.writeFileSync(path.join(root, file), `${code}export {\n${own.join(',\n')}\n};\n`);
  return new Map(members.map((member, i) => [member, new Map(modules.get(member).names.map((name) => {
    const found = local.get(alias(i, name));
    return [name, handedOn.get(found) ?? { file, name: found }];
  }))]));
}

/** [name, name after `as`] of each entry in an import or export list. */
const pairs = (list) => [...list.matchAll(/([\w$]+)(?: as ([\w$]+))?\s*[,}\n]/g)].map(([, from, to = from]) => [from, to]);

/** `import` or `export` statements, seen from `file`, for `wanted`: { file, name, as } each. */
function statements(kind, file, wanted) {
  const byFile = new Map();
  for (const { file: source, name, as } of wanted) {
    byFile.set(source, [...(byFile.get(source) ?? []), name === as ? name : `${name} as ${as}`]);
  }
  return [...byFile].map(([source, names]) => `${kind} { ${names.join(', ')} } from '${specifier(file, source)}';\n`).join('');
}

async function joinModules(root, modules) {
  const joined = new Map();
  const apart = new Set([LOADER]);
  for (const [file, from] of [['joined/agent.js', 'mobile.js'], ['joined/team.js', 'core.js'], ['joined/rest.js', 'index.js']]) {
    const group = new Set([...reach(modules, from)].filter((member) => !joined.has(member) && !apart.has(member)));
    const standsAlone = (member) => ![...reach(modules, member)].some((other) => other !== member && group.has(other));
    const members = [...group].filter((member) => fs.statSync(path.join(root, member)).size < LARGE || !standsAlone(member));
    for (const [member, names] of await join(root, file, members, modules)) joined.set(member, names);
    // What this entry loads later stays apart from the next file, or a first use would load all of that.
    for (const member of reach(modules, from, true)) apart.add(member);
  }
  /** Where a name really is: one joined file hands on what is in another. */
  const origin = ({ file, name }) => joined.get(file)?.get(name) ?? { file, name };
  for (const [member, names] of joined) {
    fs.writeFileSync(path.join(root, member),
      statements('export', member, [...names].map(([as, from]) => ({ ...origin(from), as }))) || 'export {};\n');
  }
  // The other files take the names straight from the joined ones, so that Node opens no file in between.
  for (const file of [...modules.keys(), 'joined/team.js', 'joined/rest.js']) {
    if (joined.has(file)) continue;
    const code = fs.readFileSync(path.join(root, file), 'utf8');
    const direct = code.replace(/^import (\{[^}]*\}) from ["'](\..*?)["'];\n/gm, (_, list, spec) =>
      statements('import', file, pairs(list).map(([name, as]) => ({ ...origin({ file: slash(path.join(path.dirname(file), spec)), name }), as }))));
    if (direct !== code) fs.writeFileSync(path.join(root, file), direct);
  }
}

async function main(folder) {
  // esbuild names files by their real path: `/private/tmp` for `/tmp` on macOS, long names for short ones on Windows.
  const root = fs.realpathSync.native(folder);
  const modules = await readModules(root);
  // After `build:esm` alone there is no CommonJS build to write an index for.
  const dist = path.dirname(root);
  for (const entry of ['index.js', 'core.js']) if (fs.existsSync(path.join(dist, entry))) writeLazyIndex(dist, entry, modules);
  await joinModules(root, modules);
}

if (require.main === module) {
  main(path.resolve(process.argv[2] ?? path.join(__dirname, '..', 'dist', 'esm'))).catch((error) => {
    console.error(error);
    process.exit(1);
  });
}
