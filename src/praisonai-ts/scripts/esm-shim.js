// Post-processes the build so both copies load everywhere:
//
// dist/esm (native ESM)
//   1. Relative specifiers get the file name Node's ESM resolver requires
//      ('./x' becomes './x.js' or './x/index.js').
//   2. What is left of CommonJS is settled now, not at run time:
//      require('../package.json') becomes its name and version,
//      `require.main === module` becomes false (an imported copy is never the
//      command), and `__filename` in utils/node-require.js becomes
//      import.meta.url. ANY other require, __dirname, __filename or
//      module.exports fails the build, and so does a top-level await, which
//      Workers, CommonJS bundles and old webviews refuse. (A require made up at
//      run time needed one, and loaded a second, CommonJS copy of the SDK.)
//   3. dist/esm/package.json with { "type": "module" }.
//
// dist and dist/esm
//   4. Imports of packages the user may not have are put in a try block.
//      webpack, Turbopack and esbuild fail the build on a missing package unless
//      the import itself sits in a try: then they bundle it when it is installed
//      and leave an error for run time when it is not.
//      In dist, a package for ES modules only is loaded with a real import(),
//      because `require` refuses it.
//   5. Comments and indentation are taken out of the .js files: they were 40% of the package.
//      The .d.ts files keep them, and that is where editors read the docs.
//   6. In dist, the helpers that tsc repeats in every file (`__importStar` and
//      others, 0.9 MB in all) are taken from one file, dist/utils/cjs-helpers.js.
//
// Source files are never touched.

const fs = require('fs');
const path = require('path');
const { builtinModules } = require('module');
const ts = require('typescript');
const pkg = require('../package.json');

const DIST_DIR = path.join(__dirname, '..', 'dist');
const ESM_DIR = path.join(DIST_DIR, 'esm');

function walk(dir) {
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) return entry.name === 'joined' ? [] : walk(full); // join-esm.js writes those anew
    return entry.isFile() && full.endsWith('.js') ? [full] : [];
  });
}

function resolveSpecifier(fileDir, spec) {
  // Only rewrite relative specifiers that lack an extension.
  if (!spec.startsWith('./') && !spec.startsWith('../')) return spec;
  if (/\.[a-zA-Z0-9]+$/.test(spec)) return spec;
  const isFolder = fs.statSync(path.resolve(fileDir, spec), { throwIfNoEntry: false })?.isDirectory();
  return isFolder ? spec.replace(/\/?$/, '') + '/index.js' : spec + '.js';
}

/** True for a package that is neither ours, nor built into Node, nor a hard dependency. */
function isOptionalPackage(spec) {
  if (/^[./]|^[a-z]+:/.test(spec)) return false;
  const name = spec.split('/').slice(0, spec.startsWith('@') ? 2 : 1).join('/');
  return name !== pkg.name && !builtinModules.includes(name) && !(name in pkg.dependencies);
}

/** Packages that offer no file for `require`, or one that Node 18 cannot load that way. */
const ESM_ONLY = ['@superagent-ai/ai-sdk', '@valyu/ai-sdk', 'bedrock-agentcore'];
const isEsmOnly = (spec) => ESM_ONLY.some((name) => spec === name || spec.startsWith(`${name}/`));

/** Bundlers look for a try block in the same function as the import. */
function isInTry(node) {
  for (let n = node; n.parent && !ts.isFunctionLike(n); n = n.parent) {
    if (ts.isTryStatement(n.parent) && n.parent.tryBlock === n) return true;
  }
  return false;
}

const isIdentifier = (node, name) => ts.isIdentifier(node) && node.text === name;
const literalArgument = (call) =>
  call.arguments[0] && ts.isStringLiteralLike(call.arguments[0]) ? call.arguments[0] : undefined;

/** Is this identifier the CommonJS global, not a property or a local of the same name? */
function isCommonJsGlobal(node, localNames) {
  if (!['require', '__dirname', '__filename', 'module'].includes(node.text)) return false;
  const { parent } = node;
  if (ts.isTypeOfExpression(parent)) return false; // `typeof require` is safe anywhere
  if (parent.name === node || parent.propertyName === node) return false;
  return !localNames.has(node.text);
}

/** Parse, let `visit(node, replace, fail)` record edits, and return the edited code. */
function transform(code, file, visit) {
  const source = ts.createSourceFile(file, code, ts.ScriptTarget.Latest, true, ts.ScriptKind.JS);
  const edits = [];
  const replace = (node, text) => edits.push({ start: node.getStart(source), end: node.getEnd(), text });
  const fail = (node, message) => {
    const { line } = source.getLineAndCharacterOfPosition(node.getStart(source));
    throw new Error(`esm-shim: ${file}:${line + 1}: ${message}`);
  };
  const localNames = new Set();
  const collect = (node) => {
    if ((ts.isVariableDeclaration(node) || ts.isParameter(node) || ts.isBindingElement(node)
      || ts.isImportSpecifier(node)) && ts.isIdentifier(node.name)) localNames.add(node.name.text);
    ts.forEachChild(node, collect);
  };
  collect(source);
  const walkNode = (node) => {
    // `true` means the node was dealt with as a whole.
    if (visit(node, { replace, fail, localNames }) !== true) ts.forEachChild(node, walkNode);
  };
  walkNode(source);
  return edits
    .sort((a, b) => b.start - a.start)
    .reduce((out, { start, end, text }) => out.slice(0, start) + text + out.slice(end), code);
}

function transformEsm(code, file) {
  const fileDir = path.dirname(file);
  return transform(code, file, (node, { replace, fail, localNames }) => {
    if ((ts.isImportDeclaration(node) || ts.isExportDeclaration(node)) && node.moduleSpecifier) {
      const spec = node.moduleSpecifier.text;
      if (isOptionalPackage(spec)) fail(node, `'${spec}' is optional, so it cannot be a static import. Use optionalImport().`);
      const resolved = resolveSpecifier(fileDir, spec);
      if (resolved !== spec) replace(node.moduleSpecifier, `'${resolved}'`);
      return true;
    }
    if (ts.isCallExpression(node)) {
      const argument = literalArgument(node);
      if (node.expression.kind === ts.SyntaxKind.ImportKeyword && argument) {
        const resolved = resolveSpecifier(fileDir, argument.text);
        if (resolved !== argument.text) replace(argument, `'${resolved}'`);
        if (isOptionalPackage(argument.text) && !isInTry(node)) {
          replace(node, `(async () => { try { return await ${node.getText()}; } catch (error) { throw error; } })()`);
        }
        return true;
      }
      if (isIdentifier(node.expression, 'require') && argument && /^\..*\/package\.json$/.test(argument.text)) {
        replace(node, JSON.stringify({ name: pkg.name, version: pkg.version }));
        return true;
      }
    }
    if (ts.isBinaryExpression(node) && node.getText() === 'require.main === module') {
      replace(node, 'false');
      return true;
    }
    if (ts.isAwaitExpression(node) && !ts.findAncestor(node, ts.isFunctionLike)) {
      fail(node, 'a top-level await cannot run on Workers, in a CommonJS bundle or in an old webview.');
    }
    if (ts.isIdentifier(node) && isCommonJsGlobal(node, localNames)) {
      if (node.text === '__filename' && path.basename(file) === 'node-require.js') return replace(node, 'import.meta.url');
      fail(node, `'${node.text}' does not exist in ES modules. Use an import, or nodeRequire() for a package that must load synchronously.`);
    }
  });
}

/** tsc compiles `import('x')` to `Promise.resolve().then(() => __importStar(require('x')))`. */
function transformCjs(code, file) {
  return transform(code, file, (node, { replace }) => {
    if (!ts.isArrowFunction(node) || ts.isBlock(node.body)) return;
    let optional = false;
    let esmOnly;
    const look = (child) => {
      if (ts.isCallExpression(child) && isIdentifier(child.expression, 'require')) {
        const argument = literalArgument(child);
        if (argument && isOptionalPackage(argument.text)) optional = true;
        if (argument && isEsmOnly(argument.text)) esmOnly = argument.getText();
      }
      if (!ts.isFunctionLike(child)) ts.forEachChild(child, look);
    };
    look(node.body);
    if (!optional) return;
    if (esmOnly) replace(node, `async () => { try { return await import(${esmOnly}); } catch (error) { throw error; } }`);
    else replace(node.body, `{ try { return ${node.body.getText()}; } catch (error) { throw error; } }`);
    return true;
  });
}

/** Comments that a bundler or a license reads. */
const KEPT_COMMENT = /[@#]__[A-Z_]+__|(?:webpack|turbopack|vite)[\w-]*ignore|^\/\*!|@license|@preserve/i;

const HELPERS_FILE = path.join(DIST_DIR, 'utils', 'cjs-helpers.js');

/** Takes tsc's own `var __importStar = ...` out of a file, into `helpers`, and asks for the ones it uses. */
function shareHelpers(code, file, helpers) {
  const source = ts.createSourceFile(file, code, ts.ScriptTarget.Latest, true, ts.ScriptKind.JS);
  const own = new Map();
  for (const node of source.statements) {
    const name = ts.isVariableStatement(node) && node.declarationList.declarations[0].name.text;
    if (name && /^__(createBinding|setModuleDefault|importStar|importDefault|exportStar)$/.test(name)) own.set(name, node);
  }
  if (own.size === 0 || file === HELPERS_FILE) return code;
  const nodes = [...own.values()];
  const rest = nodes.reduceRight((text, node) => text.slice(0, node.getFullStart()) + text.slice(node.end), code);
  for (const [name, node] of own) helpers.set(name, node.getText());
  const used = [...own.keys()].filter((name) => rest.includes(`${name}(`));
  const from = path.relative(path.dirname(file), HELPERS_FILE).split(path.sep).join('/').replace(/^(?!\.)/, './');
  // After "use strict", which has to stay the first statement.
  return used.length === 0 ? rest : rest.replace(/^((?:#!.*\n)?"use strict";)/, `$1\nconst { ${used.join(', ')} } = require('${from}');`);
}

/** The code without comments, blank lines and indentation. Line breaks stay where they end a statement. */
function stripComments(code, file, alsoKeep = /(?!)/) {
  const source = ts.createSourceFile(file, code, ts.ScriptTarget.Latest, true, ts.ScriptKind.JS);
  const shebang = ts.getShebang(code) ?? '';
  let out = shebang;
  let at = shebang.length;
  const visit = (node) => {
    if (ts.isJSDoc(node)) return;
    const children = node.getChildren(source);
    if (children.length > 0) return children.forEach(visit);
    const start = node.getStart(source);
    if (start > at) out += gap(at, start);
    out += code.slice(start, node.end);
    at = Math.max(at, node.end);
  };
  const gap = (from, to) => {
    const space = code.slice(from, to);
    if (!/\/[/*]/.test(space)) return space.includes('\n') ? '\n' : space;
    const comments = [...(ts.getTrailingCommentRanges(code, from) ?? []), ...(ts.getLeadingCommentRanges(code, from) ?? [])];
    let text = '';
    let end = from;
    for (const comment of comments.sort((a, b) => a.pos - b.pos)) {
      if (comment.pos < end) continue;
      const body = code.slice(comment.pos, comment.end);
      text += code.slice(end, comment.pos) + (KEPT_COMMENT.test(body) || alsoKeep.test(body) ? body : body.includes('\n') ? '\n' : ' ');
      end = comment.end;
    }
    text += code.slice(end, to);
    if (/\/[/*]/.test(text)) return text.replace(/\n\s+/g, '\n');
    return text.includes('\n') ? '\n' : text.trim() ? text : from === shebang.length ? '' : ' ';
  };
  visit(source);
  return out.trim() + '\n';
}

function main() {
  if (!fs.existsSync(ESM_DIR)) {
    throw new Error(`ESM output not found at ${ESM_DIR}. Run the ESM tsc build first.`);
  }

  const files = walk(DIST_DIR);
  const problems = [];
  const helpers = new Map();
  for (const file of files) {
    const original = fs.readFileSync(file, 'utf8');
    const inEsm = !path.relative(ESM_DIR, file).startsWith('..');
    try {
      const shared = inEsm ? transformEsm(original, file) : shareHelpers(transformCjs(original, file), file, helpers);
      const code = stripComments(shared, file);
      if (code !== original) fs.writeFileSync(file, code);
    } catch (error) {
      problems.push(error.message);
    }
  }
  if (problems.length > 0) {
    console.error(problems.join('\n'));
    process.exit(1);
  }

  if (helpers.size > 0) {
    const text = [...helpers.values(), `module.exports = { ${[...helpers.keys()].join(', ')} };`].join('\n');
    fs.writeFileSync(HELPERS_FILE, stripComments(`"use strict";\n${text}`, HELPERS_FILE));
  }

  fs.writeFileSync(
    path.join(ESM_DIR, 'package.json'),
    JSON.stringify({ type: 'module' }, null, 2) + '\n'
  );

  console.log(`esm-shim: processed ${files.length} files in dist`);
}

// Only run when invoked as a script; tests call the transforms directly.
if (require.main === module) {
  main();
}

module.exports = { transformEsm, transformCjs, shareHelpers, stripComments, isOptionalPackage };
