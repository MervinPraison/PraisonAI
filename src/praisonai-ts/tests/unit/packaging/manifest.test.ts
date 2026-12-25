/**
 * What package.json promises to npm and to bundlers, checked against the source.
 */
import * as fs from 'fs';
import * as path from 'path';
import { builtinModules } from 'module';
import * as ts from 'typescript';

const ROOT = path.resolve(__dirname, '..', '..', '..');
const SRC = path.join(ROOT, 'src');
const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
const { rewriteDeclaration, esmManifest } = require('../../../scripts/esm-package.js');

const sources = fs.readdirSync(SRC, { recursive: true })
  .map(String)
  .filter((name) => name.endsWith('.ts'))
  .map((name) => {
    const code = fs.readFileSync(path.join(SRC, name), 'utf8');
    return { name: name.split(path.sep).join('/'), tree: ts.createSourceFile(name, code, ts.ScriptTarget.Latest, true) };
  });

/** Packages named in a value import: `import ... from 'x'`, `import('x')`, `require('x')`. */
function packagesIn(tree: ts.SourceFile): string[] {
  const found: string[] = [];
  const add = (node?: ts.Node): void => {
    if (node && ts.isAsExpression(node)) return add(node.expression);
    if (!node || !ts.isStringLiteralLike(node) || /^(\.|node:)/.test(node.text)) return;
    const name = node.text.split('/').slice(0, node.text.startsWith('@') ? 2 : 1).join('/');
    if (!builtinModules.includes(name)) found.push(name);
  };
  const visit = (node: ts.Node): void => {
    if (ts.isImportDeclaration(node) && !node.importClause?.isTypeOnly) add(node.moduleSpecifier);
    if (ts.isCallExpression(node)
      && (node.expression.kind === ts.SyntaxKind.ImportKeyword || node.expression.getText(tree) === 'require')) add(node.arguments[0]);
    ts.forEachChild(node, visit);
  };
  visit(tree);
  return found;
}

describe('npm install praisonai', () => {
  it('installs only what the core needs', () => {
    expect(pkg.optionalDependencies).toBeUndefined();
    expect(Object.keys(pkg.dependencies).sort()).toEqual(['@modelcontextprotocol/sdk', 'fast-xml-parser', 'openai']);
  });

  it('declares every other package the source loads as an optional peer', () => {
    const used = new Set(sources.flatMap(({ tree }) => packagesIn(tree)));
    const optional = Object.keys(pkg.peerDependenciesMeta);
    const declared = new Set([...Object.keys(pkg.dependencies), ...optional]);
    expect([...used].filter((name) => !declared.has(name))).toEqual([]);
    expect(Object.values(pkg.peerDependenciesMeta)).toEqual(optional.map(() => ({ optional: true })));
    // Without a range. Its own optional peers want an older @opentelemetry/api than
    // @opentelemetry/sdk-node does, and npm refused to install the two with praisonai.
    // pnpm and Yarn read the name in peerDependenciesMeta as "any version".
    const withoutRange = ['bedrock-agentcore'];
    expect(optional.filter((name) => !withoutRange.includes(name))).toEqual(Object.keys(pkg.peerDependencies));
  });

  it('names the AI SDK majors that were tested, not "anything newer"', () => {
    const ranges = Object.entries<string>(pkg.peerDependencies).filter(([name]) => /^ai$|^@ai-sdk\//.test(name));
    expect(ranges.filter(([, range]) => />|\*/.test(range))).toEqual([]);
  });
});

describe('bundlers', () => {
  // `sideEffects: false` lets a bundler drop a file nobody uses a name from. That
  // loses whatever the file does to OTHER modules when it loads.
  const HARMLESS: Record<string, string> = {
    'agent/types.ts': 'hands its own Task class over; without the class there is nothing to hand over',
    'compute/index.ts': 'registers places that agent/features/placement.ts knows by name already',
  };

  it('may drop unused files, because no file changes another one when it loads', () => {
    expect([pkg.sideEffects, esmManifest(pkg).sideEffects]).toEqual([false, false]);
    const acting = sources.filter(({ tree }) => {
      const imported = new Set(tree.statements.filter(ts.isImportDeclaration).flatMap((statement) => {
        const { name, namedBindings } = statement.importClause ?? {};
        const names = !namedBindings ? [] : ts.isNamespaceImport(namedBindings) ? [namedBindings.name] : namedBindings.elements.map((e) => e.name);
        return [...(name ? [name] : []), ...names].map((n) => n.text);
      }));
      return tree.statements.some((statement) => {
        if (ts.isImportDeclaration(statement)) return !statement.importClause;
        if (!ts.isExpressionStatement(statement)) return false;
        const root = /^[\w$]+/.exec(statement.getText(tree))?.[0] ?? '';
        return imported.has(root) || root === 'globalThis' || root === 'process';
      });
    }).map(({ name }) => name);
    expect(acting.sort()).toEqual(Object.keys(HARMLESS));
  });
});

describe('types for `import`', () => {
  it('sit next to the ES module they describe', () => {
    for (const [subpath, target] of Object.entries<any>(pkg.exports)) {
      if (typeof target === 'string') continue;
      for (const format of ['import', 'require']) {
        const { types, default: file } = target[format];
        expect([subpath, types]).toEqual([subpath, file.replace(/\.js$/, '.d.ts')]);
        expect(file.startsWith('./dist/esm/')).toBe(format === 'import');
      }
    }
  });

  it('name files the way ES modules do', () => {
    const dir = fs.mkdtempSync(path.join(require('os').tmpdir(), 'praison-dts-'));
    try {
      fs.mkdirSync(path.join(dir, 'folder'));
      for (const file of ['file.d.ts', 'folder/index.d.ts']) fs.writeFileSync(path.join(dir, file), '');
      expect(rewriteDeclaration(
        `import { A } from './file';\nexport * from "./folder";\ntype B = import('./file').B;\nimport C from 'openai';\nexport { D } from './file.js';`, dir,
      )).toBe(
        `import { A } from './file.js';\nexport * from "./folder/index.js";\ntype B = import('./file.js').B;\nimport C from 'openai';\nexport { D } from './file.js';`,
      );
    } finally {
      fs.rmSync(dir, { recursive: true });
    }
  });
});
