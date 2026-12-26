/** The examples are copied into other projects, so they have to work outside of this repository. */
import * as fs from 'fs';
import * as path from 'path';
import * as ts from 'typescript';

const ROOT = path.join(__dirname, '../../../examples');
const sources = (fs.readdirSync(ROOT, { recursive: true }) as string[])
  .filter((file) => /\.(ts|js|mjs|md)$/.test(file))
  .map((file) => ({ file, text: fs.readFileSync(path.join(ROOT, file), 'utf8') }));
const filesWith = (pattern: RegExp) => sources.filter(({ text }) => pattern.test(text)).map(({ file }) => file);

it('has examples', () => expect(sources.length).toBeGreaterThan(40));

it('import the package by its name, not the source files beside them', () => {
  expect(filesWith(/['"](?:\.\.\/)+(?:src|dist)\b/)).toEqual([]);
});

it('name no model that its provider switched off', () => {
  // platform.claude.com/docs/en/about-claude/model-deprecations and aistudio.google.com/docs/deprecations
  expect(filesWith(/claude-[123][.-]|claude-instant|claude-opus-4-[012]|claude-sonnet-4-[0-5]|gemini-(?:1\.[05]|2\.0|pro)|gemini-2\.5-(?:pro|flash(?!-lite))/)).toEqual([]);
});

it('run as an ES module and as CommonJS, whichever the project is', () => {
  const scripts = filesWith(/\brequire(?:\.main\b|\s*\()|\bmodule\.exports\b|\b__(?:dir|file)name\b|\bimport\.meta\b/).filter((file) => file.endsWith('.ts'));
  expect(scripts).toEqual([]);
});

it('are started with tsx: ts-node starts none of them on Node 18 and 20 in a project without a tsconfig.json', () => {
  expect(filesWith(/npx ts-node/)).toEqual([]);
});

// Node 22.18 and newer runs a .ts file by itself, and only takes out what is marked as a type.
it('mark a type that they import with `type`', () => {
  const unmarked = sources.filter(({ file }) => file.endsWith('.ts')).flatMap(({ file, text }) =>
    ts.createSourceFile(file, text, ts.ScriptTarget.Latest).statements.flatMap((statement) => {
      if (!ts.isImportDeclaration(statement)) return [];
      const specifier = /^praisonai(?:\/(.+))?$/.exec((statement.moduleSpecifier as ts.StringLiteral).text);
      const names = statement.importClause?.namedBindings;
      if (!specifier || statement.importClause?.isTypeOnly || !names || !ts.isNamedImports(names)) return [];
      const values = require(path.join(ROOT, '../src', specifier[1] ?? 'index'));
      return names.elements.filter((name) => !name.isTypeOnly).map((name) => (name.propertyName ?? name.name).text)
        .filter((name) => !(name in values)).map((name) => `${file}: ${name}`);
    }));
  expect(unmarked).toEqual([]);
});
