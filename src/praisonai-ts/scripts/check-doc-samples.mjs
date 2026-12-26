/**
 * Compiles the TypeScript samples of documentation pages against a built package, without running them.
 *
 *   node scripts/check-doc-samples.mjs PACKAGE PAGES...     # PAGES: folders, .md and .mdx files
 *   npm run build && npm run check:docs -- README.md ../../../PraisonAIDocs/docs/js
 *
 * PACKAGE is this folder, or `node_modules/praisonai` of an app that has `typescript` and `@types/node`.
 * A sample is a ```ts, ```typescript or ```tsx block that imports from 'praisonai'. One that must not compile,
 * such as a "do not do this", is marked ```ts no-check.
 *
 * Exit code: 0 all compile, 1 some do not (one line each, with file and line), 2 nothing could be checked.
 */
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join, relative, resolve } from 'node:path';

/** The samples of one page. A fence closes with at least as many of its own character. */
function samplesOf(file) {
  const lines = readFileSync(file, 'utf8').split(/\r?\n/);
  const found = [];
  for (let at = 0; at < lines.length; at++) {
    const open = /^(\s*)(`{3,}|~{3,})\s*(\w*)(.*)$/.exec(lines[at]);
    if (!open) continue;
    const [, indent, fence, language, rest] = open;
    const closes = new RegExp(`^\\s*${fence[0]}{${fence.length},}\\s*$`);
    let end = at + 1;
    while (end < lines.length && !closes.test(lines[end])) end++;
    const text = lines.slice(at + 1, end).map((line) => (line.startsWith(indent) ? line.slice(indent.length) : line.trimStart())).join('\n');
    if (/^(ts|typescript|tsx)$/.test(language) && !/\bno-check\b/.test(rest) && /\b(from|import)\s*\(?\s*['"]praisonai['"/]/.test(text)) {
      // `export {}` keeps the names of one sample out of the others.
      found.push({ file, line: at + 2, extension: language === 'tsx' ? 'tsx' : 'ts', text: `${text}\nexport {};\n` });
    }
    at = end;
  }
  return found;
}

const pagesIn = (path) => (statSync(path).isDirectory()
  ? readdirSync(path).filter((name) => name !== 'node_modules').sort().flatMap((name) => pagesIn(join(path, name)))
  : /\.mdx?$/.test(path) ? [path] : []);

function check(root, pages) {
  const ts = createRequire(join(root, 'package.json'))('typescript');
  // Inside the package, 'praisonai' resolves through its own `exports`, as it does for a user.
  const samples = new Map(pages.flatMap(samplesOf).map((sample, index) => [join(root, `__samples__/${index}.${sample.extension}`).replaceAll('\\', '/'), sample]));
  if (samples.size === 0) return { samples: 0, wrong: 0, lines: [] };

  const options = {
    noEmit: true, strict: true, skipLibCheck: true, target: ts.ScriptTarget.ES2022, types: ['node'],
    module: ts.ModuleKind.ESNext, moduleResolution: ts.ModuleResolutionKind.Bundler, jsx: ts.JsxEmit.ReactJSX,
    esModuleInterop: true, experimentalDecorators: true,
  };
  const host = ts.createCompilerHost(options);
  const { fileExists, readFile, getSourceFile } = host;
  host.getCurrentDirectory = () => root;
  host.fileExists = (name) => samples.has(name) || fileExists.call(host, name);
  host.readFile = (name) => samples.get(name)?.text ?? readFile.call(host, name);
  host.getSourceFile = (name, version, ...more) => (samples.has(name)
    ? ts.createSourceFile(name, samples.get(name).text, version, true)
    : getSourceFile.call(host, name, version, ...more));
  const program = ts.createProgram([...samples.keys()], options, host);

  // A page may use a package that only the reader's app has: it is not found (2307, 2875 for JSX), or has no types
  // (7016), and then what comes from it is `any` (7006, 7026, 7031). Without such a package, an `any` is ours.
  const notInstalled = new Set([2307, 2875, 7016]);
  const followsFromIt = new Set([7006, 7026, 7031]);
  const lines = [];
  let wrong = 0;
  for (const [name, sample] of samples) {
    const source = program.getSourceFile(name);
    const all = [...program.getSyntacticDiagnostics(source), ...program.getSemanticDiagnostics(source)]
      .map((one) => ({ code: one.code, at: source.getLineAndCharacterOfPosition(one.start ?? 0).line, text: ts.flattenDiagnosticMessageText(one.messageText, ' ').replace(/\s+/g, ' ') }));
    const ofOthers = ({ code, text }) => notInstalled.has(code) && !/'praisonai['/]/.test(text);
    const missing = all.some(ofOthers);
    const ours = all.filter((one) => !ofOthers(one) && !(missing && followsFromIt.has(one.code)));
    if (ours.length > 0) wrong++;
    for (const { code, at, text } of ours) lines.push(`${relative(process.cwd(), sample.file)}:${sample.line + at} TS${code} ${text.slice(0, 200)}`);
  }
  return { samples: samples.size, wrong, lines };
}

const [root, ...where] = process.argv.slice(2).map((path) => resolve(path));
try {
  if (where.length === 0) throw new Error('Usage: node check-doc-samples.mjs PACKAGE PAGES...');
  if (!existsSync(join(root, 'dist', 'index.d.ts'))) throw new Error(`${root} is not built: no dist/index.d.ts`);
  const pages = where.flatMap(pagesIn);
  const { samples, wrong, lines } = check(root, pages);
  if (samples === 0) throw new Error(`No samples in ${where.join(', ')}`);
  for (const line of lines) console.log(line);
  console.log(`${samples} samples in ${pages.length} pages, ${wrong} do not compile`);
  process.exitCode = wrong > 0 ? 1 : 0;
} catch (error) {
  console.error(error instanceof Error ? error.message : error);
  process.exitCode = 2;
}
