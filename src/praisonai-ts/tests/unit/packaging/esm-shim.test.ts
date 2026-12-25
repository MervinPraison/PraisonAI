/**
 * scripts/esm-shim.js: what the build does to the emitted JavaScript.
 *
 * Leftover CommonJS must stop the build, but only real use of it: a check on
 * raw text once took the word "require" in an error message for a call.
 */

// eslint-disable-next-line @typescript-eslint/no-require-imports
const { transformEsm, transformCjs, shareHelpers, stripComments, isOptionalPackage } = require('../../../scripts/esm-shim.js');

const esm = (code: string, file = '/x/dist/esm/a.js'): string => transformEsm(code, file);
const cjs = (code: string): string => transformCjs(code, '/x/dist/a.js');

describe('leftover CommonJS in the ES module build', () => {
  it.each([
    'const fs = require("fs");',
    'const d = __dirname + "/x";',
    'console.log(__filename);',
    'module.exports = foo;',
    'const v = `value=${require("fs").readFileSync("x")}`;',
    'const v = `x=${/[}]/.test(s) ? require("fs") : 0}`;',
    'const v = `x=${(() => { /* } */ return require("fs"); })()}`;',
    'const p = require.resolve("x");',
  ])('fails the build: %s', (code) => {
    expect(() => esm(`// one\n${code}\n`)).toThrow(/a\.js:2: '(require|__dirname|__filename|module)' does not exist in ES modules/);
  });

  it.each([
    'const msg = "Zod schemas require zod-to-json-schema";',
    '// require(x) and __dirname',
    '/* module.exports, require() */',
    'const opts = { require: true, module: 1 }; foo.require = 1; obj.require(); a.__dirname;',
    'const help = `run require("x") to load the module`;',
    'const v = `x=${a / b + c}`;',
    'const { module, entry } = PROVIDERS[name]; load(module, entry);',
    'if (typeof require === "function") go();',
  ])('leaves alone: %s', (code) => {
    expect(esm(code)).toBe(code);
  });

  it('writes the version in place of reading package.json', () => {
    const { version } = require('../../../package.json');
    expect(esm("const pkg = require('../package.json');")).toBe(`const pkg = {"name":"praisonai","version":"${version}"};`);
  });

  it('never takes an imported copy for the command', () => {
    expect(esm('if (require.main === module) { main(); }')).toBe('if (false) { main(); }');
  });

  it('gives node-require.js its own location', () => {
    expect(esm('const here = __filename;', '/x/dist/esm/utils/node-require.js')).toBe('const here = import.meta.url;');
  });
});

it('a top-level await fails the build, one in a function does not', () => {
  expect(() => esm('const x = await load();')).toThrow(/top-level await/);
  expect(esm('async () => { await load(); };')).toBe('async () => { await load(); };');
});

describe('relative specifiers', () => {
  it('get the file name Node needs', () => {
    expect(esm("import { a } from './b';\nexport * from '../c';\nimport('./d');\nimport e from './e.json';"))
      .toBe("import { a } from './b.js';\nexport * from '../c.js';\nimport('./d.js');\nimport e from './e.json';");
  });
});

describe('optional packages', () => {
  it('are those that are not ours, not built into Node and not a dependency', () => {
    expect(['ai', '@ai-sdk/openai', 'chalk', 'pg'].filter(isOptionalPackage)).toHaveLength(4);
    expect(['./x', 'fs', 'fs/promises', 'node:sqlite', 'openai', '@modelcontextprotocol/sdk/types.js', 'praisonai']
      .filter(isOptionalPackage)).toEqual([]);
  });

  it('are imported inside a try, which bundlers accept as optional', async () => {
    const guarded = "(async () => { try { return await import('ai'); } catch (error) { throw error; } })()";
    expect(esm("load(() => import('ai'));")).toBe(`load(() => ${guarded});`);
    expect(esm("try { x(); } catch { import('ai'); }")).toBe(`try { x(); } catch { ${guarded}; }`);
  });

  it('are left alone when the import already sits in a try of the same function', () => {
    const code = "async () => { try { return await import('ai'); } catch { return null; } };";
    expect(esm(code)).toBe(code);
    expect(esm("import('openai'); import('fs');")).toBe("import('openai'); import('fs');");
  });

  it('get the same in the CommonJS build', () => {
    expect(cjs("await Promise.resolve().then(() => __importStar(require('ai')));"))
      .toBe("await Promise.resolve().then(() => { try { return __importStar(require('ai')); } catch (error) { throw error; } });");
    const ours = "await Promise.resolve().then(() => __importStar(require('./b')));";
    expect(cjs(ours)).toBe(ours);
  });

  it('for ES modules only are imported, also in the CommonJS build', () => {
    expect(cjs("await Promise.resolve().then(() => __importStar(require('bedrock-agentcore/code-interpreter')));"))
      .toBe("await Promise.resolve().then(async () => { try { return await import('bedrock-agentcore/code-interpreter'); } catch (error) { throw error; } });");
  });

  it('cannot be static imports', () => {
    expect(() => esm("import chalk from 'chalk';")).toThrow(/'chalk' is optional/);
  });
});

describe('comments in the built files', () => {
  const strip = (code: string): string => stripComments(code, '/x/dist/a.js');

  it('are taken out, and nothing else is', () => {
    expect(strip(`#!/usr/bin/env node
"use strict";
/**
 * Docs with \`code\` and "quotes".
 * @param a - x
 */
function f(a /* what */, b) { // why

    // a line of its own
    const url = 'http://x/*y*/'; /* one */ const re = /\\/\\/[/*]/g;
    return /* here
      there */ \`// \${a /* in */} /* not a comment */\`;
}
//# sourceMappingURL=a.js.map
`)).toBe(`#!/usr/bin/env node
"use strict";
function f(a , b) {
const url = 'http://x/*y*/'; const re = /\\/\\/[/*]/g;
return
\`// \${a } /* not a comment */\`;
}
`);
  });

  it.each([
    'const a = /* @__PURE__ */ f();',
    'import(/* webpackIgnore: true */ /* @vite-ignore */ name);',
    '/*! MIT License */\nf();',
  ])('stay where a bundler or a license reads them: %s', (code) => {
    expect(strip(code)).toBe(`${code}\n`);
  });
});

it('the helpers of tsc come from one file', () => {
  const star = 'var __importStar = (this && this.__importStar) || (function () { return (m) => m; })();';
  const helpers = new Map();
  const root = require('path').join(__dirname, '..', '..', '..', 'dist');
  expect(shareHelpers(`"use strict";\n${star}\nconst fs = __importStar(require("fs"));\n`, `${root}/a/b.js`, helpers))
    .toBe(`"use strict";\nconst { __importStar } = require('../utils/cjs-helpers.js');\nconst fs = __importStar(require("fs"));\n`);
  expect([...helpers]).toEqual([['__importStar', star]]);
  expect(shareHelpers('"use strict";\nf();\n', `${root}/c.js`, helpers)).toBe('"use strict";\nf();\n');
});
