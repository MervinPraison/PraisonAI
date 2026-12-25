/**
 * Compiles the samples of README.md, and those in `samples`, against a built package as its users
 * do: strict, for Node and for bundlers, with and without `skipLibCheck`. Prints what the compiler needed.
 *
 *   node tests/types/compile.mjs                                      # this package; build it first
 *   node tests/types/compile.mjs FOLDER/node_modules/praisonai        # an installed one
 *   node tests/types/compile.mjs FOLDER/node_modules/praisonai --readme   # an older one: only its own README
 */
import { spawnSync } from 'node:child_process';
import { copyFileSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const target = realpathSync(resolve(args.find((arg) => !arg.startsWith('--')) ?? join(here, '..', '..')));
const compiler = createRequire(import.meta.url).resolve('typescript/bin/tsc');
const folderOf = (name, from) => dirname(createRequire(join(from, 'package.json')).resolve(`${name}/package.json`));
const app = mkdtempSync(join(tmpdir(), 'praisonai-types-'));

try {
  mkdirSync(join(app, 'node_modules', '@types'), { recursive: true });
  const link = (from, name) => symlinkSync(from, join(app, 'node_modules', name), 'junction');
  link(target, 'praisonai');
  link(folderOf('zod', target), 'zod');
  link(folderOf('@types/node', here), '@types/node');
  writeFileSync(join(app, 'package.json'), '{"type":"module"}');
  writeFileSync(join(app, 'empty.ts'), 'export {};');
  writeFileSync(join(app, 'core.ts'), "import { Agent } from 'praisonai/core';\nnew Agent({ instructions: 'x' });");

  const samples = [...readFileSync(join(target, 'README.md'), 'utf8').matchAll(/^```typescript\n([\s\S]*?)^```/gm)]
    .map(([, code], index) => { writeFileSync(join(app, `readme-${index + 1}.ts`), code); return `readme-${index + 1}.ts`; });
  if (!samples.length) throw new Error(`No samples in ${join(target, 'README.md')}`);
  if (!args.includes('--readme')) {
    for (const file of readdirSync(join(here, 'samples'))) { copyFileSync(join(here, 'samples', file), join(app, file)); samples.push(file); }
  }

  const compile = (what, files, moduleResolution, skipLibCheck) => {
    writeFileSync(join(app, 'tsconfig.json'), JSON.stringify({
      compilerOptions: {
        strict: true, noEmit: true, target: 'es2022', types: ['node'],
        module: moduleResolution === 'bundler' ? 'esnext' : moduleResolution, moduleResolution, skipLibCheck,
      },
      files,
    }));
    const { stdout, status } = spawnSync(process.execPath, [compiler, '-p', app, '--extendedDiagnostics'], { encoding: 'utf8' });
    const read = (name) => Number(new RegExp(`^${name}:\\s+(\\d+)`, 'm').exec(stdout)?.[1]);
    const errors = stdout.split('\n').filter((line) => /error TS\d+/.test(line));
    console.log(`${what.padEnd(8)} ${moduleResolution.padEnd(8)} skipLibCheck ${String(skipLibCheck).padEnd(5)}  ${Math.round(read('Memory used') / 1000)} MB  ${read('Files')} files  ${errors.length} errors`);
    for (const line of errors) console.log(`  ${line}`);
    if (status !== 0) process.exitCode = 1;
  };
  console.log(target);
  for (const moduleResolution of ['node16', 'bundler']) {
    for (const skipLibCheck of [true, false]) compile('samples', samples, moduleResolution, skipLibCheck);
  }
  compile('core', ['core.ts'], 'node16', true);
  compile('nothing', ['empty.ts'], 'node16', true);
} finally {
  rmSync(app, { recursive: true, force: true });
}
