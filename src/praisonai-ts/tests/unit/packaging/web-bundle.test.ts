/**
 * A web app that uses an Agent holds the code of its Node-only features too.
 * webpack and Turbopack end the build at an import of a Node module, also
 * when that import would run only when the feature is used.
 */
import { build } from 'esbuild';
import { builtinModules } from 'module';
import * as path from 'path';
import { browser } from '../../../package.json';

const SRC = path.resolve(__dirname, '..', '..', '..', 'src');

async function nodeImports(from: string): Promise<string[]> {
  const found = new Set<string>();
  await build({
    stdin: { contents: `export { Agent } from '${from}';`, resolveDir: SRC },
    bundle: true, write: false, platform: 'browser', format: 'esm', outdir: 'out', logLevel: 'silent',
    plugins: [{
      name: 'collect',
      setup({ onResolve }) {
        onResolve({ filter: /^[^./]/ }, ({ path: name, importer }) => {
          if (importer.startsWith(SRC) && (name.startsWith('node:') || builtinModules.includes(name)) && !(name in browser)) {
            found.add(`${path.relative(SRC, importer)}: ${name}`);
          }
          return { path: name, external: true, sideEffects: false };
        });
      },
    }],
  });
  return [...found].sort();
}

it.each(['./core', './mobile'])('%s has no import that ends the build of a web app', async (entry) => {
  expect(await nodeImports(entry)).toEqual([]);
}, 60_000);
