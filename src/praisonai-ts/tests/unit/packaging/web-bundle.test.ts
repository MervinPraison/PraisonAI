/**
 * A web app that uses an Agent holds the code of its Node-only features too.
 * webpack and Turbopack end the build at an import of a Node module, also
 * when that import would run only when the feature is used.
 */
import { startModelServer } from '../../helpers/http-model-server';
import { build } from 'esbuild';
import { builtinModules } from 'module';
import * as path from 'path';
import { browser, dependencies } from '../../../package.json';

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

it('an agent in a page answers from a text, and says that a file cannot be read', async () => {
  const { outputFiles } = await build({
    stdin: { contents: `export { Agent } from './core';`, resolveDir: SRC },
    bundle: true, write: false, platform: 'browser', format: 'cjs', logLevel: 'silent',
    plugins: [{
      name: 'empty',
      setup({ onResolve, onLoad }) {
        onResolve({ filter: /^(fs|path|readline)$/ }, ({ path: name }) => ({ path: name, namespace: 'empty' }));
        onLoad({ filter: /.*/, namespace: 'empty' }, () => ({ contents: 'module.exports = {}' }));
        onResolve({ filter: /^[^./]/ }, ({ path: name }) => ({ path: name, external: true }));
      },
    }],
  });
  const server = await startModelServer([{ text: 'ok' }]);
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
  try {
    const page = { exports: {} as any };
    new Function('module', 'exports', 'require', outputFiles[0].text)(page, page.exports, require);
    const agent = new page.exports.Agent({
      instructions: 'x', model: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, stream: false,
      knowledge: ['The code of the door is 4711.', './notes.md'],
    });
    expect(await agent.chat('What is the code of the door?')).toBe('ok');
    expect(JSON.stringify(server.requests[0].body)).toContain('4711');
    expect(warn.mock.calls.flat().join()).toContain('files cannot be read here: ./notes.md');
  } finally {
    warn.mockRestore();
    await server.close();
  }
}, 60_000);

/** `ora` and others are installed here, as in an Expo app. They need Node modules, so they would end the build. */
it.each(['./core', './mobile'])('%s builds for a browser and leaves out every optional package', async (entry) => {
  const { metafile, outputFiles } = await build({
    stdin: { contents: `export { Agent } from '${entry}'; export { PrettyLogger } from './utils/pretty-logger';`, resolveDir: SRC },
    bundle: true, write: false, metafile: true, platform: 'browser', format: 'cjs', logLevel: 'silent',
  });
  const packages = Object.entries(metafile.inputs)
    .filter(([file, { bytes }]) => bytes > 0 && file.includes('node_modules/'))
    .map(([file]) => file.split('node_modules/').pop()!.split('/')[0]);
  expect(packages.filter((name) => !(name in dependencies))).toEqual([]);

  const log = jest.spyOn(console, 'log').mockImplementation();
  const warn = jest.spyOn(console, 'warn').mockImplementation();
  try {
    const bundle = { exports: {} as any };
    new Function('module', 'exports', outputFiles[0].text)(bundle, bundle.exports);
    await bundle.exports.PrettyLogger.info('ready');
    expect(log).toHaveBeenCalledWith('ℹ ready');
  } finally {
    log.mockRestore();
    warn.mockRestore();
  }
}, 60_000);
