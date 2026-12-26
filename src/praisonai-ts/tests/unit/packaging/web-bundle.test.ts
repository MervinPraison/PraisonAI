/**
 * A web app that uses an Agent holds the code of its Node-only features too.
 * webpack and Turbopack end the build at an import of a Node module, also
 * when that import would run only when the feature is used.
 */
import { startModelServer } from '../../helpers/http-model-server';
import { build } from 'esbuild';
import { builtinModules } from 'module';
import * as path from 'path';
import * as vm from 'vm';
import { browser, dependencies } from '../../../package.json';

const SRC = path.resolve(__dirname, '..', '..', '..', 'src');

async function nodeImports(from: string, define: Record<string, string> = {}, names = 'Agent'): Promise<string[]> {
  const found = new Set<string>();
  await build({
    stdin: { contents: `export { ${names} } from '${from}';`, resolveDir: SRC },
    bundle: true, write: false, platform: 'browser', format: 'esm', outdir: 'out', logLevel: 'silent', define,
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

/** Next.js sets NEXT_RUNTIME, and webpack skips a branch that it rules out. */
it('praisonai/ai has no import that ends the build of a Next.js edge route', async () => {
  const all = 'createRouteHandler, createMCP, closeMCPClient';
  expect(await nodeImports('./ai', { 'process.env.NEXT_RUNTIME': '"edge"' }, all)).toEqual([]);
}, 60_000);

/** Vite's dev server runs every file of the main entry, and a page has no `process`. */
it('the main entry loads in a page', async () => {
  const { outputFiles } = await build({
    stdin: { contents: `export * from './index';`, resolveDir: SRC },
    bundle: true, write: false, platform: 'browser', format: 'cjs', logLevel: 'silent', treeShaking: false,
    plugins: [{ name: 'packages', setup: ({ onResolve }) => onResolve({ filter: /^[^./]/ }, ({ path: name }) => ({ path: name, external: true })) }],
  });
  const page = { exports: {} as any };
  vm.runInNewContext(outputFiles[0].text, {
    module: page, exports: page.exports, require, console, URL, TextEncoder, TextDecoder, AbortController, setTimeout, clearTimeout,
  });
  expect(typeof page.exports.Agent).toBe('function');
}, 60_000);

it('a package that is left out of a web app is named by the tool that needs it', async () => {
  const { outputFiles } = await build({
    stdin: { contents: `export * from './tools/builtins/bedrock-agentcore';`, resolveDir: SRC },
    bundle: true, write: false, platform: 'browser', format: 'cjs', logLevel: 'silent',
  });
  const page = { exports: {} as any };
  new Function('module', 'exports', outputFiles[0].text)(page, page.exports);
  await expect(page.exports.bedrockCodeInterpreter().execute({ code: '1' })).rejects.toThrow(/'bedrock-agentcore' package, which is not a part of a web app/);
  await expect(page.exports.bedrockBrowserNavigate().execute({ url: 'https://a.example' })).rejects.toThrow(/not a part of a web app/);
}, 60_000);
