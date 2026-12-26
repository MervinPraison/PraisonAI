import { isMissingPackage, MissingPackageError, optionalImport } from '../../../src/utils/optional-import';

const failing = (message: string) => () => Promise.reject(new Error(message));

describe('optionalImport', () => {
  it('returns the package when it is there', async () => {
    await expect(optionalImport('x', async () => ({ ok: 1 }))).resolves.toEqual({ ok: 1 });
  });

  it('names what needs the package and the exact command', async () => {
    const missing = "Cannot find package 'pg' imported from /app/index.js";
    const error = await optionalImport('pg', failing(missing), { neededBy: 'The Postgres integration' }).catch((e) => e);
    expect(error).toBeInstanceOf(MissingPackageError);
    expect(error).toMatchObject({ code: 'MODULE_NOT_FOUND', packageName: 'pg', installCommand: 'npm install pg' });
    expect(error.message).toBe("The Postgres integration needs the 'pg' package, which is not installed. Install it with: npm install pg");
    expect(error.cause.message).toBe(missing);
  });

  it('can ask for more than the package itself', async () => {
    await expect(optionalImport('ai', failing("Cannot find module 'ai'"), { install: ['ai', '@ai-sdk/openai'] }))
      .rejects.toThrow('npm install ai @ai-sdk/openai');
  });

  it('reports a real missing package', async () => {
    const name = 'praisonai-no-such-package';
    await expect(optionalImport(name, () => import(name))).rejects.toThrow(`npm install ${name}`);
  });

  it('keeps the error of a package that is installed but fails to load', async () => {
    await expect(optionalImport('better-sqlite3', failing('Could not locate the bindings file.')))
      .rejects.toThrow(/^Could not locate the bindings file\.$/);
    await expect(optionalImport('ai', failing("Cannot find module '@ai-sdk/provider'")))
      .rejects.toThrow(/^Cannot find module '@ai-sdk\/provider'$/);
  });
});

it.each([
  ["Cannot find package '@slack/bolt' imported from /x.mjs", true], // Node, ES modules
  ["Cannot find module '@slack/bolt'\nRequire stack:\n- /x.js", true], // Node, webpack, Turbopack
  ['Could not resolve "@slack/bolt" imported by "praisonai". Is it installed?', true], // Vite
  ['No such module "@slack/bolt".\n  imported from "w.mjs"', true], // Workers
  ["Cannot find module '@slack/bolt/dist/x.js'", true],
  ["Cannot find module '@slack/bolt-extra'", false],
  ['invalid token', false],
])('isMissingPackage: %s', (message, expected) => {
  expect(isMissingPackage(new Error(message), '@slack/bolt')).toBe(expected);
});
