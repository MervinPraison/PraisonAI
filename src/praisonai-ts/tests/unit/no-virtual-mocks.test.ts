/**
 * `{ virtual: true }` is for packages that are not installed. On an installed one it
 * breaks other test files: Jest remembers the virtual address for as long as the
 * worker lives, so an ordinary `jest.mock()` in a later file has no effect.
 */
import * as fs from 'fs';
import * as path from 'path';

const TESTS = path.resolve(__dirname, '..');
const PACKAGES = path.resolve(TESTS, '../node_modules');

it('no installed package is mocked as a virtual one', () => {
  const wrong = (fs.readdirSync(TESTS, { recursive: true }) as string[]).filter((file) => file.endsWith('.ts')).flatMap((file) => {
    const calls = fs.readFileSync(path.join(TESTS, file), 'utf8').split(/\bjest\.(?:mock|doMock)\(\s*(?=')/).slice(1);
    return calls.filter((call) => /\{ virtual: true \}\s*\)/.test(call)).map((call) => call.slice(1, call.indexOf("'", 1)))
      .filter((name) => fs.existsSync(path.join(PACKAGES, name))).map((name) => `${file}: ${name}`);
  });
  expect(wrong).toEqual([]);
});
