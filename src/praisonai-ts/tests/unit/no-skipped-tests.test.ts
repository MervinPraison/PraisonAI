/**
 * A skip nobody can switch on hides a missing feature behind a green run.
 * Known gaps belong in tests/contract/core/known-failures.ts, where they fail
 * as soon as they are fixed. A skip that depends on the machine is fine:
 * `const itWithStore = hasStore ? it : it.skip`.
 */
import * as fs from 'fs';
import * as path from 'path';

const TESTS = path.resolve(__dirname, '..');

it('no test is switched off for good', () => {
  const skipped = (fs.readdirSync(TESTS, { recursive: true }) as string[])
    .filter((file) => file.endsWith('.ts') && !file.startsWith('live'))
    .flatMap((file) => fs.readFileSync(path.join(TESTS, file), 'utf8').split('\n')
      .flatMap((line, i) => /^\s*((it|test|describe)\.(skip|only|todo)|x(it|test|describe)|fit|fdescribe)\b/.test(line)
        ? [`${file}:${i + 1}`] : []));
  expect(skipped).toEqual([]);
});
