/** The cases this package shares with the Python package: see README.md in this folder. */
// First: it turns off the automatic fake of the openai package.
import { contractCase } from '../contract/core/support';
import { readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { runCase, type SharedCase } from './run-case';

const folder = path.join(__dirname, 'cases');
const cases: SharedCase[] = readdirSync(folder)
  .filter((file) => file.endsWith('.json'))
  .flatMap((file) => JSON.parse(readFileSync(path.join(folder, file), 'utf8')));

test('every case has its own name, and every difference its reason', () => {
  expect(new Set(cases.map(({ name }) => name)).size).toBe(cases.length);
  for (const { expect: expected, wording, differs = {} } of cases) {
    for (const { why } of Object.values(differs)) expect(why).toMatch(/\w{3}/);
    if (JSON.stringify(expected.requests ?? '').includes('…')) expect(wording).toMatch(/\w{3}/);
  }
});

/** Texts with "…" as a pattern: "…" stands for any text. */
function pattern(expected: any): any {
  if (typeof expected === 'string') {
    if (!expected.includes('…')) return expected;
    const parts = expected.split('…').map((part) => part.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
    return expect.stringMatching(new RegExp(`^${parts.join('[^]*')}$`));
  }
  if (Array.isArray(expected)) return expected.map(pattern);
  if (expected && typeof expected === 'object') return Object.fromEntries(Object.entries(expected).map(([key, value]) => [key, pattern(value)]));
  return expected;
}

for (const shared of cases) {
  contractCase(shared.name, async (context) => {
    const { system = [], ...expected } = { ...shared.expect, ...shared.differs?.javascript?.expect };
    const { seen, system: prompts } = await runCase(shared, context);
    for (const text of system) expect(prompts.join('\n')).toContain(text);
    expect(seen).toEqual({ ...seen, ...pattern(expected) });
  });
}
