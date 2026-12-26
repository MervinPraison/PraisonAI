/** The examples are copied into other projects, so they have to work outside of this repository. */
import * as fs from 'fs';
import * as path from 'path';

const ROOT = path.join(__dirname, '../../../examples');
const sources = (fs.readdirSync(ROOT, { recursive: true }) as string[])
  .filter((file) => /\.(ts|js|mjs|md)$/.test(file))
  .map((file) => ({ file, text: fs.readFileSync(path.join(ROOT, file), 'utf8') }));
const filesWith = (pattern: RegExp) => sources.filter(({ text }) => pattern.test(text)).map(({ file }) => file);

it('has examples', () => expect(sources.length).toBeGreaterThan(40));

it('import the package by its name, not the source files beside them', () => {
  expect(filesWith(/['"](?:\.\.\/)+(?:src|dist)\b/)).toEqual([]);
});

it('name no model that its provider switched off', () => {
  // platform.claude.com/docs/en/about-claude/model-deprecations and aistudio.google.com/docs/deprecations
  expect(filesWith(/claude-[123][.-]|claude-instant|claude-opus-4-[012]|claude-sonnet-4-[0-5]|gemini-(?:1\.[05]|2\.0|pro)|gemini-2\.5-(?:pro|flash(?!-lite))/)).toEqual([]);
});
