/**
 * The settings registry lives inlined in ui/index.html, because the page is one
 * classic script and a module import would not execute in a file: webview.
 *
 * frontend/src/settings-registry.js is a standalone copy to read, imported by
 * nothing. This regenerates it from the shipped block so the copy cannot lie.
 * `--check` fails instead of writing, which is what registry-drift.test.mjs runs.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const HTML = fileURLToPath(new URL('../ui/index.html', import.meta.url));
const TARGET = fileURLToPath(new URL('../frontend/src/settings-registry.js', import.meta.url));

const HEADER = `/**
 * Settings as data -- GENERATED. Do not edit.
 *
 * The shipped copy is the block inlined in ui/index.html. Regenerate with
 * \`node tools/sync-registry.mjs\`; \`--check\` verifies without writing.
 */
`;

export function extract(html = readFileSync(HTML, 'utf8')) {
  const start = html.indexOf('const SECTIONS = [');
  const end = html.indexOf('window.__REGISTRY__');
  if (start < 0 || end < 0 || end < start) {
    throw new Error('the registry block is no longer where it was in ui/index.html');
  }
  const body = html.slice(start, end).trimEnd();
  return `${HEADER}export ${body.replaceAll('\nfunction ', '\nexport function ')
    .replace('const SECTIONS', 'const SECTIONS')}\n`;
}

const want = extract();
const check = process.argv.includes('--check');
let have = '';
try { have = readFileSync(TARGET, 'utf8'); } catch {}
if (have !== want) {
  if (check) {
    console.error('the registry copy has drifted:\n  ' + TARGET);
    process.exit(1);
  }
  writeFileSync(TARGET, want);
}
if (!check) console.log('synced the registry copy');
