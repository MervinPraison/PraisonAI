/** The suite checks itself: the list matches real cases, and nothing gets out. */
import { readdirSync, readFileSync } from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { knownFailures } from './known-failures';
import { blockOutsideNetwork } from './network-guard';

const source = readdirSync(__dirname)
  .filter((file) => file.endsWith('.test.ts') && file !== path.basename(__filename))
  .map((file) => readFileSync(path.join(__dirname, file), 'utf8'))
  .join('\n');

test('every known failure names one real case', () => {
  expect(knownFailures.filter((name) => source.split(`'${name}'`).length !== 2)).toEqual([]);
  expect(new Set(knownFailures).size).toBe(knownFailures.length);
});

test('no socket leaves 127.0.0.1', async () => {
  const guard = blockOutsideNetwork();
  try {
    await expect(fetch('https://example.com/')).rejects.toThrow();
    await expect(fetch('http://localhost:8099/')).rejects.toThrow();
    await new Promise((resolve) => http.get('http://192.0.2.1/').on('error', resolve));
    expect(guard.refused).toEqual(['example.com:443', 'localhost:8099', '192.0.2.1:80']);
  } finally {
    guard.restore();
  }
});
