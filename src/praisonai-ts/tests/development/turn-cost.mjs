/**
 * What the package itself costs in one turn of a simple agent: the promises it makes and the
 * memory it takes. Both are steady on a busy machine, which the time of a turn is not.
 *
 *   npm run build && node --expose-gc --max-semi-space-size=64 tests/development/turn-cost.mjs
 *
 * With the directory of another version of the package, it measures that one.
 */
import { createHook } from 'node:async_hooks';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

process.env.OPENAI_API_KEY = 'sk-dummy';
const { Agent } = await import(process.argv[2] ? pathToFileURL(resolve(process.argv[2], 'dist/esm/index.js')).href : '../../dist/esm/index.js');

const body = JSON.stringify({
  id: 'x', object: 'chat.completion', created: 1, model: 'gpt-6-luna',
  choices: [{ index: 0, message: { role: 'assistant', content: 'Hello.' }, finish_reason: 'stop' }],
  usage: { prompt_tokens: 9, completion_tokens: 2, total_tokens: 11 },
});
const headers = { 'content-type': 'application/json' };
const answer = async () => new Response(body, { headers });
const agent = () => new Agent({ instructions: 'Be brief.', llm: 'gpt-6-luna', baseURL: 'http://127.0.0.1:9/v1', stream: false, rules: false, fetch: answer });
const turn = () => agent().chat('Hello');

const TURNS = 1000;
for (let i = 0; i < 500; i++) await turn();

let promises = 0;
const hook = createHook({ init: (_id, type) => { if (type === 'PROMISE') promises++; } }).enable();
for (let i = 0; i < TURNS; i++) await turn();
hook.disable();

// Groups that are far too small for a collection in between; the middle one counts.
const groups = [];
for (let g = 0; g < 50 && globalThis.gc; g++) {
  globalThis.gc();
  const before = process.memoryUsage().heapUsed;
  for (let i = 0; i < 20; i++) await turn();
  groups.push((process.memoryUsage().heapUsed - before) / 20);
}
groups.sort((a, b) => a - b);

console.log(`promises per turn: ${(promises / TURNS).toFixed(1)}`);
console.log(groups.length ? `memory per turn: ${(groups[groups.length >> 1] / 1000).toFixed(1)} kB` : 'memory per turn: not measured, start node with --expose-gc');
