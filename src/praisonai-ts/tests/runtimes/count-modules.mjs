// Prints how many files a program loads before it makes an agent. Needs Node 22.15 or later.
//   node count-modules.mjs import|require [praisonai/core]
import { createRequire, registerHooks } from 'node:module';

const loaded = new Set();
registerHooks({
  load(url, context, next) {
    if (url.startsWith('file:')) loaded.add(url);
    return next(url, context);
  },
});
const [, , how, entry = 'praisonai'] = process.argv;
// Read: a name of the CommonJS entry loads its module when it is read.
void (how === 'require' ? createRequire(import.meta.url)(entry) : await import(entry)).Agent;
console.log(loaded.size);
process.exit();
