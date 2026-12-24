// Prints how many files `import 'praisonai'` or `require('praisonai')` loads. Needs Node 22.15 or later.
import { createRequire, registerHooks } from 'node:module';

const loaded = new Set();
registerHooks({
  load(url, context, next) {
    if (url.startsWith('file:')) loaded.add(url);
    return next(url, context);
  },
});
if (process.argv[2] === 'require') createRequire(import.meta.url)('praisonai');
else await import('praisonai');
console.log(loaded.size);
process.exit();
