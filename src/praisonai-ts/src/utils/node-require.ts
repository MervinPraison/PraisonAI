/**
 * `require` for the few places that must load something synchronously on Node:
 * a public method that is not async, or a user's own CommonJS file.
 *
 * ES modules have no `require`, so it is made on first use. Nothing runs at
 * import time: on Workers there is no file to resolve from. Everything else
 * uses `import()`, and optional packages use `optionalImport()`.
 */

import { existsSync } from 'fs';
import { createRequire } from 'module';
import { join } from 'path';
import { pathToFileURL } from 'url';

type NodeRequire = ReturnType<typeof createRequire>;
let cached: NodeRequire | undefined;

export function nodeRequire(): NodeRequire {
  if (cached) return cached;
  // The ES module build writes import.meta.url here (scripts/esm-shim.js).
  // In a bundle it can be empty or name a file that only the build machine has:
  // the app's own folder is then the place to look.
  const here: string | undefined = __filename;
  const exists = here && existsSync(here.startsWith('file:') ? new URL(here) : here);
  return (cached = createRequire(exists ? here : join(process.cwd(), 'index.js')));
}

/**
 * What `import()` of this build needs to load a file: ES modules take an
 * address, in which `C:` is a protocol and `#` starts a fragment. The CommonJS
 * build has `require()` there, which takes the path.
 */
export function importable(file: string): string {
  const here: string | undefined = __filename;
  return !here || here.startsWith('file:') ? pathToFileURL(file).href : file;
}
