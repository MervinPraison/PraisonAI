/**
 * Load a Node module on first use, under a name that bundlers do not follow.
 *
 * For code that the Agent can reach: a web app holds that code too, and its
 * build stops when it finds `http` or `crypto`, also in an `import()` that never
 * runs. (`fs`, `path` and `readline` are empty modules there, see `browser` in
 * package.json.)
 */
interface Builtins {
  async_hooks: typeof import('async_hooks');
  child_process: typeof import('child_process');
  crypto: typeof import('crypto');
  dns: typeof import('dns');
  fs: typeof import('fs');
  http: typeof import('http');
  https: typeof import('https');
  net: typeof import('net');
  os: typeof import('os');
  path: typeof import('path');
  sqlite: typeof import('node:sqlite');
  url: typeof import('url');
  zlib: typeof import('zlib');
}

export function nodeBuiltin<K extends keyof Builtins>(name: K): Promise<Builtins[K]> {
  return import(/* @vite-ignore */ /* webpackIgnore: true */ ['n', 'ode:', name].join(''));
}
