/**
 * Load a module of this SDK that needs Node, only when a feature is used.
 *
 * The specifier is computed, so that no bundler puts the module in a page or a
 * phone app. Two spellings: the built files need `.js`, the sources have none.
 *
 * @param path - From `src`, without extension: `'snapshot/file-history'`.
 */
export async function loadNodeOnly<T>(path: string): Promise<T> {
  // Plain variables: a bundler would read a template as a pattern and add every file that fits.
  const source = ['..', '..', path].join('/');
  const built = source + '.js';
  let failure: Error | undefined;
  for (const file of [built, source]) {
    try {
      return await import(/* @vite-ignore */ /* webpackIgnore: true */ file);
    } catch (error) {
      // Not finding one spelling is expected; an error inside the module is not.
      if (!failure || !NOT_FOUND.test((error as Error).message)) failure = error as Error;
    }
  }
  if (!NOT_FOUND.test(failure!.message)) throw failure;
  if (!isOnNode()) {
    throw new Error(
      `praisonai/${path} needs Node.js, so it does not work in a web page or a phone app. ` +
      'Use this feature in an agent on your server, and let the app call that server.',
    );
  }
  throw new Error(
    `praisonai/${path} needs Node, and its files are not in a bundle. On a server, keep praisonai out of the ` +
    `bundle (Next.js: serverExternalPackages; esbuild: --external:praisonai). ${failure!.message}`,
  );
}

/** Not in a web page or a phone app. */
export const isOnNode = (): boolean => typeof process !== 'undefined' && Boolean(process.versions?.node) && typeof document === 'undefined';

/** In the words of Node, then of Chrome, Firefox and Safari. */
const NOT_FOUND = /find module|find package|directory import|dynamically imported module|importing a module script/i;
