/**
 * The one way to load a package the user may not have installed.
 *
 * ```ts
 * const { Pool } = await optionalImport('pg', () => import('pg'), { neededBy: 'PostgresTool' });
 * ```
 *
 * Write the package name out inside `import('...')`: a bundler can only include
 * an installed package it can read there. A missing one does not break the
 * user's build, because scripts/esm-shim.js puts every such import in a try
 * block, the form bundlers accept as optional.
 *
 * A package that `praisonai/core` or `praisonai/mobile` can reach also belongs
 * in `browser` in package.json: an app may have it installed for its server or
 * its build tools, and most of them stop the build of a web app.
 */

export interface OptionalImportOptions {
  /** What needs the package, to start the message: "SlackBot". */
  neededBy?: string;
  /** Everything to install, when it is more than the package itself. */
  install?: string[];
}

/** A package is not installed. `code` is Node's own, so existing checks still work. */
export class MissingPackageError extends Error {
  readonly code = 'MODULE_NOT_FOUND';
  /** The exact command that fixes it. */
  readonly installCommand: string;

  constructor(readonly packageName: string, options: OptionalImportOptions = {}, readonly cause?: unknown, reason?: string) {
    const installCommand = `npm install ${(options.install ?? [packageName]).join(' ')}`;
    super(
      `${options.neededBy ? `${options.neededBy} needs` : 'This needs'} the '${packageName}' package, ` +
        (reason ?? `which is not installed. Install it with: ${installCommand}`)
    );
    this.name = 'MissingPackageError';
    this.installCommand = installCommand;
  }
}

/**
 * Whether `error` says that `packageName` itself was not found, in the words of
 * Node, webpack and Turbopack ("Cannot find"), Vite ("Could not resolve") or
 * Workers ("No such module"). A package that is installed but broken, or that
 * lacks one of its own packages, is a different error.
 */
export function isMissingPackage(error: unknown, packageName: string): boolean {
  const message = String((error as Error | undefined)?.message ?? '');
  const named = /(?:cannot find (?:module|package)|could not resolve|no such module) ['"`]([^'"`]+)/i.exec(message)?.[1];
  return named === packageName || !!named?.startsWith(`${packageName}/`);
}

/** What a bundler puts in place of a package that `browser` in package.json turns off. */
function isLeftOut(loaded: any): boolean {
  const named = Object.keys(loaded ?? {}).filter((name) => !['default', '__esModule', 'module.exports'].includes(name));
  const main = loaded?.default ?? {};
  return named.length === 0 && typeof main === 'object' && Object.keys(main).length === 0;
}

/** Load an optional package, or throw a {@link MissingPackageError} with the install command. */
export async function optionalImport<T>(
  packageName: string,
  load: () => Promise<T>,
  options: OptionalImportOptions = {}
): Promise<T> {
  let loaded: T;
  try {
    loaded = await load();
  } catch (error) {
    throw isMissingPackage(error, packageName) ? new MissingPackageError(packageName, options, error) : error;
  }
  if (isLeftOut(loaded)) throw new MissingPackageError(packageName, options, undefined, 'which is not a part of a web app.');
  return loaded;
}
