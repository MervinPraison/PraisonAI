/**
 * Version utilities for the praisonai TypeScript package.
 *
 * Python parity: praisonaiagents/_version.py (`get_version`, `__version__`).
 * Python reads `pyproject.toml`; this module reads `package.json` so each
 * package keeps a single source of truth for its version. The value is read
 * once at import time and cached, exactly like `__version__` in Python.
 *
 * src/version.ts and dist/version.js both sit one level below package.json. In
 * the ES module build scripts/esm-shim.js writes the name and version in place
 * of the `require()`, so the version is also right inside a bundle.
 */

const UNKNOWN_VERSION = 'unknown';

/**
 * Read the package version from package.json.
 *
 * Python parity: `praisonaiagents._version.get_version()`. Never throws: on
 * failure it warns (when `process.emitWarning` exists) and returns "unknown",
 * matching the Python fallback.
 */
export function getVersion(): string {
    try {
        // eslint-disable-next-line @typescript-eslint/no-require-imports
        const pkg = require('../package.json') as { version?: string };
        if (pkg.version) return pkg.version;
    } catch {
        // Relocated without its package.json.
    }
    if (typeof process !== 'undefined' && typeof process.emitWarning === 'function') {
        process.emitWarning(
            `Failed to read version from package.json. Using '${UNKNOWN_VERSION}'.`,
            'RuntimeWarning'
        );
    }
    return UNKNOWN_VERSION;
}

/** The package version, read once at import time. Python parity: `__version__`. */
export const VERSION: string = getVersion();

/** Python-spelled alias of {@link VERSION} (`praisonaiagents.__version__`). */
export const __version__: string = VERSION;
