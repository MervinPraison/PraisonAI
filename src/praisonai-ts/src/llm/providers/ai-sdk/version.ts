import { importAISDK } from './import-ai';

/**
 * Get AI SDK version if available
 */
export async function getAISDKVersion(): Promise<string | null> {
  try {
    await importAISDK();
    // AI SDK doesn't export version directly, so we check package.json.
    // A dynamic import rather than require(): a bare require() in this file
    // makes scripts/esm-shim.js prepend a top-level-await createRequire banner
    // to the ESM build, which no chrome58 WebView can load. Under the CJS build
    // tsc lowers this to require(); under the ESM build the attribute is kept,
    // which native ESM demands for JSON. Both resolve 'ai' from this file's own
    // location exactly as the require() did.
    try {
      const pkgPath = 'ai/package.json';
      // The CJS build (module=commonjs) rejects a second import() argument at
      // the grammar level (TS1324) yet emits the right thing -- `require(s)`
      // with the attribute dropped. The ESM build accepts it as-is.
      // @ts-ignore
      const pkg = await import(/* webpackIgnore: true */ /* turbopackIgnore: true */ pkgPath, { with: { type: 'json' } });
      return (pkg.default ?? pkg).version;
    } catch {
      return 'installed';
    }
  } catch {
    return null;
  }
}
