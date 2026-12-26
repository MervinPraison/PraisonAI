const AI_SDK = ['ai'];

/**
 * Load the `ai` package, which the user may not have.
 *
 * The name is not written inside `import()`, nor in a constant that a minifier
 * puts there: then every bundle with an Agent would hold `ai` (700 kB) when it is
 * installed, though the provider packages it drives are found at run time only.
 * The comments make webpack, Turbopack and Vite leave the import to Node.
 */
export function importAISDK(): Promise<any> {
  return import(/* webpackIgnore: true */ /* turbopackIgnore: true */ /* @vite-ignore */ AI_SDK[0]);
}
