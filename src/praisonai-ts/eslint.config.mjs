/**
 * `npm run lint`: rules that find mistakes, not a style. All of them pass on the
 * whole of `src/`, so a report is about the new code.
 *
 * Tried and left out, because they report too much: `no-unused-vars` (186
 * places), `no-unnecessary-type-assertion` (141) and `no-base-to-string` (95).
 */
import tsPlugin from '@typescript-eslint/eslint-plugin';
import tsParser from '@typescript-eslint/parser';

/** These catch their own errors, so nobody has to wait for a line in the log. */
const loggerCalls = {
  from: 'file', path: 'src/utils/logger.ts', name: ['debug', 'info', 'warn', 'warnAlways', 'error', 'success', 'section', 'log'],
};

export default [
  { ignores: ['*', '!src'] },
  {
    files: ['src/**/*.ts'],
    languageOptions: {
      parser: tsParser,
      parserOptions: { project: './tsconfig.json', tsconfigRootDir: import.meta.dirname },
    },
    // Comments for rules that are not used here must not count as mistakes.
    linterOptions: { reportUnusedDisableDirectives: 'off' },
    plugins: { '@typescript-eslint': tsPlugin },
    rules: {
      // A promise that nobody waits for: when it fails, the program ends. Wait for it, or give it a
      // `.catch()`. Write `void` only in front of something that catches all of its own errors.
      '@typescript-eslint/no-floating-promises': ['error', { allowForKnownSafeCalls: [loggerCalls] }],
      // An async function where nobody looks at the promise, such as `setInterval(async () => ...)`.
      '@typescript-eslint/no-misused-promises': 'error',
      '@typescript-eslint/await-thenable': 'error',

      '@typescript-eslint/no-array-delete': 'error',
      '@typescript-eslint/no-for-in-array': 'error',
      '@typescript-eslint/no-implied-eval': 'error',
      '@typescript-eslint/no-require-imports': 'error',
      'eqeqeq': ['error', 'always', { null: 'ignore' }],
      'no-async-promise-executor': 'error',
      'no-compare-neg-zero': 'error',
      'no-cond-assign': 'error',
      'no-constant-condition': 'error',
      'no-debugger': 'error',
      'no-dupe-else-if': 'error',
      'no-duplicate-case': 'error',
      'no-empty-character-class': 'error',
      'no-fallthrough': 'error',
      'no-loss-of-precision': 'error',
      'no-self-assign': 'error',
      'no-self-compare': 'error',
      'no-sparse-arrays': 'error',
      'no-template-curly-in-string': 'error',
      'no-unreachable': 'error',
      'no-unsafe-finally': 'error',
      'no-unsafe-negation': 'error',
      'no-unsafe-optional-chaining': 'error',
      'no-var': 'error',
      'use-isnan': 'error',
      'valid-typeof': 'error',
    },
  },
  // `Promise.all()` over runners of which some have no `close()`: right as it is.
  { files: ['src/agent/simple.ts'], rules: { '@typescript-eslint/await-thenable': 'off' } },
];
