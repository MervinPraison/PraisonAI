/**
 * Whether `regex`, given by the caller, matches anywhere in `text`. `regex.test()` goes on
 * from where a `g` or `y` regex stopped, so it misses every second match; this never does.
 */
export function matchesRegex(regex: RegExp, text: unknown): boolean {
  return String(text).search(regex) !== -1;
}
