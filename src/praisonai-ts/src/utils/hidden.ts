/**
 * Set fields that hold an API key so that they stay out of `JSON.stringify()`,
 * object spreads and `console.log()`. They read and assign like any other field.
 */
export function setHidden<T extends object>(target: T, fields: Record<string, unknown>): T {
  for (const [name, value] of Object.entries(fields)) {
    Object.defineProperty(target, name, { value, enumerable: false, writable: true, configurable: true });
  }
  return target;
}
