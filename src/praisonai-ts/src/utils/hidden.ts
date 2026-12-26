/**
 * Set fields that hold an API key, or an address that may have a password in it,
 * so that they stay out of `JSON.stringify()`, object spreads and `console.log()`.
 * They read and assign like any other field.
 */
export function setHidden<T extends object>(target: T, fields: Record<string, unknown>): T {
  for (const [name, value] of Object.entries(fields)) {
    Object.defineProperty(target, name, { value, enumerable: false, writable: true, configurable: true });
  }
  return target;
}

/** `text` without the keys that were sent in `headers`: some servers quote them when they refuse a request. */
export function withoutKeys(text: string, headers: Record<string, unknown>): string {
  for (const [name, value] of Object.entries(headers)) {
    if (typeof value !== 'string' || !/auth|key|token|secret/i.test(name)) continue;
    const key = value.replace(/^\w+\s+/, '');
    if (key.length >= 8) text = text.split(key).join('[REDACTED]');
  }
  return text;
}
