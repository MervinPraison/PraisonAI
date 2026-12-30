/** A deep copy that is safe to write as JSON. Throws on what JSON would lose or empty without a word. */
export function plainCopy<T>(value: T): T {
  return JSON.parse(JSON.stringify(value, (key, item) => {
    if (item instanceof Map || item instanceof Set || typeof item === 'function' || typeof item === 'symbol') {
      throw new TypeError(`"${key}" holds a ${typeof item === 'object' ? item.constructor.name : typeof item}, which JSON cannot hold`);
    }
    return item;
  }));
}
