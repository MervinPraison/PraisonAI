/**
 * File names for cache keys. Loaded only by the file caches (Node only).
 */
import { createHash } from 'crypto';

/**
 * A key made of plain characters is its own file name, as before. Any other
 * key gets a hash after a dot, which plain keys cannot contain, so "a/b",
 * "a:b" and "a_b" never share a file.
 */
export function cacheFileName(key: string): string {
  if (/^[a-zA-Z0-9_-]{0,200}$/.test(key)) return `${key}.json`;
  const readable = key.slice(0, 80).replace(/[^a-zA-Z0-9_-]/g, '_');
  return `${readable}.${createHash('sha256').update(key).digest('hex').slice(0, 32)}.json`;
}

/** The key of a plain file name, or undefined when only the entry itself knows it. */
export function plainCacheKey(fileName: string): string | undefined {
  const name = fileName.slice(0, -'.json'.length);
  return name.includes('.') ? undefined : name;
}
