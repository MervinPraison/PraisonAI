/** The names a file may use, and what someone meant who wrote another one. */
import { suggest_similar } from '../config';

/** The one of `known` that `key` is a slip of. The first letter is seldom wrong. */
export function misspelt(key: string, known: Iterable<string>): string | undefined {
  const difference = (name: string) => Math.abs(name.length - key.length);
  return suggest_similar(key, [...known], key.length < 6 ? 1 : 2)
    .filter((name) => name[0] === key[0] && difference(name) <= 2)
    .sort((a, b) => difference(a) - difference(b))[0];
}
