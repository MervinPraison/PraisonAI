/**
 * Build a path below a base directory from caller-supplied names.
 *
 * TypeScript counterpart of Python's `praisonaiagents/utils/safe_path.py`.
 * A name may itself contain a separator (`team/alice` is a nested folder), but
 * it may not be empty, climb with `.`/`..` or contain a NUL.
 */
import * as path from 'path';

/** Join `names` onto `base`, throwing when a name could leave its folder. */
export function resolveInside(base: string, ...names: string[]): string {
  for (const name of names) {
    if (
      typeof name !== 'string' ||
      !name.trim() ||
      name.includes('\0') ||
      name.split(/[/\\]/).some((part) => part === '.' || part === '..')
    ) {
      throw new Error(`Invalid name ${JSON.stringify(name)}: it must stay inside its folder`);
    }
  }
  const target = path.join(base, ...names);
  const relative = path.relative(path.resolve(base), path.resolve(target));
  if (relative === '' || relative === '..' || relative.startsWith(`..${path.sep}`) || path.isAbsolute(relative)) {
    throw new Error(`Invalid name ${JSON.stringify(names)}: it must stay inside its folder`);
  }
  return target;
}
