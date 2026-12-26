/**
 * Build a path below a base directory from caller-supplied names.
 *
 * TypeScript counterpart of Python's `praisonaiagents/utils/safe_path.py`.
 * A name may itself contain a separator (`team/alice` is a nested folder), but
 * it may not be empty, climb with `.`/`..` or contain a NUL.
 */
import * as fs from 'fs';
import * as os from 'os';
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

/**
 * The real path of `given`, which a model chose: absolute, `~/...` or relative
 * to `root`. Throws when it lies outside `root`, also when a symbolic link leads
 * there. The file need not exist yet. With `keepLink` a link at the end of the
 * path is not followed: for what moves or removes the link itself.
 */
export function resolveWorkspacePath(root: string, given: string, keepLink = false): string {
  if (typeof given !== 'string' || !given.trim() || given.includes('\0')) {
    throw new Error(`Invalid path ${JSON.stringify(given)}`);
  }
  const base = fs.realpathSync(root);
  const home = /^~(?=$|[/\\])/.test(given) ? os.homedir() + given.slice(1) : given;
  const wanted = path.resolve(base, home);
  const target = keepLink ? path.join(realPath(path.dirname(wanted)), path.basename(wanted)) : realPath(wanted);
  const relative = path.relative(base, target);
  if (relative === '..' || relative.startsWith(`..${path.sep}`) || path.isAbsolute(relative)) {
    throw new Error(`Path ${JSON.stringify(given)} is outside the working folder`);
  }
  return target;
}

/** `fs.realpath`, for a path whose last parts may not exist yet. */
function realPath(target: string): string {
  const missing: string[] = [];
  for (let current = target; ; current = path.dirname(current)) {
    try {
      return path.join(fs.realpathSync(current), ...missing);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT' || current === path.dirname(current)) throw error;
      // Writing through a link to nowhere would create the file it points at.
      if (fs.lstatSync(current, { throwIfNoEntry: false })) throw new Error(`${path.basename(current)} is a broken link`);
      missing.unshift(path.basename(current));
    }
  }
}
