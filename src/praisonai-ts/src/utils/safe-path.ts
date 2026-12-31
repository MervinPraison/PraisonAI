/**
 * Build a path below a base directory from caller-supplied names.
 *
 * TypeScript counterpart of Python's `praisonaiagents/utils/safe_path.py`.
 * A name may itself contain a separator (`team/alice` is a nested folder), but
 * it may not be empty, climb with `.`/`..` or contain a NUL.
 */
import { createHash } from 'crypto';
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

/** What every file system takes as it is, and keeps apart. Windows reserves some names. */
const PLAIN_NAME = /^(?!(?:con|prn|aux|nul|com\d|lpt\d)$)[a-z0-9_-]{1,64}$/;

/** A readable file name for an id that may be any text. It ends in `~` and a digest, which keeps each id apart. */
export function digestName(id: string): string {
  // UTF-16 keeps what UTF-8 has no letters for apart.
  const hash = createHash('sha256').update(id, 'utf16le').digest('hex').slice(0, 32);
  return `${id.slice(0, 40).toLowerCase().replace(/[^a-z0-9_-]+/g, '_')}~${hash}`;
}

/** The file name of an id: a short lower-case id as it is, any other as {@link digestName}. */
export function nameOfId(id: string): string {
  return PLAIN_NAME.test(id) ? id : digestName(id);
}

/**
 * The folder of `id` in `base`. `team/alice` is a nested folder, and a folder that is there under exactly
 * this id is used on. Any other id that is not a plain name gets {@link digestName}. Throws for `..`.
 */
export function folderOfId(base: string, id: string): string {
  const literal = id.trim() ? resolveInside(base, id) : base;
  const named = path.join(base, digestName(id));
  const parts = id.split('/');
  const plain = id.length <= 200 && parts.every((part) => PLAIN_NAME.test(part));
  if (!plain && parts.some((part) => /~[0-9a-f]{32}$/.test(part))) return named; // the folder of another id
  if (fs.existsSync(named)) return named; // in use, also when another program has made the other one since
  let folder = base;
  for (const part of parts) {
    const next = path.join(folder, part);
    if (!fs.existsSync(next + path.sep)) return plain ? literal : named;
    // `ann` also finds the folder `Ann` on macOS and Windows. Behind a link, only the list has the real name.
    if (path.basename(fs.realpathSync.native(next)) !== part && !fs.readdirSync(folder).includes(part)) return named;
    folder = next;
  }
  return literal;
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
