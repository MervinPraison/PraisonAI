/** Finding files below a folder: glob patterns, and a walk that skips what nobody searches. */
import * as fs from 'fs';
import * as path from 'path';
import { IgnoreMatcher } from '../../knowledge/indexing';
import type { ToolContext } from '../decorator';

/** Folders never searched (Python `_SKIP_DIRS`). */
export const SKIPPED = new Set([
  '.git', '.hg', '.svn', 'node_modules', '__pycache__', '.venv', 'venv', '.mypy_cache', '.pytest_cache',
  '.tox', 'dist', 'build', '.idea', '.ruff_cache',
]);

/**
 * Match two lists where `star` in the pattern stands for any run of items. Only
 * the last star is ever retried, so no pattern makes this slow.
 */
function matchRun<T>(items: readonly T[], pattern: readonly string[], star: string, one: (item: T, part: string) => boolean): boolean {
  let i = 0, p = 0, starAt = -1, resume = 0;
  while (i < items.length) {
    if (p < pattern.length && pattern[p] === star) {
      starAt = p++;
      resume = i;
    } else if (p < pattern.length && one(items[i], pattern[p])) {
      i++;
      p++;
    } else if (starAt >= 0) {
      p = starAt + 1;
      i = ++resume;
    } else return false;
  }
  while (pattern[p] === star) p++;
  return p === pattern.length;
}

const matchChar = (char: string, part: string): boolean => {
  if (part === '?') return true;
  if (part.length < 3 || part[0] !== '[') return char === part;
  const negated = part[1] === '!' || part[1] === '^';
  const set = part.slice(negated ? 2 : 1, -1);
  let found = false;
  for (let i = 0; i < set.length; i++) {
    if (set[i + 1] === '-' && i + 2 < set.length) {
      found ||= char >= set[i] && char <= set[i + 2];
      i += 2;
    } else found ||= char === set[i];
  }
  return found !== negated;
};

const parts = (pattern: string): string[] => pattern.match(/\[[!^]?\]?[^\]]*\]|[\s\S]/gu) ?? [];

/** `{a,b}` written out, for up to 64 combinations. */
function braces(pattern: string): string[] {
  let patterns = [pattern];
  for (let round = 0; round < 6; round++) {
    const next = patterns.flatMap((one) => {
      const found = /\{([^{}]*,[^{}]*)\}/.exec(one);
      return found
        ? found[1].split(',').map((option) => one.slice(0, found.index) + option + one.slice(found.index + found[0].length))
        : [one];
    });
    if (next.length === patterns.length || next.length > 64) break;
    patterns = next;
  }
  return patterns;
}

/** Does a path, relative and with `/`, match a glob such as `src/**\/*.{ts,js}`? */
export function globMatcher(pattern: string): (relative: string) => boolean {
  if (/^([/\\~]|[A-Za-z]:)/.test(pattern) || pattern.split(/[/\\]/).includes('..')) {
    throw new Error(`Invalid file pattern ${JSON.stringify(pattern)}: give one relative to the searched folder`);
  }
  const alternatives = braces(pattern.replace(/^(\.\/)+/, '')).map((one) =>
    one.split('/').filter(Boolean));
  const chars = new Map(alternatives.flat().map((segment) => [segment, parts(segment)]));
  return (relative) => alternatives.some((segments) =>
    matchRun(relative.split('/'), segments, '**', (name, segment) => matchRun([...name], chars.get(segment)!, '*', matchChar)));
}

/** `.gitignore` of the folder itself. `/dist` there means only the one at the top. */
function ignored(root: string): (relative: string, isFolder?: boolean) => boolean {
  try {
    return ignoredBy(fs.readFileSync(path.join(root, '.gitignore'), 'utf8'));
  } catch {
    return () => false;
  }
}

/** What the text of a `.gitignore` leaves out. */
export function ignoredBy(text: string): (relative: string, isFolder?: boolean) => boolean {
  const matcher = new IgnoreMatcher(text.split(/\r?\n/));
  return (relative, isFolder) => matcher.shouldIgnore(relative, isFolder);
}

export interface FoundFile {
  full: string;
  /** Relative to the searched folder, with `/`. */
  relative: string;
}

/** The regular files below `root`. Links are not followed, so nothing outside is ever reached. */
export async function* walk(root: string, context?: ToolContext): AsyncGenerator<FoundFile> {
  const skip = ignored(root);
  const folders = [''];
  for (let folder = folders.pop(); folder !== undefined; folder = folders.pop()) {
    context?.signal?.throwIfAborted();
    let entries: fs.Dirent[];
    try {
      entries = await fs.promises.readdir(path.join(root, folder), { withFileTypes: true });
    } catch {
      continue; // Not readable, or removed meanwhile.
    }
    entries.sort((a, b) => (a.name < b.name ? -1 : 1));
    const below: string[] = [];
    for (const entry of entries) {
      const relative = folder ? `${folder}/${entry.name}` : entry.name;
      if (entry.isDirectory() ? SKIPPED.has(entry.name) : !entry.isFile()) continue;
      if (skip(relative, entry.isDirectory())) continue;
      if (entry.isDirectory()) below.push(relative);
      else yield { full: path.join(root, relative), relative };
    }
    folders.push(...below.reverse());
  }
}
