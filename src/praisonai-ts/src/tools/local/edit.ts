/** Changing text files for the coding tools: finding the text to replace, and patches over several files. */
import * as fs from 'fs';
import * as path from 'path';
import type { FolderOnPlace } from './on-place';
import { decode, encode, type TextFile, type Workspace } from './workspace';

type Span = [start: number, end: number];

/** Where `old` occurs. Differences in spacing are accepted only when it does not occur exactly. */
function findSpans(text: string, old: string): Span[] {
  const exact: Span[] = [];
  for (let at = text.indexOf(old); at >= 0; at = text.indexOf(old, at + old.length)) exact.push([at, at + old.length]);
  if (exact.length > 0 || !old.trim()) return exact;

  const wanted = old.split('\n');
  const endsLine = old.endsWith('\n');
  if (endsLine) wanted.pop();
  const lines = text.split('\n');
  const starts: number[] = [];
  let offset = 0;
  for (const line of lines) {
    starts.push(offset);
    offset += line.length + 1;
  }
  for (const same of [(line: string) => line.trim(), (line: string) => line.trim().replace(/\s+/g, ' ')]) {
    const have = lines.map(same), want = wanted.map(same);
    const found: Span[] = [];
    for (let i = 0; i + want.length <= have.length; i++) {
      if (!want.every((line, j) => line === have[i + j])) continue;
      const last = i + want.length - 1;
      found.push([starts[i], Math.min(text.length, starts[last] + lines[last].length + (endsLine ? 1 : 0))]);
      i = last;
    }
    if (found.length > 0) return found;
  }
  return [];
}

export function replaceText(text: string, old: string, replacement: string, all: boolean, where: string): { text: string; count: number } {
  if (!old) throw new Error('old_string is empty. Use write_file, or apply_patch with "*** Add File:", to create a file.');
  const spans = findSpans(text, old);
  if (spans.length === 0) throw new Error(`The text to replace was not found in ${where}. Read the file again and copy the lines exactly, without line numbers.`);
  if (spans.length > 1 && !all) {
    throw new Error(`The text to replace occurs ${spans.length} times in ${where}. Include more of the lines around it, or replace all of them.`);
  }
  let result = '', from = 0;
  for (const [start, end] of spans) {
    result += text.slice(from, start) + replacement;
    from = end;
  }
  return { text: result + text.slice(from), count: spans.length };
}

/** The changed lines, with up to 20 removed and 20 added ones. */
export function shortDiff(before: string, after: string): string {
  const a = before.split('\n'), b = after.split('\n');
  let start = 0;
  while (start < a.length && start < b.length && a[start] === b[start]) start++;
  let same = 0;
  while (same < a.length - start && same < b.length - start && a[a.length - 1 - same] === b[b.length - 1 - same]) same++;
  const part = (lines: string[], sign: string) => {
    const changed = lines.slice(start, lines.length - same);
    const shown = changed.slice(0, 20).map((line) => sign + line);
    return changed.length > 20 ? [...shown, `${sign}... ${changed.length - 20} more lines`] : shown;
  };
  return [`@@ line ${start + 1} @@`, ...part(a, '-'), ...part(b, '+')].join('\n');
}

type Operation =
  | { op: 'add'; path: string; content: string }
  | { op: 'delete'; path: string }
  | { op: 'update'; path: string; to?: string; hunks: Array<[old: string, replacement: string]> };

const HEADER = /^\*\*\* (Add|Update|Delete|Move) File:\s*(.*?)\s*$/;

function parsePatch(patch: string): Operation[] {
  const lines = patch.replace(/\r\n/g, '\n').split('\n').filter((line) => !/^\*\*\* (Begin|End) Patch\s*$/.test(line));
  if (lines[lines.length - 1] === '') lines.pop();
  const operations: Operation[] = [];
  for (let i = 0; i < lines.length;) {
    if (!lines[i].trim()) {
      i++;
      continue;
    }
    const header = HEADER.exec(lines[i]);
    if (!header) throw new Error(`Invalid patch: expected "*** Add File:", "*** Update File:", "*** Delete File:" or "*** Move File:", found ${JSON.stringify(lines[i].slice(0, 80))}`);
    const [, kind, name] = header;
    if (!name) throw new Error('Invalid patch: a header has no file name');
    const body: string[] = [];
    for (i++; i < lines.length && !HEADER.test(lines[i]); i++) body.push(lines[i]);
    if (kind === 'Add') operations.push({ op: 'add', path: name, content: body.length ? `${body.join('\n')}\n` : '' });
    else if (kind === 'Delete') operations.push({ op: 'delete', path: name });
    else {
      const [from, to] = kind === 'Move' ? name.split(/\s+->\s+/) : [name];
      if (kind === 'Move' && !to) throw new Error('Invalid patch: write "*** Move File: old/path -> new/path"');
      const hunks = parseHunks(body, from);
      if (!to && hunks.length === 0) throw new Error(`Invalid patch: no change given for ${from}`);
      operations.push({ op: 'update', path: from, ...(to && { to }), hunks });
    }
  }
  if (operations.length === 0) throw new Error('The patch is empty');
  return operations;
}

function parseHunks(body: string[], where: string): Array<[string, string]> {
  const hunks: string[][] = [];
  for (const line of body) {
    if (/^@@/.test(line)) hunks.push([]);
    else if (hunks.length > 0) hunks[hunks.length - 1].push(line);
    else if (line.trim()) throw new Error(`Invalid patch: a change in ${where} must start with a line "@@"`);
  }
  return hunks.map((lines) => {
    // A blank line before the next header or hunk belongs to the patch, not to the file.
    const middle = lines.indexOf('===');
    if (middle >= 0 && middle < lines.length - 1 && lines[lines.length - 1] === '') lines.pop();
    if (middle < 0) throw new Error(`Invalid patch: a change in ${where} needs the old lines, a line "===", then the new lines`);
    return [lines.slice(0, middle).join('\n'), lines.slice(middle + 1).join('\n')];
  });
}

/** What a patch needs to know of the files before it. It throws for a file that changed since the model read it. */
interface PatchedFolder {
  resolve(given: string): string;
  read(target: string): TextFile;
  exists(target: string): boolean;
  /** Before a file is deleted: throws when it is none. */
  mayDelete(target: string, given: string): void;
}

/** Every file as the patch leaves it, null for one that is gone, and what to tell the model. */
function planPatch(operations: Operation[], folder: PatchedFolder): { files: Map<string, TextFile | null>; report: string } {
  const files = new Map<string, TextFile | null>(); // null: does not exist (any more)
  const report: string[] = [];
  const load = (given: string): [string, TextFile] => {
    const target = folder.resolve(given);
    const file = files.get(target);
    if (file === null) throw new Error(`File not found: ${given}`);
    return [target, file ?? folder.read(target)];
  };
  const vacant = (given: string): string => {
    const target = folder.resolve(given);
    if (files.has(target) ? files.get(target) !== null : folder.exists(target)) throw new Error(`${given} already exists`);
    return target;
  };

  for (const operation of operations) {
    if (operation.op === 'add') {
      files.set(vacant(operation.path), { text: operation.content, bom: false, crlf: false });
      report.push(`Added ${operation.path}`);
    } else if (operation.op === 'delete') {
      const target = folder.resolve(operation.path);
      if (files.get(target) === null) throw new Error(`File not found: ${operation.path}`);
      if (!files.has(target)) folder.mayDelete(target, operation.path);
      files.set(target, null);
      report.push(`Deleted ${operation.path}`);
    } else {
      const [target, file] = load(operation.path);
      let { text } = file;
      for (const [old, replacement] of operation.hunks) {
        // Without new lines the old ones go completely, not leaving an empty line.
        const whole = replacement === '' && text.includes(`${old}\n`);
        text = replaceText(text, whole ? `${old}\n` : old, replacement, false, operation.path).text;
      }
      if (operation.to) {
        files.set(vacant(operation.to), { ...file, text });
        files.set(target, null);
        report.push(`Moved ${operation.path} to ${operation.to}`);
      } else {
        files.set(target, { ...file, text });
        report.push(`Updated ${operation.path}`);
      }
      if (text !== file.text) report.push(shortDiff(file.text, text));
    }
  }
  return { files, report: report.join('\n') };
}

/**
 * Work out every file of the patch first, then write them all. When one cannot
 * be written, those already written are put back.
 */
export function applyPatch(workspace: Workspace, patch: string, force: boolean): string {
  const { files, report } = planPatch(parsePatch(patch), {
    resolve: (given) => workspace.resolve(given),
    read: (target) => {
      const file = workspace.read(target);
      if (!force) workspace.assertUnchanged(target, file.text);
      return file;
    },
    exists: (target) => fs.existsSync(target),
    mayDelete: (target, given) => {
      if (!fs.statSync(target, { throwIfNoEntry: false })?.isFile()) throw new Error(`File not found: ${given}`);
      if (!force) workspace.assertUnchangedOnDisk(target);
    },
  });
  const undo: Array<() => void> = [];
  try {
    for (const [target, file] of files) {
      const before = fs.existsSync(target) ? fs.readFileSync(target) : undefined;
      if (!file && !before) continue; // Added and removed again by the same patch.
      if (file) fs.mkdirSync(path.dirname(target), { recursive: true });
      undo.push(() => (before ? fs.writeFileSync(target, before) : fs.rmSync(target, { force: true })));
      if (file) fs.writeFileSync(target, encode(file));
      else fs.unlinkSync(target);
    }
  } catch (error) {
    for (const restore of undo.reverse()) {
      try {
        restore();
      } catch {
        // Keep going: the other files can still be put back.
      }
    }
    throw new Error(`No file was changed: ${(error as Error).message}`);
  }
  for (const [target, file] of files) {
    if (file) workspace.remember(target, file.text);
    else workspace.forget(target);
  }
  return report;
}

/** The same in the place of `toolsRunOn`. */
export async function applyPatchOnPlace(place: FolderOnPlace, patch: string, force: boolean): Promise<string> {
  const operations = parsePatch(patch);
  const given = new Map<string, string>();
  const before = new Map<string, Awaited<ReturnType<FolderOnPlace['look']>>>();
  for (const name of operations.flatMap((operation) => ('to' in operation && operation.to ? [operation.path, operation.to] : [operation.path]))) {
    if (given.has(name)) continue;
    const there = await place.look(name);
    given.set(name, there.path);
    before.set(there.path, there);
  }
  const { files, report } = planPatch(operations, {
    resolve: (name) => given.get(name)!,
    read: (target) => {
      const there = before.get(target)!;
      if (!there.bytes) throw there.problem ?? new Error(there.exists ? `${there.name} is a folder, not a file` : `File not found: ${there.name}.`);
      const file = decode(there.bytes);
      if (!file) throw new Error(`${there.name} is not a UTF-8 text file`);
      if (!force) place.assertUnchanged(there, file.text);
      return file;
    },
    exists: (target) => before.get(target)!.exists,
    mayDelete: (target, name) => {
      const there = before.get(target)!;
      if (there.is !== 'file') throw new Error(`File not found: ${name}`);
      if (!force) place.assertUnchanged(there, there.bytes);
    },
  });
  const undo: Array<() => Promise<unknown>> = [];
  const deleted: Array<ReturnType<FolderOnPlace['aside']>> = [];
  try {
    for (const [target, file] of files) {
      const { bytes, exists } = before.get(target)!;
      // Without its bytes, a file could not be written back.
      if (exists && !(file && bytes)) {
        const aside = place.aside(target);
        undo.push(aside.back);
        await (file ? aside.copy() : aside.take());
        deleted.push(aside);
      }
      if (file) {
        if (bytes) undo.push(() => place.regardless().write(target, bytes));
        else if (!exists) undo.push(() => place.regardless().remove(target, { force: true }));
        await place.write(target, file);
      }
    }
  } catch (error) {
    for (const restore of undo.reverse()) await restore().catch(() => undefined); // the other files can still be put back
    throw new Error(`No file was changed: ${(error as Error).message}`);
  }
  for (const { drop } of deleted) await drop();
  for (const [target, file] of files) if (file) place.remember(before.get(target)!, file.text);
  return report;
}
