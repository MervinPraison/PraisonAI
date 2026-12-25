/**
 * File tools: read_file, write_file, list_files, get_file_info, copy_file,
 * move_file and delete_file. Same names and arguments as Python
 * (`tools/file_tools.py`). They stay inside one folder, and those that change
 * something ask for approval first, as does reading a file of keys or passwords.
 */
import * as fs from 'fs';
import * as path from 'path';
import { tool } from '../decorator';
import { globMatcher, walk } from './walk';
import { Workspace, encode, fields, type LocalToolOptions } from './workspace';

const MAX_LINES = 2000;
const MAX_LINE_CHARS = 2000;
const MAX_LISTED = 1000;

export function fileTools(options: LocalToolOptions | Workspace = {}) {
  const workspace = options instanceof Workspace ? options : new Workspace(options);

  const info = (target: string) => {
    const stat = fs.statSync(target);
    return {
      name: path.basename(target),
      path: workspace.show(target),
      type: stat.isDirectory() ? 'directory' : 'file',
      size: stat.size,
      modified: stat.mtime.toISOString(),
    };
  };

  /** What `given` names, for a tool that acts on it: a link itself, not the file it points at. */
  const existing = (given: string): string => {
    const target = workspace.resolveEntry(given);
    if (!fs.lstatSync(target, { throwIfNoEntry: false })) throw new Error(`File not found: ${given}`);
    if (target === workspace.root) throw new Error('The working folder itself cannot be copied, moved or deleted');
    return target;
  };

  const isFolder = (target: string) => fs.statSync(target, { throwIfNoEntry: false })?.isDirectory() ?? false;

  /** Where a copy or move ends: inside `dst` when that is a folder. A copy writes through a link, a move replaces it. */
  const destination = (source: string, dst: string, by: 'copy' | 'move'): string => {
    const locate = (given: string) => (by === 'move' ? workspace.resolveEntry(given) : workspace.resolve(given));
    let target = locate(dst);
    if (isFolder(target)) target = locate(path.join(workspace.resolve(dst), path.basename(source)));
    if (target === source || (fs.existsSync(target) && fs.existsSync(source) && fs.realpathSync(target) === fs.realpathSync(source))) {
      throw new Error('Source and destination are the same file');
    }
    if (isFolder(target)) throw new Error(`${workspace.show(target)} is a folder`);
    workspace.assertUnchangedOnDisk(target);
    fs.mkdirSync(path.dirname(target), { recursive: true });
    return target;
  };

  const change = { category: 'files', approval: 'high', parallel: false } as const;
  const look = { category: 'files', restartSafe: true } as const;

  return {
    read_file: tool({
      ...look,
      name: 'read_file',
      description: 'Read a text file. Every line is shown with its number, which is not part of the file. Long files come in parts: use offset and limit to read on.',
      parameters: fields({
        filepath: ['string', 'Path of the file, relative to the working folder'],
        'offset?': ['integer', 'First line to read, starting at 1'],
        'limit?': ['integer', `How many lines to read, at most ${MAX_LINES}`],
        'line_numbers?': ['boolean', 'false returns the text without line numbers. Default: true'],
      }),
      execute: async (given: { filepath: string; offset?: number; limit?: number; line_numbers?: boolean }, context) => {
        const { filepath, offset = 1, limit = MAX_LINES, line_numbers = true } = await workspace.askForSecret('read_file', given, given.filepath, context);
        const target = workspace.resolve(filepath);
        const { text } = workspace.read(target);
        workspace.remember(target, text);
        if (text === '') return '(empty file)';
        const lines = text.split('\n');
        if (text.endsWith('\n')) lines.pop();
        const first = Math.max(1, Math.trunc(offset));
        if (first > lines.length) throw new Error(`The file has only ${lines.length} lines`);
        const shown = lines.slice(first - 1, first - 1 + Math.min(MAX_LINES, Math.max(1, Math.trunc(limit))));
        const last = first + shown.length - 1;
        const width = String(last).length;
        const body = shown.map((line, i) => {
          const cut = line.length > MAX_LINE_CHARS ? `${line.slice(0, MAX_LINE_CHARS)}... [line cut, ${line.length} characters]` : line;
          return line_numbers ? `${String(first + i).padStart(width)}\t${cut}` : cut;
        }).join('\n');
        return last < lines.length ? `${body}\n[Lines ${first} to ${last} of ${lines.length}. Read on with offset=${last + 1}.]` : body;
      },
    }),

    write_file: tool({
      ...change,
      name: 'write_file',
      description: 'Create a text file, or replace all of its content. Missing folders are made.',
      parameters: fields({
        filepath: ['string', 'Path of the file, relative to the working folder'],
        content: ['string', 'The whole new content'],
        'force?': ['boolean', 'Replace the file even when it changed since it was read'],
      }),
      execute: ({ filepath, content, force }: { filepath: string; content: unknown; force?: boolean }) => {
        const target = workspace.resolve(filepath);
        if (!force) workspace.assertUnchangedOnDisk(target);
        const text = typeof content === 'string' ? content : JSON.stringify(content, null, 2);
        fs.mkdirSync(path.dirname(target), { recursive: true });
        fs.writeFileSync(target, encode({ text, bom: false, crlf: false }));
        workspace.remember(target, workspace.read(target).text);
        return true;
      },
    }),

    list_files: tool({
      ...look,
      name: 'list_files',
      description: 'List the files and folders in a folder, or the files below it that match a pattern.',
      parameters: fields({
        directory: ['string', 'The folder, relative to the working folder. "." is the working folder'],
        'pattern?': ['string', 'Glob pattern such as "*.txt" or "**/*.ts"'],
      }),
      execute: async ({ directory, pattern }: { directory: string; pattern?: string }, context) => {
        const folder = workspace.resolve(directory);
        if (!fs.statSync(folder, { throwIfNoEntry: false })?.isDirectory()) throw new Error(`Folder not found: ${directory}`);
        const found: string[] = [];
        if (pattern) {
          const matches = globMatcher(pattern);
          for await (const file of walk(folder, context)) {
            if (matches(file.relative)) found.push(file.full);
            if (found.length > MAX_LISTED) break;
          }
        } else {
          for (const entry of fs.readdirSync(folder, { withFileTypes: true })) {
            if (entry.isFile() || entry.isDirectory()) found.push(path.join(folder, entry.name));
          }
        }
        const files = found.slice(0, MAX_LISTED).filter((file) => fs.existsSync(file)).map(info);
        return found.length > MAX_LISTED ? [...files, { note: `Only the first ${MAX_LISTED} are listed. Use a narrower folder or pattern.` }] : files;
      },
    }),

    get_file_info: tool({
      ...look,
      name: 'get_file_info',
      description: 'Size, type and date of a file or folder.',
      parameters: fields({ filepath: ['string', 'Path of the file, relative to the working folder'] }),
      execute: ({ filepath }: { filepath: string }) => {
        const target = workspace.resolve(filepath);
        if (!fs.existsSync(target)) throw new Error(`File not found: ${filepath}`);
        return { ...info(target), extension: path.extname(target) };
      },
    }),

    copy_file: tool({
      ...change,
      name: 'copy_file',
      description: 'Copy a file. An existing file at the destination is replaced.',
      parameters: fields({ src: ['string', 'The file to copy'], dst: ['string', 'Where the copy goes'] }),
      execute: ({ src, dst }: { src: string; dst: string }) => {
        const source = existing(src);
        const content = workspace.resolve(src);
        if (!fs.statSync(content).isFile()) throw new Error(`${src} is not a file`);
        const target = destination(source, dst, 'copy');
        fs.copyFileSync(content, target);
        workspace.forget(target);
        return true;
      },
    }),

    move_file: tool({
      ...change,
      name: 'move_file',
      description: 'Move or rename a file. An existing file at the destination is replaced.',
      parameters: fields({ src: ['string', 'The file to move'], dst: ['string', 'Its new path'] }),
      execute: ({ src, dst }: { src: string; dst: string }) => {
        const source = existing(src);
        workspace.assertUnchangedOnDisk(source);
        const target = destination(source, dst, 'move');
        fs.renameSync(source, target);
        workspace.forget(source);
        workspace.forget(target);
        return true;
      },
    }),

    delete_file: tool({
      ...change,
      name: 'delete_file',
      description: 'Delete a file.',
      parameters: fields({ filepath: ['string', 'Path of the file, relative to the working folder'] }),
      execute: ({ filepath }: { filepath: string }) => {
        const target = existing(filepath);
        const stat = fs.lstatSync(target);
        if (!stat.isFile() && !stat.isSymbolicLink()) throw new Error(`${filepath} is not a file`);
        workspace.assertUnchangedOnDisk(target);
        fs.unlinkSync(target);
        workspace.forget(target);
        return true;
      },
    }),
  };
}
