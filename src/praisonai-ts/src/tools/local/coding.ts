/**
 * Coding tools: edit_file, apply_patch, grep, glob, todo_add, todo_list and
 * todo_update. Same names and arguments as Python (`tools/edit_tools.py`,
 * `search_tools.py`, `todo_tools.py`).
 */
import * as fs from 'fs';
import * as path from 'path';
import { tool, type ToolContext } from '../decorator';
import { readJson, updateJson } from '../../cli/runtime/json-file';
import { getDataDir } from '../../utils/data-dir';
import { applyPatch, applyPatchOnPlace, replaceText, shortDiff } from './edit';
import { matchLines, toRegExp } from './regex';
import { alsoOnPlace } from './on-place';
import { isSecretFile } from './secret-files';
import { globMatcher, walk, type FoundFile } from './walk';
import { Workspace, decode, encode, fields, type LocalToolOptions, type TextFile } from './workspace';

const MAX_RESULTS = 100;
const MAX_SEARCHED_BYTES = 5 * 1024 * 1024;

const limitOf = (given: number | undefined) => Math.min(1000, given && given > 0 ? Math.trunc(given) : MAX_RESULTS);

export interface Todo {
  id: number;
  task: string;
  priority: string;
  category: string;
  status: string;
  created_at: string;
  updated_at?: string;
}

interface EditArgs { filepath: string; old_string: string; new_string: string; replace_all?: boolean; force?: boolean }
interface GrepArgs { pattern: string; path?: string; glob?: string; case_insensitive?: boolean; max_results?: number }
interface GlobArgs { pattern: string; path?: string; max_results?: number }

/** The new text of `file`, and what to tell the model. */
function edited(file: TextFile, { filepath, old_string, new_string, replace_all = false }: EditArgs): { text: string; told: string } {
  const lf = (text: string) => (file.crlf ? text.replace(/\r\n/g, '\n') : text);
  const { text, count } = replaceText(file.text, lf(old_string), lf(new_string), replace_all, filepath);
  return { text, told: `Replaced ${count} ${count === 1 ? 'occurrence' : 'occurrences'} in ${filepath}\n${shortDiff(file.text, text)}` };
}

/** A file to search, here or in the place of `toolsRunOn`. */
interface Searched {
  path: string;
  /** As the model should see it. */
  name: string;
  relative: string;
  size: number;
}

/** Search `files`, of which `one` was named by itself. `read` gives the content of each that is left. */
async function search<T extends Searched>(
  { pattern, glob, case_insensitive = false, max_results }: GrepArgs, files: AsyncIterable<T> | Iterable<T>, one: boolean,
  read: (files: AsyncIterable<T>) => AsyncIterable<[file: T, bytes: Buffer]>,
): Promise<string> {
  const regex = toRegExp(pattern, case_insensitive);
  const matches = glob ? globMatcher(glob.includes('/') ? glob : `**/${glob}`) : () => true;
  const limit = limitOf(max_results);
  const found: string[] = [];
  const secret: string[] = [];
  let skipped = 0;
  async function* wanted() {
    for await (const file of files) {
      if (!matches(file.relative)) continue;
      if (!one && isSecretFile(file.path)) secret.push(file.name);
      else if (file.size > MAX_SEARCHED_BYTES) skipped++;
      else yield file;
    }
  }
  for await (const [{ name }, bytes] of read(wanted())) {
    const text = decode(bytes)?.text;
    if (text === undefined) continue;
    const lines = text.split('\n');
    for (const i of matchLines(regex, lines, limit + 1 - found.length)) {
      const line = lines[i].trimEnd();
      found.push(`${name}:${i + 1}: ${line.length > 500 ? `${line.slice(0, 500)}...` : line}`);
    }
    if (found.length > limit) break;
  }
  const notes = [
    ...(found.length > limit ? [`[Only the first ${limit} matches are shown. Use a narrower pattern or path.]`] : []),
    ...(skipped ? [`[${skipped} very large files were not searched.]`] : []),
    ...(secret.length ? [`[Not searched, because they can hold keys or passwords: ${secret.slice(0, 5).join(', ')}${secret.length > 5 ? ` and ${secret.length - 5} more` : ''}. To ask for one, give it as path.]`] : []),
  ];
  return [...(found.length ? found.slice(0, limit) : ['No matches found.']), ...notes].join('\n');
}

/** The names of `found`, newest first. */
function newest(found: Array<{ name: string; time: number }>, max_results?: number): string {
  if (found.length === 0) return 'No files found.';
  const limit = limitOf(max_results);
  found.sort((a, b) => b.time - a.time || (a.name < b.name ? -1 : 1));
  const names = found.slice(0, limit).map((file) => file.name);
  if (found.length > limit) names.push(`[Only the newest ${limit} of ${found.length} files are shown.]`);
  return names.join('\n');
}

const CUT = '[There are too many files here, and not all were looked at. Use a narrower path.]';

export function codingTools(options: LocalToolOptions | Workspace = {}) {
  const workspace = options instanceof Workspace ? options : new Workspace(options);
  const todoFile = () => path.join(getDataDir(), 'todos.json');
  const change = { category: 'coding', approval: 'high', parallel: false } as const;
  const look = { category: 'coding', restartSafe: true } as const;
  const LEVELS = { enum: ['low', 'medium', 'high'] };
  const STATES = ['pending', 'in_progress', 'completed', 'cancelled'];

  async function* filesIn(given: string, context?: ToolContext): AsyncGenerator<FoundFile> {
    const target = workspace.resolve(given);
    const stat = fs.statSync(target, { throwIfNoEntry: false });
    if (!stat) throw new Error(`Path not found: ${given}`);
    if (stat.isFile()) yield { full: target, relative: path.basename(target) };
    else yield* walk(target, context);
  }

  async function* searchedIn(given: string, context?: ToolContext): AsyncGenerator<Searched> {
    for await (const { full, relative } of filesIn(given, context)) {
      yield { path: full, name: workspace.show(full), relative, get size() { return fs.statSync(full, { throwIfNoEntry: false })?.size ?? 0; } };
    }
  }

  async function* readHere(files: AsyncIterable<Searched>): AsyncGenerator<[Searched, Buffer]> {
    for await (const file of files) {
      const bytes = await fs.promises.readFile(file.path).catch(() => undefined);
      if (bytes) yield [file, bytes];
    }
  }

  return {
    edit_file: alsoOnPlace(workspace, tool({
      ...change,
      name: 'edit_file',
      description: 'Change part of a text file by replacing one piece of text. The text to replace must occur once, so include enough of the lines around it. Copy it without line numbers.',
      parameters: fields({
        filepath: ['string', 'Path of the file, relative to the working folder'],
        old_string: ['string', 'The text to replace'],
        new_string: ['string', 'The text that takes its place'],
        'replace_all?': ['boolean', 'Replace every occurrence'],
        'force?': ['boolean', 'Edit the file even when it changed since it was read'],
      }),
      execute: (args: EditArgs) => {
        const target = workspace.resolve(args.filepath);
        const file = workspace.read(target);
        if (!args.force) workspace.assertUnchanged(target, file.text);
        const { text, told } = edited(file, args);
        fs.writeFileSync(target, encode({ ...file, text }));
        workspace.remember(target, text);
        return told;
      },
    }), async (place, args: EditArgs) => {
      const file = await place.read(args.filepath);
      if (!args.force) place.assertUnchanged(file, file.text);
      const { text, told } = edited(file, args);
      place.remember(await place.write(file.path, { ...file, text }), text);
      return told;
    }, true),

    apply_patch: alsoOnPlace(workspace, tool({
      ...change,
      name: 'apply_patch',
      description: `Create, change, move and delete several files in one step. Either all of it is done or nothing. Format:
*** Add File: path/new.txt
the whole content
*** Update File: path/old.txt
@@
lines to replace
===
new lines
*** Move File: old/path -> new/path
*** Delete File: path/unused.txt`,
      parameters: fields({
        patch: ['string', 'The patch'],
        'force?': ['boolean', 'Change files even when they changed since they were read'],
      }),
      execute: ({ patch, force = false }: { patch: string; force?: boolean }) => applyPatch(workspace, patch, force),
    }), (place, { patch, force = false }: { patch: string; force?: boolean }) => applyPatchOnPlace(place, patch, force), true),

    grep: alsoOnPlace(workspace, tool({
      ...look,
      name: 'grep',
      description: 'Search the content of files for a regular expression. Returns path:line: text.',
      parameters: fields({
        pattern: ['string', 'Regular expression'],
        'path?': ['string', 'File or folder to search. Default: the working folder'],
        'glob?': ['string', 'Only files whose name matches, such as "*.ts"'],
        'case_insensitive?': ['boolean', 'Ignore upper and lower case'],
        'max_results?': ['integer', `Default: ${MAX_RESULTS}`],
      }),
      execute: async (given: GrepArgs, context) => {
        const args = await workspace.askForSecret('grep', given, given.path ?? '.', context);
        const { path: where = '.' } = args;
        const one = fs.statSync(workspace.resolve(where), { throwIfNoEntry: false })?.isFile() ?? false;
        return search(args, searchedIn(where, context), one, readHere);
      },
    }), async (place, given: GrepArgs) => {
      let found = await place.walk(given.path ?? '.');
      const args = found.one ? await place.askForSecret('grep', given, given.path!, found.files[0]) : given;
      if (args.path !== given.path) found = await place.walk(args.path ?? '.');
      // Plain words are looked for there, so that only the files that have them are sent.
      const words = !args.case_insensitive && /^[\w \-"'=:<>,;#@!~%&/`]+$/.test(args.pattern) ? args.pattern : undefined;
      const answer = await search(args, found.files, found.one, (files) => place.contents(files, words));
      return found.cut ? `${answer}\n${CUT}` : answer;
    }),

    glob: alsoOnPlace(workspace, tool({
      ...look,
      name: 'glob',
      description: 'Find files by name pattern, such as "**/*.ts" or "src/**/test_*.py". Newest first.',
      parameters: fields({
        pattern: ['string', 'Glob pattern, relative to path'],
        'path?': ['string', 'Folder to search. Default: the working folder'],
        'max_results?': ['integer', `Default: ${MAX_RESULTS}`],
      }),
      execute: async ({ pattern, path: where = '.', max_results }: GlobArgs, context) => {
        const matches = globMatcher(pattern);
        const found: Array<{ name: string; time: number }> = [];
        for await (const { full, relative } of filesIn(where, context)) {
          if (matches(relative)) found.push({ name: workspace.show(full), time: fs.statSync(full, { throwIfNoEntry: false })?.mtimeMs ?? 0 });
        }
        return newest(found, max_results);
      },
    }), async (place, { pattern, path: where = '.', max_results }: GlobArgs) => {
      const matches = globMatcher(pattern);
      const { files, cut } = await place.walk(where);
      const found = files.filter(({ relative }) => matches(relative)).map(({ name, modified }) => ({ name, time: modified.getTime() }));
      return cut ? `${newest(found, max_results)}\n${CUT}` : newest(found, max_results);
    }),

    todo_add: tool({
      name: 'todo_add',
      category: 'planning',
      approval: 'low',
      description: 'Add a task to the to-do list.',
      parameters: fields({
        task: ['string', 'What is to be done'],
        'priority?': ['string', 'Default: medium', LEVELS],
        'category?': ['string', 'Default: general'],
      }),
      execute: ({ task, priority = 'medium', category = 'general' }: { task: string; priority?: string; category?: string }) =>
        updateJson(todoFile(), [] as Todo[], (todos) => {
          const todo: Todo = {
            id: todos.reduce((highest, { id }) => Math.max(highest, id), 0) + 1,
            task, priority, category, status: 'pending', created_at: new Date().toISOString(),
          };
          todos.push(todo);
          return { success: true, todo, total_todos: todos.length };
        }),
    }),

    todo_list: tool({
      name: 'todo_list',
      category: 'planning',
      restartSafe: true,
      description: 'The tasks on the to-do list.',
      parameters: fields({
        'status?': ['string', 'Only tasks in this state. Default: all', { enum: ['all', ...STATES] }],
        'category?': ['string', 'Only tasks of this category'],
      }),
      execute: ({ status = 'all', category }: { status?: string; category?: string }) => {
        const todos = readJson(todoFile(), [] as Todo[]).filter((todo) =>
          (status === 'all' || todo.status === status) && (!category || todo.category === category));
        return { todos, total: todos.length };
      },
    }),

    todo_update: tool({
      name: 'todo_update',
      category: 'planning',
      approval: 'low',
      description: 'Change a task on the to-do list. Only one task is in progress at a time: starting one puts the other back to pending.',
      parameters: fields({
        todo_id: ['integer', 'Id of the task'],
        'status?': ['string', 'New state', { enum: STATES }],
        'task?': ['string', 'New text'],
        'priority?': ['string', 'New priority', LEVELS],
      }),
      execute: ({ todo_id, status, task, priority }: { todo_id: number; status?: string; task?: string; priority?: string }) =>
        updateJson(todoFile(), [] as Todo[], (todos) => {
          const todo = todos.find(({ id }) => id === todo_id);
          if (!todo) throw new Error(`No task with id ${todo_id}`);
          if (status === 'in_progress') for (const other of todos) if (other.status === status) other.status = 'pending';
          Object.assign(todo, status && { status }, task && { task }, priority && { priority }, { updated_at: new Date().toISOString() });
          return { success: true, todo };
        }),
    }),
  };
}
