/**
 * `outputFile`: saving a finished task's answer.
 *
 * Port of `agents.py::save_output_to_file` and `utils/output_file.py`: the file
 * is replaced, `createDirectory` makes its folder, and it has to be inside the
 * project folder (`PRAISONAI_PROJECT_ROOT`, else the working directory).
 *
 * Loaded only when a task or an agent names a file. `fs` is asked for in the
 * function, so that an agent still loads in a web page.
 */

import type { Task, TaskOutput } from '../types';

/** The real path of `target`, following links in the part of it that exists. */
function realPathOf(target: string, fs: typeof import('fs'), path: typeof import('path')): string {
    try {
        return fs.realpathSync(target);
    } catch {
        const parent = path.dirname(target);
        return parent === target ? target : path.join(realPathOf(parent, fs, path), path.basename(target));
    }
}

type SavedOutput = Pick<TaskOutput, 'raw' | 'outputPydantic' | 'outputJson'>;

function textOf(output: SavedOutput): string {
    const structured = output.outputPydantic ?? output.outputJson;
    return structured === undefined ? output.raw : JSON.stringify(structured, null, 2);
}

/**
 * Write `output` to the file at `file`, and return the path written.
 * @throws when the file is outside the project folder or cannot be written.
 */
export async function writeTaskOutputFile(task: Pick<Task, 'createDirectory'>, file: string, output: SavedOutput): Promise<string> {
    const fs = await import('fs');
    const path = await import('path');
    const root = realPathOf(path.resolve(process.env.PRAISONAI_PROJECT_ROOT || process.cwd()), fs, path);
    const asked = path.resolve(root, file);
    const target = realPathOf(asked, fs, path);
    const inside = path.relative(root, target);
    // A link that points at a missing file resolves to itself; writing would follow it.
    const isLink = fs.lstatSync(target, { throwIfNoEntry: false })?.isSymbolicLink() ?? false;
    if (inside === '' || inside === '..' || inside.startsWith(`..${path.sep}`) || path.isAbsolute(inside) || isLink) {
        throw new Error(`${asked} is outside the project folder ${root}. Set PRAISONAI_PROJECT_ROOT to a folder that contains it`);
    }
    const folder = path.dirname(target);
    if (task.createDirectory) fs.mkdirSync(folder, { recursive: true });
    else if (!fs.existsSync(folder)) {
        throw new Error(`the folder ${folder} does not exist. Set \`createDirectory: true\` on the task to have it made`);
    }
    fs.writeFileSync(target, textOf(output), 'utf8');
    return target;
}
