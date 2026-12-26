import { nodeBuiltin } from './node-builtin';

/**
 * Whether `spawn(name)` would find a program. `which` is not there on Windows.
 * There only `.exe` and `.com` count: Node starts the `.cmd` files of npm with a
 * shell only, which would read the arguments as commands.
 */
export async function programExists(name: string, env: NodeJS.ProcessEnv = process.env, platform: string = process.platform): Promise<boolean> {
  const { accessSync, constants, statSync } = await nodeBuiltin('fs');
  const windows = platform === 'win32';
  const names = !windows || /\.(?:exe|com)$/i.test(name) ? [name] : [`${name}.com`, `${name}.exe`];
  // Windows writes `Path`, and a copy of `process.env` no longer ignores case. Of two spellings `spawn` takes the first in order.
  const [key] = Object.keys(env).filter((one) => one === 'PATH' || (windows && one.toUpperCase() === 'PATH')).sort();
  // An empty entry is the current folder, but not on Windows.
  const folders = /[/\\]/.test(name) ? [''] : env[key]?.split(windows ? ';' : ':').filter((one) => one || !windows) ?? [];
  return folders.some((folder) => names.some((one) => {
    const file = folder ? `${folder}/${one}` : one;
    try {
      accessSync(file, constants.X_OK);
      return statSync(file).isFile();
    } catch {
      return false;
    }
  }));
}

/**
 * What to give to `spawn` for the words of a command that a person wrote. On
 * Windows `npm`, `npx` and the like are `.cmd` files, which only a shell starts,
 * and a shell gets one line: the words are put in quotes, so that a space or an
 * `&` stays in its word. Not for words that a model chose: `%NAME%` is still filled in.
 * A line break would end the line, so it is an error there.
 */
export async function commandToStart(
  [file, ...args]: readonly string[], env: NodeJS.ProcessEnv = process.env, platform: string = process.platform,
): Promise<{ command: string; args: string[]; shell: boolean }> {
  if (platform !== 'win32' || await programExists(file, env, platform)) return { command: file, args, shell: false };
  const words = [file.replace(/\//g, '\\'), ...args]; // `cmd.exe` reads `a/b` as the program `a`
  if (words.some((word) => /[\r\n]/.test(word))) {
    throw new Error(`"${file}" is started through the shell of Windows, which cannot pass on a word with a line break`);
  }
  // Backslashes before a quote are doubled: a single one would make the quote a part of the word.
  const quoted = words.map((word) => (/^[\w.:\\/@+-]+$/.test(word) ? word : `"${word.replace(/(\\*)"/g, '$1$1""').replace(/\\+$/, '$&$&')}"`));
  return { command: quoted.join(' '), args: [], shell: true };
}
