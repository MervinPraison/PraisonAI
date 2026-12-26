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
  // Windows writes `Path`, and a copy of `process.env` no longer ignores case.
  const [, places = ''] = Object.entries(env).find(([key]) => key === 'PATH' || (windows && key.toUpperCase() === 'PATH')) ?? [];
  const folders = /[/\\]/.test(name) ? [''] : places.split(windows ? ';' : ':').filter(Boolean);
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
 */
export async function commandToStart(
  [file, ...args]: readonly string[], env: NodeJS.ProcessEnv = process.env, platform: string = process.platform,
): Promise<{ command: string; args: string[]; shell: boolean }> {
  if (platform !== 'win32' || await programExists(file, env, platform)) return { command: file, args, shell: false };
  const quoted = [file, ...args].map((word) => (/^[\w.:\\/=@+,-]+$/.test(word) ? word : `"${word.replace(/"/g, '""')}"`));
  return { command: quoted.join(' '), args: [], shell: true };
}
