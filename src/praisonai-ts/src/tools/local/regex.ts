/** Regular expressions that a model wrote: some take for ever on some lines, so each search has a time limit. */
import * as vm from 'vm';

export function toRegExp(pattern: string, ignoreCase = false): RegExp {
  if (!pattern) throw new Error('pattern is empty');
  if (pattern.length > 1000) throw new Error('pattern is too long');
  const inline = /^\(\?i\)/.test(pattern); // Python and ripgrep write it this way.
  try {
    return new RegExp(inline ? pattern.slice(4) : pattern, ignoreCase || inline ? 'i' : '');
  } catch (error) {
    throw new Error(`Invalid pattern: ${(error as Error).message}`);
  }
}

/** The indexes of the first `limit` lines that match. Stops after a second. */
export function matchLines(pattern: RegExp, lines: readonly string[], limit = Infinity): number[] {
  const search = () => {
    const found: number[] = [];
    for (let i = 0; i < lines.length && found.length < limit; i++) if (pattern.test(lines[i])) found.push(i);
    return found;
  };
  try {
    return vm.runInNewContext('search()', { search }, { timeout: 1000 });
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ERR_SCRIPT_EXECUTION_TIMEOUT') throw new Error('The pattern takes too long. Use a simpler one.');
    throw error;
  }
}
