/**
 * The words of a command line such as `npx -y my-server "/my files"`, as
 * Python's `shlex.split`: nothing is expanded. A backslash outside quotes is
 * part of the path on Windows.
 */
export function splitCommand(line: string): string[] {
  const words: string[] = [];
  let word: string | undefined;
  let quote = '';
  for (let i = 0; i < line.length; i++) {
    const char = line[i];
    if (quote) {
      if (char === quote) quote = '';
      else if (char === '\\' && quote === '"' && /["\\]/.test(line[i + 1] ?? '')) word += line[++i];
      else word += char;
    } else if (char === '"' || char === "'") {
      quote = char;
      word ??= '';
    } else if (/\s/.test(char)) {
      if (word !== undefined) words.push(word);
      word = undefined;
    } else if (char === '\\' && process.platform !== 'win32' && i + 1 < line.length) {
      word = (word ?? '') + line[++i];
    } else {
      word = (word ?? '') + char;
    }
  }
  if (quote) throw new Error(`The command has a ${quote} without its pair: ${line}`);
  if (word !== undefined) words.push(word);
  return words;
}
