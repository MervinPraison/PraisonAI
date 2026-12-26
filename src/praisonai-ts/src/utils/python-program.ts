/**
 * The name of Python 3 on this system. The installer for Windows has only `python`:
 * `python3` there is a link that opens the Microsoft Store. A function, because a web page has no `process`.
 */
export const pythonProgram = (): string => (process.platform === 'win32' ? 'python' : 'python3');
