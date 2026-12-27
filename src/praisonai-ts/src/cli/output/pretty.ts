/**
 * Pretty output formatting for CLI. Colours are plain ANSI codes, so nothing
 * has to be installed or loaded for them.
 */

const CODES = {
  green: [32, 39], red: [31, 39], yellow: [33, 39], blue: [34, 39], cyan: [36, 39], gray: [90, 39], bold: [1, 22],
} as const;

/** Colour a terminal, not a file or a pipe. NO_COLOR and FORCE_COLOR decide first. */
function useColor(stream: { isTTY?: boolean }): boolean {
  const { NO_COLOR, FORCE_COLOR, TERM } = process.env;
  if (NO_COLOR) return false;
  if (FORCE_COLOR !== undefined) return FORCE_COLOR !== '0' && FORCE_COLOR !== 'false';
  return stream.isTTY === true && TERM !== 'dumb';
}

function paint(color: keyof typeof CODES, text: string, stream: { isTTY?: boolean } = process.stdout): string {
  const [open, close] = CODES[color];
  return useColor(stream) ? `\x1b[${open}m${text}\x1b[${close}m` : text;
}

export async function success(message: string): Promise<void> {
  console.log(`${paint('green', '✓')} ${message}`);
}

export async function error(message: string): Promise<void> {
  console.error(`${paint('red', '✗', process.stderr)} ${message}`);
}

export async function warn(message: string): Promise<void> {
  console.warn(`${paint('yellow', '⚠', process.stderr)} ${message}`);
}

export async function info(message: string): Promise<void> {
  console.log(`${paint('blue', 'ℹ')} ${message}`);
}

export async function heading(message: string): Promise<void> {
  console.log(`\n${paint('bold', message)}\n`);
}

export async function dim(message: string): Promise<void> {
  console.log(paint('gray', message));
}

export async function highlight(message: string): Promise<void> {
  console.log(paint('cyan', message));
}

export async function plain(message: string): Promise<void> {
  console.log(message);
}

export async function newline(): Promise<void> {
  console.log();
}

/**
 * Print a table
 */
export function table(headers: string[], rows: string[][]): void {
  // Calculate column widths
  const widths = headers.map((h, i) => {
    const maxRowWidth = Math.max(...rows.map(r => (r[i] || '').length));
    return Math.max(h.length, maxRowWidth);
  });

  // Print header
  const headerLine = headers.map((h, i) => h.padEnd(widths[i])).join('  ');
  console.log(headerLine);
  console.log('-'.repeat(headerLine.length));

  // Print rows
  for (const row of rows) {
    const line = row.map((cell, i) => (cell || '').padEnd(widths[i])).join('  ');
    console.log(line);
  }
}

/**
 * Print a key-value list
 */
export async function keyValue(items: Record<string, string | number | boolean>): Promise<void> {
  const maxKeyLen = Math.max(...Object.keys(items).map(k => k.length));
  
  for (const [key, value] of Object.entries(items)) {
    console.log(`  ${paint('cyan', key.padEnd(maxKeyLen))}  ${value}`);
  }
}
