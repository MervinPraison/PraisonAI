/**
 * The items of a loop in a flow: `over` names a variable, or a step whose answer is
 * the list (Python: `_parse_list_from_string`). Loaded by the first loop that runs.
 */

import { WorkflowStepError } from './patterns';
import type { WorkflowContext } from './index';
import type { Loop } from './loop';
import { flowVariables } from './step-prompt';

/** Longest text searched for a list, and most characters read while searching, so that odd text costs little time. */
const MAX_TEXT = 1_000_000;
const MAX_READ = 5_000_000;

/** The index just after the bracket that closes the one at `start`, or -1. */
function endOfList(text: string, start: number): number {
  let depth = 0;
  let quoted = false;
  for (let i = start; i < text.length; i++) {
    const char = text[i];
    if (quoted) {
      if (char === '\\') i++;
      else if (char === '"') quoted = false;
    } else if (char === '"') quoted = true;
    else if (char === '[') depth++;
    else if (char === ']' && --depth === 0) return i + 1;
  }
  return -1;
}

function jsonList(text: string): any[] | undefined {
  try {
    const parsed = JSON.parse(text);
    return Array.isArray(parsed) ? parsed : undefined;
  } catch {
    return undefined;
  }
}

/** The first list written as JSON inside `text`, which may have words around it or be in a code block. */
function embeddedList(text: string): any[] | undefined {
  let read = 0;
  for (let start = text.indexOf('['); start !== -1 && read < MAX_READ; start = text.indexOf('[', start + 1)) {
    const end = endOfList(text, start);
    read += (end === -1 ? text.length : end) - start;
    const list = end === -1 ? undefined : jsonList(text.slice(start, end));
    if (list && list.length > 0) return list;
  }
  return undefined;
}

/** A flat list with single quotes, as models that think in Python write it: `['a', "b", 3]`. */
function quotedList(text: string): string[] | undefined {
  const start = text.indexOf("['");
  if (start === -1) return undefined;
  const item = /\s*(?:'((?:[^'\\]|\\.)*)'|"((?:[^"\\]|\\.)*)"|([\w.+-]+))\s*(,|\])/y;
  const items: string[] = [];
  item.lastIndex = start + 1;
  for (let found = item.exec(text); found; found = item.exec(text)) {
    items.push((found[1] ?? found[2] ?? found[3]).replace(/\\(.)/g, '$1'));
    if (found[4] === ']') return items;
  }
  return undefined;
}

export function parseListFromString(raw: string): any[] {
  const text = raw.trim();
  const whole = text.startsWith('[') ? jsonList(text) : undefined;
  if (whole) return whole;
  if (text.length <= MAX_TEXT && text.includes('[')) {
    const list = embeddedList(text) ?? quotedList(text);
    if (list) return list;
  }
  const lines = text.split('\n').map((line) => line.trim()).filter(Boolean);
  if (lines.length > 1) return lines;
  return text.split(',').map((part) => part.trim()).filter(Boolean);
}

/** @throws WorkflowStepError when `over` names nothing, so that a typing error does not look like an empty list. */
export async function resolveLoopItems(loop: Loop, context: WorkflowContext): Promise<any[]> {
  const { over } = loop.config;
  if (!over) return loop.getItems(context);
  const variables: Record<string, any> = { input: context.input, ...flowVariables(context) };
  const value = variables[over];
  if (value === null) return [];
  if (value === undefined) {
    const known = Object.keys(variables).filter((name) => variables[name] !== undefined).sort();
    throw new WorkflowStepError(`loop over '${over}': no such workflow variable. Known: ${known.join(', ') || 'none'}`);
  }
  if (typeof value === 'string') return parseListFromString(value);
  if (!Array.isArray(value)) throw new WorkflowStepError(`loop over '${over}': the variable is not a list`);
  return value;
}
