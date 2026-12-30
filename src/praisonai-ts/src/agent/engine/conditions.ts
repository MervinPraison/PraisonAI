/**
 * The conditions written as text: `when()` and `if:` in a flow, `condition:` and
 * `until:` in a workflow file, and `when` of a team's Task.
 *
 * Python: `praisonaiagents.conditions.evaluator.evaluate_condition`. One comparison:
 *
 *   {{score}} > 80              numbers; also >=, <, <=
 *   {{status}} == approved      the same number or text; also !=. === and !== keep "80" and 80 apart
 *   {{answer}} contains yes     yes in {{answer}}
 *   {{answer}} not contains no  does not contain; no not in {{answer}} (beyond Python)
 *   {{premium}}                 there is a value, and it is not false, 0, no, off, none or null
 *
 * Beyond Python, a condition without any `{{ }}` names its variable directly
 * (`score > 80`), and quotes around a text do not count (`{{kind}} == "bug"`).
 * `and`, `or`, `not` and brackets cannot be read: the condition is false, with a warning.
 * They are words like others in a quoted text, and in one that names no variable (`{{title}} == rock and roll`).
 */

import { Logger } from '../../utils/logger';

/** The value of `path` in `scope`: a key, or `key.field.field`. `length` also works on a text. */
export function nestedValue(path: string, scope: Record<string, any>): any {
  if (Object.prototype.hasOwnProperty.call(scope, path)) return scope[path];
  let value: any = scope;
  for (const part of path.split('.')) {
    if (value === null || (typeof value !== 'object' && !(typeof value === 'string' && part === 'length'))) return undefined;
    value = value[part];
  }
  return typeof value === 'function' ? undefined : value;
}

/** `value` as the text that takes the place of its `{{name}}`. */
export function valueText(value: unknown): string {
  if (value === null || value === undefined) return '';
  if (typeof value === 'object') {
    try {
      return JSON.stringify(value);
    } catch {
      return String(value);
    }
  }
  return String(value);
}

const PLACEHOLDER = /\{\{([^}]+)\}\}/g;
const OPERATOR = /\s(?:does\s+not\s+contain|not\s+contains|contains|not\s+in|in)\s|===|!==|>=|<=|==|!=|>|</i;
const NUMBER = /^[+-]?(\d+(\.\d*)?|\.\d+)(e[+-]?\d+)?$/i;
const QUOTED = /^(["'])(.*)\1$/s;
const JOINED = /\s(?:and|or)\s|&&|\|\|/i;
const FALSY = new Set(['', 'false', 'no', 'off', 'none', 'null', 'undefined']);

const unquoted = (text: string): string => text.replace(QUOTED, '$2');
const isTrue = (text: string): boolean => !FALSY.has(text.toLowerCase()) && !(NUMBER.test(text) && Number(text) === 0);

function ordered(op: string, left: number | string, right: number | string): boolean {
  switch (op) {
    case '>': return left > right;
    case '>=': return left >= right;
    case '<': return left < right;
    default: return left <= right;
  }
}

/**
 * Evaluate `condition` with the values in `variables`. What cannot be read is false.
 *
 * @param previousOutput - the value of `previous_output`. Default: the variable of that name.
 */
export function evaluateWhen(condition: unknown, variables: Record<string, any> = {}, previousOutput?: unknown): boolean {
  if (typeof condition === 'boolean') return condition;
  if (typeof condition !== 'string') return false;
  const given = previousOutput !== undefined && previousOutput !== null;
  const scope = given ? { ...variables, previous_output: previousOutput } : variables ?? {};
  const bare = !condition.includes('{{');
  const lookup = (name: string): any => nestedValue(name, scope);
  const fill = (text: string): string => text.replace(PLACEHOLDER, (_match, name: string) => valueText(lookup(name.trim())));
  const unreadable = (why: string): false => {
    void Logger.warnAlways(`Condition '${condition}' cannot be read, so it is false. ${why}`);
    return false;
  };

  // The operator is searched in the template only, never in a value or a quoted text.
  const masked = condition
    .replace(PLACEHOLDER, (match) => '\0'.repeat(match.length))
    .replace(/(^|[^\w])("[^"]*"|'[^']*')(?!\w)/g, (match, before: string) => before + '\0'.repeat(match.length - before.length));
  const found = OPERATOR.exec(masked);
  const oneOnly = 'It can make one comparison only: there is no `and`, `or`, `not` or bracket. Quote a text that has them';

  if (!found) {
    const text = condition.trim();
    if (!bare && /^[!(]|\b(?:not|and|or)\b|&&|\|\|/i.test(masked.trim())) return unreadable(oneOnly);
    if (!bare || QUOTED.test(text)) return isTrue(unquoted(fill(text).trim()));
    const value = lookup(text);
    if (value !== undefined) return isTrue(valueText(value).trim());
    if (/\s|^[!(]/.test(text)) return unreadable('Use one comparison, such as score >= 80');
    return /^(true|yes|on)$/i.test(text) || (NUMBER.test(text) && Number(text) !== 0);
  }

  const op = found[0].trim().toLowerCase();
  const equality = op[0] === '=' || op[0] === '!';
  const isIn = /\bin$/.test(op);
  const word = isIn || op.includes('contain');
  const from = condition.slice(0, found.index).trim();
  const to = condition.slice(found.index + found[0].length).trim();

  // More than one comparison. Beside `==` and `contains`, such words can also be part of the text to
  // compare with, unless they stand next to a value.
  const maskedFrom = masked.slice(0, found.index).trim();
  const maskedTo = masked.slice(found.index + found[0].length).trim();
  const isValue = (part: string): boolean => {
    const operand = part.replace(/^[\s(]*(?:not\s+|!)?[\s(]*/i, '');
    return operand[0] === '\0' || (bare && lookup(operand.replace(/[\s)]+$/, '')) !== undefined);
  };
  const isCompound = (side: string, first: number): boolean => {
    if (bare && lookup(side) !== undefined) return false;
    const parts = side.split(JOINED);
    return (/^[\s(]*(?:not\s|!)/i.test(side) && isValue(side)) || (parts.length > 1 && (!(equality || word)
      || parts.slice(first).some(isValue) || (bare && parts.slice(1).some((part) => OPERATOR.test(part)))));
  };
  const open = (side: string): number => side.split('(').length - side.split(')').length;
  if (isCompound(maskedFrom, 0) || isCompound(maskedTo, 1) || (word && /\0\s+(?:is|(?:is\s+)?not)$/i.test(maskedFrom))
    || (maskedFrom[0] === '(' && open(maskedFrom) > 0 && open(maskedTo) < 0)) {
    return unreadable(oneOnly);
  }

  // Without `{{ }}`, one side is the name of a variable: the left one, or the right one of
  // `yes in answer` and `80 < score`. The other side is a text.
  const isLiteral = QUOTED.test(from) || NUMBER.test(from);
  const nameSide = isIn ? (isLiteral || lookup(from) === undefined || lookup(to) !== undefined ? 'to' : 'from')
    : isLiteral && !word ? 'to' : 'from';
  const operand = (text: string, side: 'from' | 'to'): any => {
    if (QUOTED.test(text)) return fill(unquoted(text));
    const only = /^\{\{([^}]+)\}\}$/.exec(text);
    if (only) return lookup(only[1].trim());
    if (NUMBER.test(text)) return Number(text);
    const names = bare && side === nameSide;
    // Comparing a size with a word makes no sense, so there a known name is a variable on both sides.
    const value = names || !(equality || word) ? lookup(text) : undefined;
    if (value !== undefined) return value;
    if (/^(true|false)$/i.test(text)) return text.toLowerCase() === 'true';
    // Prose to search in stays a text. An unknown name has no value.
    return names && !(word && /\s/.test(text)) ? undefined : fill(text);
  };
  const left = operand(from, 'from');
  const right = operand(to, 'to');
  const leftText = valueText(left).trim();
  const rightText = valueText(right).trim();
  const negated = op[0] === '!' || (word && /\bnot\b/.test(op));

  const asksForNothing = (text: string): boolean => /^(null|""|'')$/.test(text);
  if (equality && (asksForNothing(from) || asksForNothing(to))) {
    const [asked, text, value] = asksForNothing(to) ? [to, leftText, left] : [from, rightText, right];
    // `===` keeps null, an empty text and a value that is not there apart.
    if (op.length === 3) return (value === (asked === 'null' ? null : '')) !== negated;
    return (text === '' || (asked === 'null' && text === 'null')) !== negated;
  }
  // Python: a comparison with a value that is not there is false.
  if (!leftText || !rightText) return bare && negated;

  if (word) {
    const [needle, text] = isIn ? [leftText, rightText] : [rightText, leftText];
    return text.toLowerCase().includes(needle.toLowerCase()) !== negated;
  }
  if (op === '===' || op === '!==') return (left === right) !== negated;
  const numbers = NUMBER.test(leftText) && NUMBER.test(rightText);
  if (equality) {
    const same = numbers ? Number(leftText) === Number(rightText) : unquoted(leftText) === unquoted(rightText);
    return same !== negated;
  }
  if (numbers) return ordered(op, Number(leftText), Number(rightText));
  // Two texts, such as dates. A number and a text have no order.
  return bare && !NUMBER.test(leftText) && !NUMBER.test(rightText) && ordered(op, leftText, rightText);
}
