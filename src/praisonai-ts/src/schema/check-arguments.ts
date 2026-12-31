/**
 * Checks what a model sent against a tool's schema, before the tool runs.
 *
 * A schema object (zod 3 and 4, or any Standard Schema such as Valibot and
 * ArkType) does its own checking and gives its own result: defaults filled in,
 * transforms applied. A plain JSON Schema is checked here for the mistakes that
 * models make: a missing field, a wrong type, a value that is not in the list.
 *
 * JSON has no dates, and models write `"5"` for 5 or null for "left out". Where
 * a value fits once it is read that way, it is, as in Python; anything else goes
 * back to the model as an error. Answers are checked with the same code: see
 * check-answer.ts, which adds the limits (`minimum`, `pattern`, ...).
 */
import { jsonSchemaOf } from './to-json-schema';

export class ToolValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ToolValidationError';
  }
}

/** Parameter schemas that were guessed, so arguments are not held to them. */
export const UNCHECKED = new WeakSet<object>();

const hasOwn = (value: object, key: PropertyKey) => Object.prototype.hasOwnProperty.call(value, key);

interface Issue {
  message: string;
  path?: ReadonlyArray<unknown>;
  expected?: unknown;
  /** The issues of each option of a union: zod 4, zod 3 and Valibot. */
  errors?: Issue[][];
  unionErrors?: Array<{ issues: Issue[] }>;
  issues?: Issue[];
}
/** `input` is what was sent, after its repair. `first` is what was wrong before that. */
type Outcome = { value: unknown; input?: unknown } | { issues: ReadonlyArray<Issue>; first?: ReadonlyArray<Issue> };

/**
 * The arguments to call a tool with. Throws a {@link ToolValidationError} that
 * names every field that does not fit. Only an object is checked: a model never
 * sends anything else, while code that calls a tool itself may.
 */
export async function checkArguments(schema: any, args: any, toolName: string): Promise<any> {
  if (!schema || UNCHECKED.has(schema) || !args || typeof args !== 'object' || Array.isArray(args)) return args;
  const outcome = await check(schema, args, readLoosely);
  if ('issues' in outcome) throw new ToolValidationError(`Invalid arguments for tool '${toolName}': ${describeIssues(outcome.issues)}`);
  return outcome.value;
}

/** More rules for a plain JSON Schema, applied to each value whose type fits. */
export type Limits = (schema: any, value: any, refuse: (message: string) => void) => void;

/**
 * Check `input`. A value that does not fit is given to `read`, which may know what
 * it stands for, and the result is checked again. With `limits` a plain JSON Schema
 * is applied in full; without, fields it does not know are let through.
 */
export async function check(schema: any, input: unknown, read: Read, limits?: Limits): Promise<Outcome> {
  let first: ReadonlyArray<Issue> | undefined;
  for (let round = 0; ; round++) {
    const outcome = await validate(schema, input, limits);
    if (!('issues' in outcome)) return { value: outcome.value, input };
    first ??= outcome.issues;
    if (round === 3) return { ...outcome, first };
    const repaired = outcome.issues.reduce<any>((value, issue) => repair(value, issue, read), input);
    if (repaired === input) return { ...outcome, first };
    input = repaired;
  }
}

/** Where in the input an issue is. */
export const placeOf = (issue: Issue): string => JSON.stringify(keysOf(issue).map(String));

/** What is wrong, in words for the model. */
export function describeIssues(issues: ReadonlyArray<Issue>): string {
  return issues.slice(0, 10).map(issue => {
    const path = keysOf(issue).join('.');
    return path ? `${path}: ${issue.message}` : issue.message;
  }).join('; ');
}

async function validate(schema: any, input: unknown, limits?: Limits): Promise<Outcome> {
  const standard = schema['~standard'];
  if (typeof standard?.validate === 'function') {
    const outcome = await standard.validate(input);
    return outcome.issues ? { issues: outcome.issues } : { value: outcome.value };
  }
  if (typeof schema.safeParseAsync === 'function') { // zod before 3.24
    const outcome = await schema.safeParseAsync(input);
    return outcome.success ? { value: outcome.data } : { issues: outcome.error.issues };
  }
  if (schema.jsonSchema && typeof schema.validate === 'function') { // jsonSchema() of the AI SDK
    const outcome = await schema.validate(input);
    return outcome.success ? { value: outcome.value } : { issues: [{ message: String(outcome.error?.message ?? outcome.error) }] };
  }
  const issues: Issue[] = [];
  const root = jsonSchemaOf(schema.jsonSchema ?? schema);
  checkJson(root, input, [], issues, { root, limits });
  return issues.length ? { issues } : { value: input };
}

// ------------------------------------------------------------- plain JSON Schema

const JSON_TYPES: Record<string, (value: any) => boolean> = {
  string: value => typeof value === 'string',
  number: value => typeof value === 'number',
  integer: value => Number.isInteger(value),
  boolean: value => typeof value === 'boolean',
  null: value => value === null,
  array: Array.isArray,
  object: value => typeof value === 'object' && value !== null && !Array.isArray(value),
};

interface Rules { root: any; limits?: Limits }

/** Add what is wrong with `value` to `issues`. `path` is shared, so an issue takes a copy. */
function checkJson(schema: any, value: any, path: PropertyKey[], issues: Issue[], rules: Rules): void {
  if (schema === false && rules.limits) return refuse(issues, path, 'is not allowed');
  if (!schema || typeof schema !== 'object') return;
  if (typeof schema.$ref === 'string' && /^#(\/|$)/.test(schema.$ref)) {
    const before = issues.length;
    checkJson(targetOf(schema.$ref, rules.root), value, path, issues, rules);
    if (issues.length > before) return;
  }
  if (value === null && schema.nullable) return;

  const { type } = schema;
  if (type !== undefined && !(Array.isArray(type) ? type.some(one => hasType(one, value)) : hasType(type, value))) {
    const types: string[] = Array.isArray(type) ? type : [type];
    const received = value === null ? 'null' : Array.isArray(value) ? 'array' : typeof value;
    return refuse(issues, path, `expected ${types.join(' or ')}, received ${received === 'number' && types.includes('integer') ? value : received}`, types[0]);
  }
  const allowed = Array.isArray(schema.enum) ? schema.enum : 'const' in schema ? [schema.const] : undefined;
  if (allowed && !allowed.some((one: unknown) => same(one, value))) return refuse(issues, path, `expected one of ${JSON.stringify(allowed)}`);
  if (Array.isArray(schema.allOf)) for (const part of schema.allOf) checkJson(part, value, path, issues, rules);
  if (Array.isArray(schema.anyOf)) checkOptions(schema.anyOf, value, path, issues, rules);
  // Only of an answer is it asked that no second one fits. A choice by `discriminator` (OpenAPI) need not say what tells its options apart.
  if (Array.isArray(schema.oneOf)) checkOptions(schema.oneOf, value, path, issues, rules, Boolean(rules.limits) && !schema.discriminator);

  if (Array.isArray(value)) {
    const { items } = schema;
    const byPosition = schema.prefixItems ?? (Array.isArray(items) ? items : []);
    const others = Array.isArray(items) ? undefined : items;
    value.forEach((item, i) => checkField(i < byPosition.length ? byPosition[i] : others, item, i, path, issues, rules));
  } else if (value && typeof value === 'object') {
    if (Array.isArray(schema.required)) {
      for (const key of schema.required) {
        if (!hasOwn(value, key) || value[key] === undefined) refuse(issues, [...path, key], 'required, but missing');
      }
    }
    const { properties, additionalProperties } = schema;
    for (const key of Object.keys(value)) {
      if (value[key] === undefined) continue;
      if (properties && hasOwn(properties, key)) checkField(properties[key], value[key], key, path, issues, rules);
      else if (!schema.patternProperties) checkField(additionalProperties, value[key], key, path, issues, rules);
    }
  }
  rules.limits?.(schema, value, message => refuse(issues, path, message));
}

function refuse(issues: Issue[], path: PropertyKey[], message: string, expected?: unknown): void {
  issues.push({ path: [...path], message, expected });
}

/** What `#/$defs/name` points at. */
function targetOf(ref: string, root: any): any {
  return ref.split('/').slice(1).reduce((at, key) => at?.[decodeURIComponent(key).replace(/~1/g, '/').replace(/~0/g, '~')], root);
}

/** A type JSON Schema does not have says nothing we could hold the model to. */
function hasType(type: string, value: unknown): boolean {
  return !hasOwn(JSON_TYPES, type) || JSON_TYPES[type](value);
}

/** Equal as JSON, whatever the order of the keys. */
function same(a: any, b: any): boolean {
  if (a === b || !a || !b || typeof a !== 'object' || typeof b !== 'object') return a === b;
  const keys = Object.keys(a);
  return Array.isArray(a) === Array.isArray(b) && keys.length === Object.keys(b).length &&
    keys.every(key => hasOwn(b, key) && same(a[key], b[key]));
}

function checkField(schema: any, value: any, key: PropertyKey, path: PropertyKey[], issues: Issue[], rules: Rules): void {
  if (schema === undefined || schema === true) return;
  path.push(key);
  checkJson(schema, value, path, issues, rules);
  path.pop();
}

/** `anyOf`: one option has to fit. `onlyOne`, for `oneOf`: and no other. */
function checkOptions(options: any[], value: any, path: PropertyKey[], issues: Issue[], rules: Rules, onlyOne = false): void {
  const failures: Issue[][] = [];
  const fitting: any[] = [];
  for (const option of options) {
    // Quickly, or every node of a tree would be checked against every kind of node.
    if (fitting.length && isOtherKind(option, value, rules.root)) continue;
    const found: Issue[] = [];
    checkJson(option, value, path, found, rules);
    if (found.length) {
      failures.push(found);
    } else {
      if (!onlyOne) return;
      fitting.push(option);
    }
  }
  if (fitting.length) {
    if (fitting.length > 1 && fitting.filter(option => isCheckedInFull(option, rules.root)).length > 1) {
      refuse(issues, path, 'fits more than one of the forms of which it may be only one');
    }
    return;
  }
  // Say what is wrong with the option it was meant to be, if that is clear.
  const near = failures.filter(found => found.some(issue => issue.path!.length > path.length));
  if (near.length === 1) {
    issues.push(...near[0]);
  } else if (failures.length) {
    const message = [...new Set(failures.flat().map(issue => issue.message))].join(', or ');
    issues.push({ path: [...path], message, unionErrors: failures.map(found => ({ issues: found })) });
  }
}

/** Rules that are not checked here. Two forms with one of them may differ in just that. */
const NOT_CHECKED = [
  'format', 'multipleOf', 'uniqueItems', 'minProperties', 'maxProperties', 'not', 'if', 'patternProperties', 'contains', 'propertyNames',
  'dependentRequired', 'dependentSchemas', 'dependencies', 'unevaluatedProperties', 'unevaluatedItems', 'additionalItems',
];

/** Whether a field such as `type: { const: 'circle' }` says that `value` is not this option. */
function isOtherKind(option: any, value: any, root: any): boolean {
  if (!value || typeof value !== 'object') return false;
  const { properties } = (typeof option?.$ref === 'string' ? targetOf(option.$ref, root) : option) ?? {};
  return Object.entries<any>(properties ?? {}).some(([key, field]) => {
    const allowed = Array.isArray(field?.enum) ? field.enum : field && typeof field === 'object' && 'const' in field ? [field.const] : undefined;
    return allowed && hasOwn(value, key) && value[key] !== null && !allowed.some((one: unknown) => same(one, value[key]));
  });
}

function isCheckedInFull(schema: any, root: any, seen = new Set<unknown>()): boolean {
  if (!schema || typeof schema !== 'object' || seen.has(schema)) return true;
  seen.add(schema);
  if (Array.isArray(schema)) return schema.every(each => isCheckedInFull(each, root, seen));
  if (NOT_CHECKED.some(rule => rule in schema)) return false;
  if (typeof schema.$ref === 'string') {
    const target = targetOf(schema.$ref, root);
    if (!target || !isCheckedInFull(target, root, seen)) return false;
  }
  return [...Object.values(schema.properties ?? {}), schema.items, schema.prefixItems, schema.additionalProperties, schema.anyOf, schema.oneOf, schema.allOf]
    .every(each => isCheckedInFull(each, root, seen));
}

// ------------------------------------------- values that JSON or a model writes differently

const REMOVE = Symbol('remove');

/** `value` read as the type a schema asks for; `undefined` when that is not what it says. */
type Read = (expected: unknown, value: unknown) => unknown;

/** `an Array` (ArkType) and `Date` (Valibot) both become the plain lower-case name. */
const typeName = (expected: unknown): string => String(expected).toLowerCase().replace(/^an? /, '');

/** The types that JSON does not have, as {@link toJsonSchema} describes them to the model. */
export const readJsonForm: Read = (expected, value) => {
  const type = typeName(expected);
  if (Array.isArray(value)) {
    if (type === 'set') return new Set(value);
    return type === 'map' && value.every(entry => Array.isArray(entry) && entry.length === 2) ? new Map(value) : undefined;
  }
  if (type === 'bigint' && (Number.isInteger(value) || /^-?\d+$/.test(String(value)))) return BigInt(value as string);
  if (type !== 'date' || typeof value !== 'string' || !value.trim()) return undefined;
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? undefined : date;
};

/** Of an answer: models write null for a field they leave out. */
export const readAnswer: Read = (expected, value) => (value === null ? REMOVE : readJsonForm(expected, value));

/** Also the ways in which models write numbers, booleans, objects and "left out". */
const readLoosely: Read = (expected, value) => {
  if (value === null) return REMOVE;
  if (typeof value !== 'string' || !value.trim()) return readJsonForm(expected, value);
  const type = typeName(expected);
  switch (type) {
    case 'number':
    case 'integer':
    case 'int': {
      const number = /^\s*-?\d+(\.\d+)?(e[+-]?\d+)?\s*$/i.test(value) ? Number(value) : NaN;
      return Math.abs(number) <= Number.MAX_SAFE_INTEGER ? number : undefined;
    }
    case 'boolean':
      return /^true$/i.test(value) ? true : /^false$/i.test(value) ? false : undefined;
    case 'array':
    case 'object':
    case 'record':
      try {
        const parsed: unknown = JSON.parse(value);
        return JSON_TYPES[type === 'array' ? 'array' : 'object'](parsed) ? parsed : undefined;
      } catch {
        return undefined;
      }
    default:
      return readJsonForm(expected, value);
  }
};

/** `input` with the value behind `issue` read as the schema wants it, or `input` itself. */
function repair(input: any, issue: Issue, read: Read): any {
  const keys = keysOf(issue);
  if (keys.length) {
    const fixed = replaceAt(input, keys, value => read(issue.expected, value));
    if (fixed !== input) return fixed;
  }
  for (const nested of issue.unionErrors?.flatMap(error => error.issues) ?? issue.errors?.flat() ?? issue.issues ?? []) {
    // zod 3 gives the path from the top, the others from the union on.
    const fixed = repair(input, issue.unionErrors ? nested : { ...nested, path: [...keys, ...keysOf(nested)] }, read);
    if (fixed !== input) return fixed;
  }
  return input;
}

function replaceAt(node: any, [key, ...rest]: PropertyKey[], read: (value: unknown) => unknown): any {
  if (!node || typeof node !== 'object' || !hasOwn(node, key)) return node;
  const value = rest.length ? replaceAt(node[key], rest, read) : read(node[key]);
  if (value === undefined || value === node[key] || (value === REMOVE && Array.isArray(node))) return node;
  const copy = Array.isArray(node) ? [...node] : { ...node };
  if (value === REMOVE) delete copy[key];
  else copy[key] = value;
  return copy;
}

/** Standard Schema allows a path of keys, or of `{ key }`. */
function keysOf(issue: Issue): PropertyKey[] {
  return (issue.path ?? []).map(part => (part && typeof part === 'object' && 'key' in part ? part.key : part) as PropertyKey);
}
