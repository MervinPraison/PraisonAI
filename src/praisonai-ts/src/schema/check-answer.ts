/**
 * Checks a structured answer against the schema that was asked for. The text is
 * given back as the model wrote it, so nothing is read loosely here; only what
 * JSON cannot hold, such as a date, counts in its JSON form. The one exception is
 * null for a field that may be left out: it is left out, in the text as well.
 */
import { check, describeIssues, placeOf, readAnswer, readJsonForm, type Limits } from './check-arguments';
import { allJsonIn } from './json-in-text';

/** `value` is what the schema made of the answer: defaults filled in, transforms applied. */
export type CheckedAnswer = { text: string; value: unknown } | { problem: string };

/**
 * The answer as JSON text that fits `schema`, or what is wrong with it. JSON
 * inside a code fence or a sentence counts, as in Python, and is taken out. Of
 * several, the last one that fits is the answer: an example or a draft comes first.
 * `decoded` says that the provider read the JSON already and found a string.
 */
export async function checkAnswer(schema: any, answer: string, decoded = false): Promise<CheckedAnswer> {
  // A string without its quotes can look like other JSON: `123`, `true`, `see [1]`.
  const asString = decoded ? await checkValue(schema, answer, answer) : undefined;
  if (asString && 'text' in asString) return asString;
  const found = allJsonIn(answer);
  let misfit: CheckedAnswer | undefined;
  for (const { value, text } of found) {
    const checked = await checkValue(schema, value, text);
    if ('text' in checked) return checked;
    misfit ??= checked;
  }
  if (misfit && found.length === 1) return misfit;
  if (!answer.trim()) return { problem: 'it is empty' };
  // The AI SDK gives a schema for a single string back without its quotes.
  const checked = asString ?? await checkValue(schema, answer, answer);
  return 'text' in checked ? checked : misfit ?? { problem: 'it is not valid JSON' };
}

/** Whether `value`, as JSON holds it, fits `schema`. `ofModel` is false for what a person or a program gave: null stays null there. */
export async function checkValue(schema: any, value: unknown, text: string, ofModel = true): Promise<CheckedAnswer> {
  const outcome = await check(schema, value, ofModel ? readAnswer : readJsonForm, limits);
  if ('issues' in outcome) {
    // A field that has to be there and is null was taken out on trial. Say what the model wrote, not that it is missing.
    const before = new Map(outcome.first?.map((issue) => [placeOf(issue), issue]));
    return { problem: describeIssues(outcome.issues.map((issue) => before.get(placeOf(issue)) ?? issue)) };
  }
  const kept = withoutRemoved(value, outcome.input);
  return { text: kept === value ? text : JSON.stringify(kept), value: outcome.value };
}

/** `value` without the fields that `repaired` does not have any more, or `value` itself. A date stays the text it was. */
function withoutRemoved(value: any, repaired: any): any {
  if (value === repaired || !value || !repaired || typeof value !== 'object' || typeof repaired !== 'object') return value;
  if (Array.isArray(value)) {
    if (!Array.isArray(repaired)) return value; // a set or a map
    const items = value.map((item, i) => withoutRemoved(item, repaired[i]));
    return items.some((item, i) => item !== value[i]) ? items : value;
  }
  const fields = Object.entries(value).filter(([key]) => key in repaired).map(([key, field]) => [key, withoutRemoved(field, repaired[key])] as const);
  const changed = fields.length < Object.keys(value).length || fields.some(([key, field]) => field !== value[key]);
  return changed ? Object.fromEntries(fields) : value;
}

/** An answer is held to the limits of a plain JSON Schema too. Others, such as `format`, are left alone. */
const limits: Limits = (schema, value, refuse) => {
  if (typeof value === 'number') {
    // OpenAPI 3.0 writes `exclusiveMinimum: true` beside `minimum`.
    if (value < schema.minimum || value <= bound(schema.exclusiveMinimum, schema.minimum)) refuse(`${value} is too small`);
    if (value > schema.maximum || value >= bound(schema.exclusiveMaximum, schema.maximum)) refuse(`${value} is too large`);
  } else if (typeof value === 'string') {
    // JSON Schema counts characters, not UTF-16 units.
    const length = schema.minLength === undefined && schema.maxLength === undefined ? 0 : [...value].length;
    if (length < schema.minLength) refuse(`is shorter than ${schema.minLength} characters`);
    if (length > schema.maxLength) refuse(`is longer than ${schema.maxLength} characters`);
    if (typeof schema.pattern === 'string' && matches(schema.pattern, value) === false) refuse(`does not match ${schema.pattern}`);
  } else if (Array.isArray(value)) {
    if (value.length < schema.minItems) refuse(`has fewer than ${schema.minItems} items`);
    if (value.length > schema.maxItems) refuse(`has more than ${schema.maxItems} items`);
  }
};

const bound = (exclusive: unknown, limit: number): number => (exclusive === true ? limit : exclusive === false ? NaN : exclusive as number);

/** `undefined` for a pattern this runtime cannot read. */
function matches(pattern: string, value: string): boolean | undefined {
  try {
    return new RegExp(pattern, 'u').test(value);
  } catch {
    return undefined;
  }
}
