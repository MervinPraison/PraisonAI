/**
 * What each provider refuses in the JSON Schema of a structured answer. The one
 * place for it. Checked 25 December 2026 against
 * https://developers.openai.com/api/docs/guides/structured-outputs#supported-schemas,
 * https://platform.claude.com/docs/en/build-with-claude/structured-outputs and
 * https://ai.google.dev/gemini-api/docs/structured-output.
 */

type Json = Record<string, any>;

/** Parts that no provider can keep to while it writes. A schema with one of them goes into the prompt only. */
const NOT_KEPT = [
  'not', 'allOf', 'if', 'patternProperties', 'prefixItems', 'contains', 'propertyNames', 'dependentRequired', 'dependentSchemas',
];
/** What OpenAI's strict mode refuses as well. */
const NOT_STRICT = [...NOT_KEPT, 'oneOf', 'default', 'uniqueItems', 'minProperties', 'maxProperties'];

const isObject = (value: unknown): value is Json => !!value && typeof value === 'object' && !Array.isArray(value);

/** Every schema in `schema`, itself included. Names of fields and definitions are no schemas. */
function* schemasIn(schema: unknown): Generator<Json> {
  if (!isObject(schema)) return;
  yield schema;
  for (const name of ['properties', '$defs', 'definitions']) {
    for (const each of Object.values(schema[name] ?? {})) yield* schemasIn(each);
  }
  for (const name of ['items', 'additionalProperties', 'anyOf', 'oneOf', ...NOT_KEPT]) {
    for (const each of [schema[name]].flat()) yield* schemasIn(each);
  }
}

/** OpenAI's strict mode wants every field required and every object closed. It refuses the request otherwise. */
export function fitsStrictMode(schema: unknown): boolean {
  if (!isObject(schema) || schema.type !== 'object') return false;
  for (const each of schemasIn(schema)) {
    if (NOT_STRICT.some((name) => name in each) || (each.format && !(FORMATS.has(each.format) && each.format !== 'uri'))) return false;
    if (each.type !== 'object' && !each.properties) continue;
    const names = Object.keys(each.properties ?? {});
    if (each.additionalProperties !== false || !names.every((name) => each.required?.includes(name))) return false;
  }
  return true;
}

/** Claude refuses all other keywords, with an error for the whole request. */
const CLAUDE_KEEPS = new Set(['type', 'properties', 'required', 'items', 'anyOf', '$ref', '$defs', 'definitions', 'enum', 'title', 'description', 'default', 'format', 'minItems']);
/** OpenAI has all of these but `uri`. */
const FORMATS = new Set(['date-time', 'time', 'date', 'duration', 'email', 'hostname', 'uri', 'ipv4', 'ipv6', 'uuid']);

/**
 * `schema` in the form that Claude or Gemini takes with the request, or
 * undefined when that cannot say it: a record or a schema within itself for
 * Claude, a field of any type for both. Limits such as `maximum` are left out
 * for Claude. The prompt holds the whole schema as well.
 */
export function schemaFor(provider: 'claude' | 'gemini', schema: unknown): Json | undefined {
  const claude = provider === 'claude';
  /** The definitions around the place that is being read, to find one within itself. */
  const within: string[] = [];
  /** The ones found to be right. Without it the work doubles with each one that uses another twice. */
  const known = new Set<string>();

  function read(given: unknown): Json {
    if (!isObject(given) || NOT_KEPT.some((name) => name in given)) throw CANNOT_SAY;
    const { const: only, oneOf, ...json } = given;
    if (only !== undefined) json.enum = [only];
    // Neither knows "exactly one". The check of the answer does.
    if (oneOf) json.anyOf = oneOf;
    if (!('type' in json || json.enum || json.anyOf || json.$ref)) throw CANNOT_SAY;

    if (claude) {
      if (json.$ref) follow(json.$ref);
      if (json.anyOf && (json.type || json.properties)) throw CANNOT_SAY;
      if (json.type === 'object' || json.properties) {
        if (!json.properties || json.additionalProperties) throw CANNOT_SAY;
      }
      if (!FORMATS.has(json.format)) delete json.format;
      if (json.minItems > 1) json.minItems = 1;
      for (const name of Object.keys(json)) if (!CLAUDE_KEEPS.has(name)) delete json[name];
      if (json.properties) json.additionalProperties = false;
    }
    for (const name of ['properties', '$defs', 'definitions']) {
      if (json[name]) json[name] = Object.fromEntries(Object.entries(json[name]).map(([key, each]) => [key, read(each)]));
    }
    if (json.items !== undefined) json.items = read(json.items);
    if (isObject(json.additionalProperties)) json.additionalProperties = read(json.additionalProperties);
    if (json.anyOf) json.anyOf = json.anyOf.map(read);
    return json;
  }

  /** Claude takes a definition, but not one that leads back to itself. */
  function follow(ref: string): void {
    if (known.has(ref)) return;
    const name = /^#\/(?:\$defs|definitions)\/([^/]+)$/.exec(ref)?.[1];
    const target = name && ((schema as Json).$defs?.[name] ?? (schema as Json).definitions?.[name]);
    if (!target || within.includes(ref)) throw CANNOT_SAY;
    within.push(ref);
    for (const each of schemasIn(target)) if (each.$ref) follow(each.$ref);
    within.pop();
    known.add(ref);
  }

  try {
    const json = read(schema);
    return json.type === 'object' ? json : undefined;
  } catch (error) {
    if (error === CANNOT_SAY) return undefined;
    throw error;
  }
}

const CANNOT_SAY = new Error('This schema cannot go with the request.');
