/**
 * The one place that turns a tool's parameter schema into JSON Schema.
 *
 * Accepts zod 3, zod 4 (also `zod/v4` from zod 3.25, and zod mini), any library
 * with a Standard JSON Schema (`~standard.jsonSchema`) or a `toJSONSchema()`
 * method, and plain JSON Schema, which is returned untouched.
 *
 * zod is never imported here: zod 4.2+ schemas convert themselves, and older
 * ones are read through their public definition. A schema that cannot be
 * converted throws; it never becomes an empty parameter list.
 *
 * The result describes what the model has to SEND, so a field with a default
 * is optional and a transformed field has the type it had before the transform.
 * An optional field or union member that JSON cannot carry is left out; a
 * required one throws.
 */

type Json = Record<string, any>;

/** zod types with no JSON form. zod's own converter would turn them into `{}`. */
const NO_JSON_FORM = new Set([
  'symbol', 'undefined', 'void', 'nan', 'function', 'transform', 'map', 'set',
]);

/** zod types of which a model can never send a value. */
const NEVER_SENT = new Set(['undefined', 'void', 'never', 'nan', 'symbol', 'function']);

/** Top-level types that mean "this tool takes no arguments". */
const NO_ARGUMENTS = new Set(['undefined', 'void', 'never', 'null']);

/** zod string formats that are also JSON Schema formats. */
const FORMATS: Record<string, string> = {
  email: 'email', url: 'uri', uuid: 'uuid', guid: 'uuid', datetime: 'date-time', date: 'date',
  time: 'time', duration: 'duration', ipv4: 'ipv4', ipv6: 'ipv6',
};
const JSON_FORMATS = new Set(Object.values(FORMATS));

/** Whether `value` is a schema object that needs converting (not plain JSON Schema). */
export function isSchemaObject(value: any): boolean {
  if (!value || (typeof value !== 'object' && typeof value !== 'function')) return false;
  return isZod(value) || typeof value.toJSONSchema === 'function' || !!value['~standard'];
}

function isZod(value: any): boolean {
  return !!value && typeof value === 'object' && (!!value._zod?.def || typeof value._def?.typeName === 'string');
}

/** Convert any supported schema to JSON Schema (draft 7). Throws when it cannot. */
export function toJsonSchema(schema: any): Json {
  if (isZod(schema)) {
    if (typeof schema.toJSONSchema !== 'function') return readZod(schema);
    try {
      return zod4ToJsonSchema(schema);
    } catch {
      return readZod(schema); // leaves out what may be left out, or says what is wrong
    }
  }
  const standard = schema?.['~standard']?.jsonSchema;
  if (typeof standard?.input === 'function') return withoutDialect(standard.input({ target: 'draft-07' }));
  if (typeof schema?.toJSONSchema === 'function') return withoutDialect(schema.toJSONSchema());
  // jsonSchema() of the AI SDK.
  if (schema?.jsonSchema && typeof schema.jsonSchema === 'object' && typeof schema.jsonSchema.then !== 'function') {
    return withoutDialect(schema.jsonSchema);
  }
  if (schema?.['~standard']?.vendor === 'valibot') {
    throw new TypeError('wrap the Valibot schema in toStandardJsonSchema() of @valibot/to-json-schema');
  }
  // A JSON Schema may carry helper functions; without `properties` it is some other library's schema.
  const validator = typeof schema?.parse === 'function' || typeof schema?.validate === 'function';
  if (!schema || typeof schema !== 'object' || Array.isArray(schema) || isSchemaObject(schema) ||
      (validator && !schema.properties)) {
    throw new TypeError('expected a zod schema or a JSON Schema object');
  }
  if (Object.values(schema).some(isZod)) {
    throw new TypeError('wrap the zod fields in z.object({ ... })');
  }
  return schema;
}

const converted = new WeakMap<object, Json>();

/** `schema` as JSON Schema, for a model or a check. A schema object is converted once; the result is only read. */
export function jsonSchemaOf(schema: any): any {
  // jsonSchema() of the AI SDK holds the schema in a field.
  if (!isSchemaObject(schema) && typeof schema?.jsonSchema !== 'object') return schema;
  let json = converted.get(schema);
  if (!json) converted.set(schema, json = toJsonSchema(schema));
  return json;
}

/** Whether `value` says what it describes the way a JSON Schema does, also inside jsonSchema() of the AI SDK. */
export function looksLikeJsonSchema(value: unknown): value is Json {
  return !!value && typeof value === 'object' && (Array.isArray((value as Json).required) ||
    ['type', 'properties', 'additionalProperties', '$schema', 'anyOf', 'oneOf', 'allOf', '$ref', 'enum', 'const', 'jsonSchema'].some(key => key in value));
}

/** Whether `value` is a schema of any supported kind. `{ name: z.string() }` is none: its fields need a `z.object()`. */
export function isSchema(value: unknown): boolean {
  return isSchemaObject(value) || looksLikeJsonSchema(value);
}

/**
 * Convert a tool's `parameters`. Always an object schema with `properties` and
 * `required`, because model APIs accept nothing else at the top level.
 * `owner` names the tool in the error, e.g. `Tool 'weather'`.
 */
export function toToolParameters(schema: any, owner: string): any {
  if (!schema || (isZod(schema) && NO_ARGUMENTS.has(typeOf(schema)))) {
    return { type: 'object', properties: {}, required: [] };
  }
  try {
    const converted = toJsonSchema(schema);
    if (converted === schema) return schema;
    const json = flattenRoot(converted);
    // z.any() / z.unknown(): the tool takes whatever the model sends.
    const anything = Object.keys(json).every(key => key === 'description');
    if (json.type !== 'object' && !anything) {
      throw new TypeError('the top level must be an object; wrap it in z.object({ ... })');
    }
    return { ...json, type: 'object', properties: json.properties ?? {}, required: json.required ?? [] };
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    throw new TypeError(`${owner}: cannot turn its parameters into JSON Schema: ${reason}`);
  }
}

function withoutDialect(json: Json): Json {
  const { $schema, ...rest } = json;
  return rest;
}

/** Model APIs reject `$ref`, `allOf` and `anyOf` at the top level, so resolve them there. */
function flattenRoot(json: Json, definitions: Json = json.definitions ?? {}): Json {
  const name = /^#\/definitions\/(.+)$/.exec(json.$ref ?? '')?.[1];
  if (name && definitions[name]) {
    const { $ref, ...rest } = json;
    return flattenRoot({ ...definitions[name], ...rest }, definitions);
  }
  for (const [key, merge] of [['allOf', joinObjects], ['anyOf', eitherObject]] as const) {
    if (!Array.isArray(json[key])) continue;
    const { [key]: list, ...rest } = json;
    const parts = list.map((part: Json) => flattenRoot(part, definitions)).filter((part: Json) => part.type !== 'null');
    if (parts.length && parts.every((part: Json) => part.type === 'object')) return { ...(parts.length === 1 ? parts[0] : merge(parts)), ...rest };
  }
  return json;
}

/** Every schema given for each field, in order. */
function fieldsOf(parts: Json[]): Map<string, Json[]> {
  const fields = new Map<string, Json[]>();
  for (const part of parts) {
    for (const [key, value] of Object.entries<Json>(part.properties ?? {})) {
      fields.set(key, [...(fields.get(key) ?? []), value]);
    }
  }
  return fields;
}

/** One object with the fields of all `parts` (an intersection). */
function joinObjects(parts: Json[]): Json {
  const properties = Object.fromEntries([...fieldsOf(parts)].map(([key, all]) => [key, all.length === 1 ? all[0] : { allOf: all }]));
  return { type: 'object', properties, required: [...new Set(parts.flatMap(part => part.required ?? []))] };
}

/** One object that allows each of `parts` (a union): only what all of them require is required. */
function eitherObject(parts: Json[]): Json {
  const properties = Object.fromEntries([...fieldsOf(parts)].map(([key, all]) => {
    const distinct = distinctSchemas(all);
    if (distinct.length === 1) return [key, distinct[0]];
    // The field that tells the options apart: { enum: ['a'] } or { enum: ['b'] }.
    const onlyValues = distinct.every(one => one.enum && one.type === distinct[0].type && Object.keys(one).length === 2);
    return [key, onlyValues
      ? { type: distinct[0].type, enum: [...new Set(distinct.flatMap(one => one.enum))] }
      : { anyOf: distinct }];
  }));
  const required = (parts[0].required ?? []).filter((key: string) => parts.every(part => part.required?.includes(key)));
  return { type: 'object', properties, required };
}

function distinctSchemas(all: Json[]): Json[] {
  return [...new Map(all.map(one => [JSON.stringify(one), one])).values()];
}

// ------------------------------------------------------- zod 4.2+: its own converter

function zod4ToJsonSchema(schema: any): Json {
  return withoutDialect(schema.toJSONSchema({
    target: 'draft-7',
    io: 'input',
    // Dates and big integers have a usable JSON form; `override` supplies it
    // and rejects everything else zod itself cannot represent.
    unrepresentable: 'any',
    override: ({ zodSchema, jsonSchema, path }: { zodSchema: any; jsonSchema: Json; path?: unknown[] }) => {
      const def = zodSchema._zod.def;
      if (NO_JSON_FORM.has(def.type) || (def.type === 'literal' && def.values.includes(undefined))) {
        throw noJsonForm(def.type, path);
      }
      if (def.type === 'date') Object.assign(jsonSchema, { type: 'string', format: 'date-time' });
      if (def.type === 'bigint') jsonSchema.type = 'integer';
      tidy(jsonSchema, def.type);
    },
  }));
}

/** Rewrite the few forms that some model APIs reject, and drop built-in noise. */
function tidy(json: Json, type: string): void {
  if (type === 'tuple' && Array.isArray(json.items)) {
    const { items, additionalItems } = json;
    delete json.additionalItems;
    Object.assign(json, tupleItems(items, additionalItems));
  }
  if (type === 'literal' && 'const' in json) {
    json.enum = [json.const];
    delete json.const;
  }
  if (type === 'union' && json.oneOf) {
    json.anyOf = json.oneOf;
    delete json.oneOf;
  }
  if (json.minimum === Number.MIN_SAFE_INTEGER) delete json.minimum;
  if (json.maximum === Number.MAX_SAFE_INTEGER) delete json.maximum;
  // zod adds its own long regular expression next to a standard format.
  if (type === 'string' && json.pattern && JSON_FORMATS.has(json.format)) delete json.pattern;
  // z.array().readonly() is about the parsed value, not about what may be sent.
  if (type === 'readonly') delete json.readOnly;
  if (type === 'record' && json.propertyNames && !json.propertyNames.enum) delete json.propertyNames;
}

/** Positional `items` arrays are rejected by several model APIs; one item schema is not. */
function tupleItems(items: Json[], rest: Json | undefined): Json {
  const choices = [...items, ...(rest ? [rest] : [])];
  const distinct = distinctSchemas(choices);
  return {
    items: distinct.length === 1 ? distinct[0] : distinct.length ? { anyOf: distinct } : {},
    minItems: items.length,
    ...(rest ? {} : { maxItems: items.length }),
  };
}

function noJsonForm(type: string, path: unknown[] = []): TypeError {
  return new TypeError(`zod type '${type}'${path.length ? ` at '${path.join('.')}'` : ''} has no JSON form`);
}

// ------------------------- zod 3, zod 4.0/4.1, zod/v4 of zod 3.25, zod mini: read them

interface Reader {
  /** Schemas being read, with the definition name given once one refers to itself. */
  open: Map<object, string | undefined>;
  /** Finished schemas that refer to themselves, with their definition name. */
  named: Map<object, string>;
  definitions: Json;
  path: string[];
}

function readZod(schema: any): Json {
  const reader: Reader = { open: new Map(), named: new Map(), definitions: {}, path: [] };
  const json = read(schema, reader);
  return Object.keys(reader.definitions).length ? { ...json, definitions: reader.definitions } : json;
}

function read(schema: any, reader: Reader): Json {
  const { open, named, definitions } = reader;
  if (named.has(schema)) return { $ref: `#/definitions/${named.get(schema)}` };
  if (open.has(schema)) {
    const name = open.get(schema) ?? `schema${[...open.values()].filter(Boolean).length + named.size}`;
    open.set(schema, name);
    return { $ref: `#/definitions/${name}` };
  }
  open.set(schema, undefined);
  let json = readType(schema, reader);
  const description = describe(schema);
  if (description) json = { ...json, description };
  const name = open.get(schema);
  open.delete(schema);
  if (!name) return json;
  definitions[name] = json;
  named.set(schema, name);
  return { $ref: `#/definitions/${name}` };
}

function describe(schema: any): string | undefined {
  const own = schema._def?.description ?? schema.description;
  if (own || !schema._zod) return own;
  // zod mini has no `description`; its registry is shared through globalThis.
  return (globalThis as any).__zod_globalRegistry?.get?.(schema)?.description;
}

function readType(schema: any, reader: Reader): Json {
  const v4 = !!schema._zod;
  const def = v4 ? schema._zod.def : schema._def;
  // zod 3 'ZodString' and zod 4 'string' both become 'string'.
  const type: string = v4 ? def.type : def.typeName.replace(/^Zod/, '').toLowerCase();
  const at = (key: string, child: any): Json => {
    reader.path.push(key);
    const json = read(child, reader);
    reader.path.pop();
    return json;
  };

  switch (type) {
    case 'string':
      return readString(def, v4);
    case 'number':
    case 'bigint':
      return readNumber(def, v4, type);
    case 'boolean':
    case 'null':
      return { type };
    case 'date':
      return { type: 'string', format: 'date-time' };
    case 'any':
    case 'unknown':
    case 'custom': // your own check, on any value
      return {};
    case 'never':
      return { not: {} };
    case 'literal':
      return enumOf(v4 ? def.values : [def.value], reader);
    case 'enum':
    case 'nativeenum':
      return enumOf(enumValues(def.entries ?? def.values), reader);
    case 'object': {
      const properties: Json = {};
      const required: string[] = [];
      for (const [key, field] of Object.entries(typeof def.shape === 'function' ? def.shape() : def.shape)) {
        const optional = mayBeLeftOut(field);
        if (optional && isNeverSent(field)) continue;
        properties[key] = at(key, field);
        if (!optional) required.push(key);
      }
      const extra = def.catchall && typeOf(def.catchall) !== 'never' ? at('*', def.catchall) : undefined;
      return {
        type,
        properties,
        required,
        ...(extra && Object.keys(extra).length ? { additionalProperties: extra } : {}),
        ...(v4 && def.catchall && !extra ? { additionalProperties: false } : {}),
      };
    }
    case 'array':
      return { type, items: at('[]', v4 ? def.element : def.type), ...readLength(def, v4, 'Items') };
    case 'set':
      return { type: 'array', uniqueItems: true, items: at('[]', def.valueType) };
    case 'map':
      return { type: 'array', items: { type: 'array', ...tupleItems([at('key', def.keyType), at('value', def.valueType)], undefined) } };
    case 'tuple':
      return {
        type: 'array',
        ...tupleItems(def.items.map((item: any, i: number) => at(String(i), item)), def.rest ? at('[]', def.rest) : undefined),
      };
    case 'record': {
      const keys = def.keyType ? at('key', def.keyType) : {};
      return {
        type: 'object',
        ...(keys.enum ? { propertyNames: keys } : {}),
        additionalProperties: at('*', def.valueType),
      };
    }
    case 'union':
    case 'discriminatedunion': {
      const options = [...def.options.values()].filter(option => !isNeverSent(option));
      if (options.length === 0) break;
      return { anyOf: options.map((option: any, i: number) => at(String(i), option)) };
    }
    case 'intersection': {
      const parts = [at('0', def.left), at('1', def.right)];
      return parts.every(part => part.type === 'object' && part.properties) ? joinObjects(parts) : { allOf: parts };
    }
    case 'nullable':
      return { anyOf: [read(def.innerType, reader), { type: 'null' }] };
    case 'optional':
    case 'nonoptional':
    case 'readonly':
    case 'catch':
      return read(def.innerType, reader);
    case 'default':
    case 'prefault':
      return withDefault(read(def.innerType, reader), v4 ? def.defaultValue : def.defaultValue());
    case 'lazy':
      return read(def.getter(), reader);
    case 'promise':
      return read(v4 ? def.innerType : def.type, reader);
    case 'branded':
      return read(def.type, reader);
    case 'effects': // zod 3 refine / transform / preprocess
      return read(def.schema, reader);
    case 'pipe': // z.preprocess(): the first half has no type, the second half says what is expected
      return read(typeOf(def.in) === 'transform' ? def.out : def.in, reader);
    case 'pipeline':
      return read(def.in, reader);
    case 'template_literal':
      return { type: 'string', pattern: schema._zod.pattern?.source };
    default:
      break;
  }
  throw noJsonForm(type, reader.path);
}

function typeOf(schema: any): string {
  return schema._zod ? schema._zod.def.type : String(schema._def?.typeName).replace(/^Zod/, '').toLowerCase();
}

/** Whether no JSON value fits this schema. */
function isNeverSent(schema: any): boolean {
  const type = typeOf(schema);
  const wrapped = ['optional', 'default', 'readonly'].includes(type);
  return wrapped ? isNeverSent((schema._zod?.def ?? schema._def).innerType) : NEVER_SENT.has(type);
}

/** Whether the model may leave this field out. */
function mayBeLeftOut(schema: any, seen = new Set<unknown>()): boolean {
  if (schema._zod) {
    const { optin, def } = schema._zod;
    // Newer zod 4 wants the key there, holding undefined: JSON can only leave it out.
    return optin !== undefined || def.type === 'undefined' ||
      (def.type === 'union' && def.options.some((option: any) => mayBeLeftOut(option)));
  }
  if (seen.has(schema)) return false;
  seen.add(schema);
  const def = schema._def;
  const inner = (child: any) => mayBeLeftOut(child, seen);
  switch (typeOf(schema)) {
    case 'optional':
    case 'default':
    case 'undefined':
      return true;
    case 'nullable':
    case 'readonly':
      return inner(def.innerType);
    case 'effects':
      return inner(def.schema);
    case 'branded':
      return inner(def.type);
    case 'pipeline':
      return inner(def.in);
    case 'lazy':
      return inner(def.getter());
    case 'union':
      return def.options.some(inner);
    default:
      return false;
  }
}

function withDefault(json: Json, value: unknown): Json {
  try {
    const text = JSON.stringify(value);
    return text === undefined ? json : { ...json, default: JSON.parse(text) };
  } catch {
    return json; // e.g. a bigint default: optional, but not expressible
  }
}

function enumValues(values: any): unknown[] {
  if (Array.isArray(values)) return values;
  // A numeric TypeScript enum also maps each number back to its name; skip those.
  return Object.entries(values)
    .filter(([key]) => typeof values[values[key]] !== 'number')
    .map(([, value]) => value);
}

function enumOf(values: unknown[], reader: Reader): Json {
  const plain = values.map(value => (typeof value === 'bigint' ? Number(value) : value));
  const types = new Set(plain.map(value => (value === null ? 'null' : typeof value)));
  if (types.has('undefined') || types.has('symbol')) throw noJsonForm('literal', reader.path);
  return types.size === 1 ? { type: [...types][0], enum: plain } : { enum: plain };
}

/** zod 4 keeps limits as checks, and `z.email()` / `z.int()` are checks themselves. */
function zod4Checks(def: any): any[] {
  return [...(def.check ? [def] : []), ...(def.checks ?? []).map((check: any) => check._zod.def)];
}

function readLength(def: any, v4: boolean, unit: 'Length' | 'Items'): Json {
  const json: Json = {};
  const min = (value: number) => { json[`min${unit}`] = value; };
  const max = (value: number) => { json[`max${unit}`] = value; };
  if (v4) {
    for (const check of zod4Checks(def)) {
      if (check.check === 'min_length') min(check.minimum);
      if (check.check === 'max_length') max(check.maximum);
      if (check.check === 'length_equals') { min(check.length); max(check.length); }
    }
  } else if (unit === 'Items') {
    if (def.minLength) min(def.minLength.value);
    if (def.maxLength) max(def.maxLength.value);
    if (def.exactLength) { min(def.exactLength.value); max(def.exactLength.value); }
  } else {
    for (const check of def.checks ?? []) {
      if (check.kind === 'min' || check.kind === 'length') min(check.value);
      if (check.kind === 'max' || check.kind === 'length') max(check.value);
    }
  }
  return json;
}

// zod 3 tools already run against APIs that take only part of JSON Schema (the
// Gemini API refuses `exclusiveMinimum`, `multipleOf` and most `format`s), so
// for zod 3 only limits that every API takes are added.

function readString(def: any, v4: boolean): Json {
  const json: Json = { type: 'string', ...readLength(def, v4, 'Length') };
  if (!v4) return json;
  const patterns: string[] = [];
  for (const check of zod4Checks(def)) {
    if (check.check !== 'string_format') continue;
    if (FORMATS[check.format]) json.format = FORMATS[check.format];
    else if (check.pattern) patterns.push(check.pattern.source);
  }
  if (patterns.length === 1) json.pattern = patterns[0];
  if (patterns.length > 1) json.allOf = patterns.map(pattern => ({ type: 'string', pattern }));
  return json;
}

function readNumber(def: any, v4: boolean, type: string): Json {
  const json: Json = { type: type === 'bigint' ? 'integer' : 'number' };
  const checks = v4 ? zod4Checks(def) : def.checks ?? [];
  if (checks.some((c: any) => c.kind === 'int' || (c.check === 'number_format' && c.format.includes('int')))) {
    json.type = 'integer';
  }
  for (const check of checks) {
    const value = Number(check.value);
    const lower = check.kind === 'min' || check.check === 'greater_than';
    if (lower || check.kind === 'max' || check.check === 'less_than') {
      const bound = lower ? 'minimum' : 'maximum';
      if (check.inclusive) json[bound] = value;
      else if (v4) json[lower ? 'exclusiveMinimum' : 'exclusiveMaximum'] = value;
      else if (json.type === 'integer') json[bound] = lower ? Math.floor(value) + 1 : Math.ceil(value) - 1;
    }
    if (check.check === 'multiple_of') json.multipleOf = value;
  }
  return json;
}
