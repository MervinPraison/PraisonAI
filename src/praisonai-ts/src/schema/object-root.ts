/**
 * OpenAI takes a schema for an answer only when its root is an object and no
 * union, and so do servers that follow it. Any other schema, such as a list, goes
 * there as the one field of an object, and the answer is taken out of it again,
 * so nobody but the model sees that object. Servers that take any root take this one too.
 *
 * Checked 25 December 2026 against
 * https://developers.openai.com/api/docs/guides/structured-outputs#supported-schemas.
 * Claude and Gemini get such a schema in the prompt (`llm/providers/schema-rules.ts`).
 */
import { jsonIn } from './json-in-text';

type Json = Record<string, any>;

/** A name that an answer hardly has as its only field by itself. */
const FIELD = 'final_answer';
const TYPES = new Set(['array', 'string', 'number', 'integer', 'boolean', 'null']);
const NOT_AT_ROOT = ['anyOf', 'oneOf', 'allOf', 'not', 'enum', 'const', '$ref'];

/** What is no schema that we know, and an object without `type`, go out as they are. */
const needsWrap = (schema: Json): boolean =>
  [schema.type].flat().some((type) => TYPES.has(type)) || NOT_AT_ROOT.some((name) => name in schema);

/** `schema` with an object as its root, and whether that took a wrapper. */
export function withObjectRoot(schema: Json): { schema: Json; wrapped: boolean } {
  if (!schema || !needsWrap(schema)) return { schema, wrapped: false };
  const { $schema: _dialect, ...json } = schema;
  // Definitions stay at the root, where references look for them. A reference to the
  // schema itself, or into it, needs it to be a definition too: OpenAI takes no other.
  const text = JSON.stringify(json);
  const moved = text.replace(/"\$ref":"#(?!\/(?:\$defs|definitions)\/)/g, `"$ref":"#/$defs/${FIELD}`);
  const { $defs, definitions, ...answer } = JSON.parse(moved);
  const refersToItself = moved !== text;
  return {
    schema: {
      type: 'object',
      properties: { [FIELD]: refersToItself ? { $ref: `#/$defs/${FIELD}` } : answer },
      required: [FIELD],
      additionalProperties: false,
      ...(refersToItself ? { $defs: { ...$defs, [FIELD]: answer } } : $defs && { $defs }),
      ...(definitions && { definitions }),
    },
    wrapped: true,
  };
}

/** What a model put into the wrapper. A server that did not look at the schema may answer without one. */
export function unwrapped(answer: any): any {
  const isWrapper = answer && typeof answer === 'object' && !Array.isArray(answer) && FIELD in answer && Object.keys(answer).length === 1;
  return isWrapper ? answer[FIELD] : answer;
}

/** The same for the answer as text, which stays as it is when there is no wrapper. */
export function unwrappedText(text: string): string {
  const found = jsonIn(text);
  const value = unwrapped(found?.value);
  return found && value !== found.value ? JSON.stringify(value) : text;
}
