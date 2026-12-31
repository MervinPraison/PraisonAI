/** Schemas that are no object, in the form that OpenAI takes, and the answers to them. */
import { z } from 'zod/v4';
import { toJsonSchema } from '../../../src/schema/to-json-schema';
import { unwrapped, unwrappedText, withObjectRoot } from '../../../src/schema/object-root';

const object = { type: 'object', properties: { a: { type: 'string' } }, required: ['a'] };

it('leaves an object as it is, and what it does not know', () => {
  for (const schema of [object, { properties: object.properties }, { type: 'json_schema', json_schema: {} }]) {
    expect(withObjectRoot(schema)).toEqual({ schema, wrapped: false });
    expect(withObjectRoot(schema).schema).toBe(schema);
  }
});

it.each([
  [{ type: 'array', items: object }],
  [{ type: 'string', enum: ['a', 'b'] }],
  [{ enum: ['a', 1] }],
  [{ type: ['object', 'null'], properties: {} }],
  [{ anyOf: [object, { type: 'null' }] }],
  [{ ...object, oneOf: [{ required: ['a'] }] }],
])('puts %j into an object', (schema) => {
  expect(withObjectRoot({ $schema: 'x', ...schema })).toEqual({
    wrapped: true,
    schema: { type: 'object', properties: { final_answer: schema }, required: ['final_answer'], additionalProperties: false },
  });
});

it('keeps every reference right', () => {
  const definitions = { node: { type: 'object', properties: { next: { $ref: '#/definitions/node' } } } };
  expect(withObjectRoot({ $ref: '#/definitions/node', definitions }).schema)
    .toMatchObject({ properties: { final_answer: { $ref: '#/definitions/node' } }, definitions });

  const list = { type: 'array', items: { anyOf: [{ type: 'string' }, { $ref: '#' }] } };
  expect(withObjectRoot(list).schema).toMatchObject({
    properties: { final_answer: { $ref: '#/$defs/final_answer' } },
    $defs: { final_answer: { type: 'array', items: { anyOf: [{ type: 'string' }, { $ref: '#/$defs/final_answer' }] } } },
  });

  type Tree = Array<string | Tree>;
  const Tree: z.ZodType<Tree> = z.lazy(() => z.array(z.union([z.string(), Tree])));
  const { schema } = withObjectRoot(toJsonSchema(Tree)) as any;
  const refs = [...JSON.stringify(schema).matchAll(/"\$ref":"#\/([^"]+)"/g)].map(([, path]) => path.split('/').reduce((at: any, key) => at?.[key], schema));
  expect(refs.length).toBeGreaterThan(0);
  expect(refs).not.toContain(undefined);
});

it('takes the answer out, and leaves an answer without the wrapper alone', () => {
  expect(unwrapped({ final_answer: 0 })).toBe(0);
  expect(unwrappedText('{"final_answer":["a"]}')).toBe('["a"]');
  expect(unwrappedText('```json\n{ "final_answer": "Paris" }\n```')).toBe('"Paris"');
  for (const text of ['[1, 2]', '"Paris"', '{"a":1}', '{"final_answer":1,"a":2}', '{"final_answer":[1,', 'I cannot.', '', 'null']) expect(unwrappedText(text)).toBe(text);
});
