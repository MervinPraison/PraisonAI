/**
 * Every tool schema goes through one converter. These cases run on each zod
 * flavour the installed package offers: zod 3, zod 4, and zod 4 converting
 * itself (the `toJSONSchema()` method that zod 4.2+ puts on every schema).
 */
import { z as z3 } from 'zod';
import { toJsonSchema, toToolParameters } from '../../../src/schema/to-json-schema';
import { createTool, tool } from '../../../src/tools';
import { createCustomTool } from '../../../src/tools/builtins/custom';

let z4: any;
try {
  z4 = require('zod/v4');
} catch {
  // zod before 3.25 has no zod 4 inside
}

const obj = (properties: Record<string, any>, required: string[] = Object.keys(properties)) =>
  ({ type: 'object', properties, required });

const convert = (schema: any) => toToolParameters(schema, "Tool 'demo'");

const flavours: Array<[string, any, (schema: any) => any]> = [['zod 3', z3, s => s]];
if (z4) {
  flavours.push(['zod 4', z4, s => s]);
  flavours.push(['zod 4 with its own converter', z4, s =>
    Object.assign(s, { toJSONSchema: (params: any) => z4.toJSONSchema(s, params) })]);
}

describe.each(flavours)('tool parameters from %s', (_name, z, own) => {
  const cases: Array<[string, () => any, any]> = [
    ['plain fields', () => z.object({ s: z.string().describe('S'), n: z.number(), b: z.boolean() }),
      obj({ s: { type: 'string', description: 'S' }, n: { type: 'number' }, b: { type: 'boolean' } })],
    ['nested object', () => z.object({ a: z.object({ b: z.object({ c: z.number() }) }) }),
      obj({ a: obj({ b: obj({ c: { type: 'number' } }) }) })],
    ['array of objects', () => z.object({ a: z.array(z.object({ x: z.string() })) }),
      obj({ a: { type: 'array', items: obj({ x: { type: 'string' } }) } })],
    ['enum', () => z.object({ e: z.enum(['a', 'b']) }), obj({ e: { type: 'string', enum: ['a', 'b'] } })],
    ['union', () => z.object({ u: z.union([z.string(), z.number()]) }),
      obj({ u: { anyOf: [{ type: 'string' }, { type: 'number' }] } })],
    ['discriminated union', () => z.object({
      u: z.discriminatedUnion('k', [z.object({ k: z.literal('a') }), z.object({ k: z.literal('b') })]),
    }), obj({ u: { anyOf: [obj({ k: { type: 'string', enum: ['a'] } }), obj({ k: { type: 'string', enum: ['b'] } })] } })],
    ['literals', () => z.object({ s: z.literal('on'), n: z.literal(3) }),
      obj({ s: { type: 'string', enum: ['on'] }, n: { type: 'number', enum: [3] } })],
    ['nullable', () => z.object({ v: z.string().nullable() }), obj({ v: { anyOf: [{ type: 'string' }, { type: 'null' }] } })],
    ['record', () => z.object({ r: z.record(z.string(), z.number()) }),
      obj({ r: { type: 'object', additionalProperties: { type: 'number' } } })],
    ['tuple', () => z.object({ t: z.tuple([z.string(), z.number()]) }),
      obj({ t: { type: 'array', items: { anyOf: [{ type: 'string' }, { type: 'number' }] }, minItems: 2, maxItems: 2 } })],
    ['optional and default, however they are wrapped', () => z.object({
      must: z.string(),
      nullable: z.string().nullable(),
      a: z.string().optional(),
      b: z.number().default(5),
      c: z.string().optional().nullable(),
      d: z.string().optional().describe('D'),
    }), obj({
      must: { type: 'string' },
      nullable: { anyOf: [{ type: 'string' }, { type: 'null' }] },
      a: { type: 'string' },
      b: { type: 'number', default: 5 },
      c: { anyOf: [{ type: 'string' }, { type: 'null' }] },
      d: { type: 'string', description: 'D' },
    }, ['must', 'nullable'])],
    ['whole numbers and limits', () => z.object({
      i: z.number().int().min(1).max(10), s: z.string().min(2).max(3), a: z.array(z.string()).min(1),
    }), obj({
      i: { type: 'integer', minimum: 1, maximum: 10 },
      s: { type: 'string', minLength: 2, maxLength: 3 },
      a: { type: 'array', items: { type: 'string' }, minItems: 1 },
    })],
    ['transforms: the type the model sends, not the result', () => z.object({
      t: z.string().transform((s: string) => s.length),
      p: z.preprocess((x: unknown) => x, z.number()),
    }), obj({ t: { type: 'string' }, p: { type: 'number' } })],
    ['dates', () => z.object({ d: z.date() }), obj({ d: { type: 'string', format: 'date-time' } })],
    ['two objects joined with and()', () => z.object({ a: z.string() }).and(z.object({ b: z.number().optional() })),
      obj({ a: { type: 'string' }, b: { type: 'number' } }, ['a'])],
    ['refined object', () => z.object({ a: z.string() }).refine(() => true), obj({ a: { type: 'string' } })],
    ['no fields', () => z.object({}), obj({})],
  ];

  it.each(cases)('%s', (_case, make, expected) => {
    expect(convert(own(make()))).toEqual(expected);
  });

  it('a schema that refers to itself', () => {
    const node: any = z.object({ name: z.string(), kids: z.array(z.lazy(() => node)) });
    const json = convert(own(z.object({ tree: node })));
    const name = json.properties.tree.$ref.replace('#/definitions/', '');
    expect(json.definitions[name].required).toEqual(['name', 'kids']);
    expect(JSON.stringify(json.definitions[name].properties.kids)).toContain(`"#/definitions/${name}"`);
  });

  it('throws, naming the tool, when a field has no JSON form', () => {
    for (const field of [z.symbol(), z.void(), z.nan()]) {
      expect(() => convert(own(z.object({ bad: field })))).toThrow(/Tool 'demo'.*bad' has no JSON form/);
    }
  });

  it('throws when the top level is not an object', () => {
    expect(() => convert(own(z.string()))).toThrow(/Tool 'demo'.*z\.object/);
    expect(() => convert({ city: z.string() })).toThrow(/z\.object/);
  });

  it('takes a choice between objects at the top level', () => {
    const save = z.object({ kind: z.literal('save'), path: z.string(), note: z.string() });
    const load = z.object({ kind: z.literal('load'), path: z.string(), note: z.number().optional() });
    const either = obj({
      kind: { type: 'string', enum: ['save', 'load'] },
      path: { type: 'string' },
      note: { anyOf: [{ type: 'string' }, { type: 'number' }] },
    }, ['kind', 'path']);
    expect(convert(own(z.discriminatedUnion('kind', [save, load])))).toEqual(either);
    expect(convert(own(z.union([save, load])))).toEqual(either);
    expect(convert(own(z.object({ id: z.string() }).and(z.union([save, load]))))).toEqual(
      { ...either, properties: { id: { type: 'string' }, ...either.properties }, required: ['id', 'kind', 'path'] });
    expect(convert(own(z.object({ a: z.string() }).nullable()))).toEqual(obj({ a: { type: 'string' } }));
  });

  it('gives a tool without arguments an empty list', () => {
    for (const none of [z.void(), z.undefined(), z.null(), z.never()]) expect(convert(own(none))).toEqual(obj({}));
  });

  it('leaves out what JSON cannot carry when it is optional', () => {
    expect(convert(own(z.object({
      a: z.union([z.string(), z.undefined()]),
      n: z.union([z.number(), z.nan()]),
      gone: z.undefined(),
      no: z.never().optional(),
    })))).toEqual(obj({ a: { anyOf: [{ type: 'string' }] }, n: { anyOf: [{ type: 'number' }] } }, ['n']));
  });

  it('accepts custom checks, sets and maps', () => {
    const json = convert(own(z.object({
      any: z.custom(() => true), day: z.instanceof(Date).optional(), s: z.set(z.string()), m: z.map(z.string(), z.number()),
    })));
    expect(json.properties).toMatchObject({ any: {}, day: {}, s: { type: 'array', items: { type: 'string' } }, m: { type: 'array' } });
    expect(json.required).toEqual(['any', 's', 'm']);
  });

  it('is used by tool(), createTool() and createCustomTool()', () => {
    const parameters = own(z.object({ place: z.object({ city: z.string() }) }));
    const expected = obj({ place: obj({ city: { type: 'string' } }) });
    const execute = async () => 'ok';
    expect(tool({ name: 't', parameters, execute }).toOpenAITool().function.parameters).toEqual(expected);
    expect(createTool({ name: 't', description: 'd', parameters, run: execute }).getSchema().function.parameters).toEqual(expected);
    expect(createCustomTool({ id: 't', name: 't', description: 'd', parameters, execute }).parameters).toEqual(expected);
  });
});

describe('schemas that are not zod', () => {
  it('returns plain JSON Schema untouched', () => {
    const schema = { type: 'object', properties: { a: { type: 'string' } } };
    expect(convert(schema)).toBe(schema);
    expect(convert(undefined)).toEqual(obj({}));
    const withHelper = { ...schema, validate: () => true };
    expect(convert(withHelper)).toBe(withHelper);
  });

  it('asks a Standard JSON Schema for its input form', () => {
    const input = jest.fn(() => ({ $schema: 'x', ...obj({ a: { type: 'string' } }) }));
    expect(convert({ '~standard': { version: 1, vendor: 'other', jsonSchema: { input } } })).toEqual(obj({ a: { type: 'string' } }));
    expect(input).toHaveBeenCalledWith({ target: 'draft-07' });
  });

  it.each<[string, any]>([
    ['an unknown validator', { parse: () => 1 }],
    ['an unknown zod type', { parse: () => 1, _def: { typeName: 'ZodSomethingNew' } }],
    ['a list', [{ type: 'object' }]],
    ['text', 'city'],
  ])('throws on %s', (_name, schema) => {
    expect(() => toJsonSchema(schema)).toThrow(TypeError);
    expect(() => tool({ name: 'demo', parameters: schema, execute: async () => 'ok' })).toThrow(/Tool 'demo'/);
  });
});

it('zod 3 whole numbers between two limits keep every number that fits', () => {
  const limits = (field: z3.ZodTypeAny) => convert(z3.object({ n: field })).properties.n;
  const int = z3.number().int();
  expect(limits(int.gt(1.5).lt(3.5))).toEqual({ type: 'integer', minimum: 2, maximum: 3 });
  expect(limits(int.gt(-1.5).lt(-0.5))).toEqual({ type: 'integer', minimum: -1, maximum: -1 });
  expect(limits(int.gt(1).lt(3))).toEqual({ type: 'integer', minimum: 2, maximum: 2 });
});
