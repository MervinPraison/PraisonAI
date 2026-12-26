/** What a model sent, checked against each kind of schema before a tool runs. */
import { z as z3 } from 'zod';
import { z as z4 } from 'zod/v4';
import { checkArguments, ToolValidationError } from '../../../src/schema/check-arguments';

const shape = (z: any) => z.object({
  city: z.string(),
  days: z.number().int().optional(),
  exact: z.boolean().optional(),
  unit: z.enum(['C', 'F']).default('C'),
  when: z.date().optional(),
  id: z.bigint().optional(),
  tags: z.set(z.string()).optional(),
  limit: z.union([z.date(), z.number()]).optional(),
  place: z.object({ streets: z.array(z.object({ no: z.number() })) }).optional(),
});
/** zod before 3.24: no Standard Schema part. */
const withoutStandard = (schema: any) => new Proxy(schema, { get: (target, key) => (key === '~standard' ? undefined : target[key]) });

describe.each<[string, any]>([
  ['zod 3', shape(z3)],
  ['zod 4', shape(z4)],
  ['zod 3 without Standard Schema', withoutStandard(shape(z3))],
])('%s', (_name, schema) => {
  it('gives the tool the parsed arguments, with defaults', async () => {
    await expect(checkArguments(schema, { city: 'Paris', extra: 1 }, 't')).resolves.toEqual({ city: 'Paris', unit: 'C' });
  });

  it.each<[string, unknown, RegExp]>([
    ['a wrong type', { city: 42 }, /^Invalid arguments for tool 't': city: .*string/i],
    ['a missing field', {}, /city/],
    ['null for a required field', { city: null }, /city/],
    ['a value that is not in the list', { city: 'x', unit: 'K' }, /unit/],
    ['a number that is not one', { city: 'x', days: 'five' }, /days/],
    ['a wrong value deep inside', { city: 'x', place: { streets: [{ no: 1 }, { no: {} }] } }, /place\.streets\.1\.no/],
  ])('refuses %s', async (_case, args, message) => {
    const error = await checkArguments(schema, args, 't').catch(e => e);
    expect(error).toBeInstanceOf(ToolValidationError);
    expect(error.message).toMatch(message);
  });

  it('reads what JSON and models write differently, and leaves the input alone', async () => {
    const args = {
      city: 'x', days: '5', exact: 'true', unit: null, when: '2026-01-02T00:00:00Z', id: '12', tags: ['a'],
      limit: '2026-01-02T00:00:00Z', place: '{"streets":[{"no":"7"}]}',
    };
    const before = JSON.stringify(args);
    const day = new Date('2026-01-02T00:00:00Z');
    await expect(checkArguments(schema, args, 't')).resolves.toEqual({
      city: 'x', days: 5, exact: true, unit: 'C', when: day, id: BigInt(12), tags: new Set(['a']), limit: day,
      place: { streets: [{ no: 7 }] },
    });
    expect(JSON.stringify(args)).toBe(before);
  });
});

it('uses the validate() of any Standard Schema, whose path may hold { key } parts', async () => {
  const schema = {
    '~standard': {
      version: 1, vendor: 'other',
      validate: async ({ n }: any) => (typeof n === 'number'
        ? { value: { n: n * 2 } }
        : { issues: [{ message: 'not a number', expected: 'number', path: [{ key: 'n' }] }] }),
    },
  };
  await expect(checkArguments(schema, { n: '2' }, 't')).resolves.toEqual({ n: 4 });
  await expect(checkArguments(schema, { n: 'x' }, 't')).rejects.toThrow("Invalid arguments for tool 't': n: not a number");
});

describe('plain JSON Schema', () => {
  const schema = {
    type: 'object',
    properties: {
      city: { type: 'string' },
      days: { type: 'integer' },
      unit: { type: 'string', enum: ['C', 'F'] },
      note: { type: ['string', 'null'] },
      old: { type: 'string', nullable: true },
      list: { type: 'array', items: { $ref: '#/$defs/item' } },
      either: { anyOf: [{ type: 'number' }, { type: 'object', properties: { a: { type: 'number' } }, required: ['a'] }] },
      sloppy: { type: 'str' },
      constructor: { type: 'string' },
      pair: { type: 'array', prefixItems: [{ type: 'string' }], items: { type: 'number' } },
      scores: { type: 'object', additionalProperties: { type: 'number' } },
    },
    required: ['city'],
    $defs: { item: { type: 'object', properties: { no: { type: 'number' } }, required: ['no'] } },
  };

  it.each<[string, unknown]>([
    ['every field', { city: 'x', days: 2, unit: 'C', note: null, old: null, list: [{ no: 1 }], either: { a: 1 }, pair: ['a', 1], scores: { x: 1 } }],
    ['a field it does not know', { city: 'x', other: 1 }],
    ['a type that is not a JSON Schema type', { city: 'x', sloppy: 5 }],
    ['no object at all, as code that calls the tool may pass', 'text'],
  ])('lets through %s, unchanged', async (_case, args) => {
    expect(await checkArguments(schema, args, 't')).toBe(args);
  });

  it.each<[unknown, string]>([
    [{ city: 42 }, 'city: expected string, received number'],
    [{}, 'city: required, but missing'],
    [{ city: null }, 'city: required, but missing'],
    [{ city: 'x', days: 1.5 }, 'days: expected integer, received 1.5'],
    [{ city: 'x', unit: 'K' }, 'unit: expected one of ["C","F"]'],
    [{ city: 'x', list: [{ no: 1 }, {}] }, 'list.1.no: required, but missing'],
    [{ city: 'x', either: { a: [] } }, 'either.a: expected number, received array'],
    [{ days: 'x', unit: 1 }, 'city: required, but missing; days: expected integer, received string; unit: expected string, received number'],
  ])('refuses %j', async (args, reason) => {
    await expect(checkArguments(schema, args, 't')).rejects.toThrow(`Invalid arguments for tool 't': ${reason}`);
  });

  it('reads "5" as 5, and null as left out', async () => {
    await expect(checkArguments(schema, { city: 'x', days: '5', unit: null, either: '7' }, 't'))
      .resolves.toEqual({ city: 'x', days: 5, either: 7 });
    await expect(checkArguments(schema, { city: 'x', scores: { x: '7' } }, 't')).resolves.toEqual({ city: 'x', scores: { x: 7 } });
    // Too long to be exact as a number.
    await expect(checkArguments(schema, { city: 'x', days: '12345678901234567890' }, 't')).rejects.toThrow(/days/);
  });
});
