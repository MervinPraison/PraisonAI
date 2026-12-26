/** What can be read of a structured answer while it is still being written. */
import { watchJson } from '../../../src/schema/partial-json';

const anyObject = { type: 'object' };

/** Everything that is told while `pieces` arrive, as it was at that moment. */
function told(pieces: Iterable<string>, schema: Record<string, any> = anyObject): unknown[] {
  const seen: unknown[] = [];
  const add = watchJson(schema, (value) => seen.push(structuredClone(value)));
  for (const piece of pieces) add(piece);
  return seen;
}
const last = (text: string, schema?: Record<string, any>) => told([text], schema).pop();

/** Whether `part` is `whole` with something missing: strings may be cut, and only the last item or field is not whole. */
function isPartOf(part: any, whole: any): boolean {
  if (typeof part === 'string') return typeof whole === 'string' && whole.startsWith(part);
  if (Array.isArray(part)) {
    return Array.isArray(whole) && part.length <= whole.length
      && part.every((one, i) => (i < part.length - 1 ? JSON.stringify(one) === JSON.stringify(whole[i]) : isPartOf(one, whole[i])));
  }
  if (part && typeof part === 'object') {
    const names = Object.keys(part);
    return whole && typeof whole === 'object' && names.every((name, i) => Object.keys(whole)[i] === name && isPartOf(part[name], whole[name]));
  }
  return Object.is(part, whole);
}

const TEXTS = [
  '{"city":"Paris","days":["sunny","rain"]}',
  ' {\n  "a" : [ 1 , -2.5e+3, 0 ],\n  "b": { "c": null, "d": [ [], {}, [ true, false ] ] }\n}\n',
  '{"text":"a \\"quote\\", a \\\\ and a \\/, \\n\\t\\u00e9\\u2028 {[,:]}"}',
  '{"emoji":"\\ud83d\\ude00 and 😀","👍🏽":"👨‍👩‍👧"}',
  '{"__proto__":{"admin":true},"constructor":"x","toString":["y"]}',
  '{"n":12.5,"big":1e21,"zero":-0,"last":7}',
  '{"":"","a":{"":[""]}}',
  '{"list":[{"a":"1","b":[1]},{"a":"2","b":[2,3]}],"x":"y"}',
  '{}',
];

describe('every beginning of an answer', () => {
  it.each(TEXTS)('gives a part of the value: %s', (text) => {
    const whole = JSON.parse(text);
    // Cut at each UTF-16 unit, so also between the halves of an emoji.
    for (let end = 0; end <= text.length; end++) {
      const found = last(text.slice(0, end));
      if (found !== undefined && !isPartOf(found, whole)) throw new Error(`${text.slice(0, end)} gave ${JSON.stringify(found)}`);
      expect(JSON.stringify(found) ?? '').not.toMatch(/\\ud[89a-f]/);
    }
    expect(last(text)).toEqual(whole);
  });

  it.each(TEXTS)('gives the same in pieces of any size: %s', (text) => {
    for (const size of [1, 2, 3, 7]) {
      const pieces = text.match(new RegExp(`[^]{1,${size}}`, 'g'))!;
      const seen = told(pieces);
      expect(seen[seen.length - 1]).toEqual(JSON.parse(text));
      // Never the same twice, and never less than before.
      seen.slice(1).forEach((value, i) => {
        expect(value).not.toEqual(seen[i]);
        expect(isPartOf(seen[i], value)).toBe(true);
      });
      let sent = '';
      const cut = pieces.map((piece) => last(sent += piece)).filter((value, i, all) => value !== undefined && JSON.stringify(value) !== JSON.stringify(all[i - 1]));
      expect(seen).toEqual(cut);
    }
  });
});

it('leaves out what is not whole, but shows a cut string', () => {
  expect(last('{')).toBeUndefined();
  expect(last('{"')).toEqual({});
  expect(last('{"city":"Par')).toEqual({ city: 'Par' });
  expect(last('{"city":"Paris","da')).toEqual({ city: 'Paris' });
  expect(last('{"n":12')).toEqual({});
  expect(last('{"n":12,')).toEqual({ n: 12 });
  expect(last('{"ok":true')).toEqual({});
  expect(last('{"list":[1,2')).toEqual({ list: [1] });
  expect(last('{"a":"x\\')).toEqual({ a: 'x' });
  expect(last('{"a":"x\\u00e')).toEqual({ a: 'x' });
  expect(last('{"a":"x\\ud83d')).toEqual({ a: 'x' });
  expect(last('{"a":"x\\ud83d\\ude0')).toEqual({ a: 'x' });
  expect(last('{"a":"x\\ud83d\\ude00')).toEqual({ a: 'x😀' });
  expect(told(['{"a":"x\ud83d', '\ude00y'])).toEqual([{ a: 'x' }, { a: 'x😀y' }]);
  // Half a character that stays alone is what JSON.parse gives too.
  expect(last('{"a":"x\\ud83d"}')).toEqual({ a: 'x\ud83d' });
});

it('does not touch the prototype', () => {
  let value: any;
  watchJson(anyObject, (found) => { value = found; })('{"__proto__":{"admin":true},"a":{"__proto__":["x"],"b":"y');
  expect(value.admin).toBeUndefined();
  expect(Object.keys(value)).toEqual(['__proto__', 'a']);
  expect(Object.getPrototypeOf(value)).toBe(Object.prototype);
  expect(Object.getPrototypeOf(value.a)).toBe(Object.prototype);
});

it('leaves half of an enum word out also when the server put no object around the answer', () => {
  const status = { enum: ['open', 'open late'] };
  expect(told(['["open', ' late"]'], { type: 'array', items: status })).toEqual([['open late']]);
  expect(told(['{"s":"open', ' late"}'], { anyOf: [{ type: 'object', properties: { s: status } }, { type: 'null' }] })).toEqual([{ s: 'open late' }]);
});

it('leaves half of an enum word out, wherever the schema says it', () => {
  const status = { type: 'string', enum: ['open', 'open late'] };
  const schema = {
    type: 'object',
    properties: {
      status, list: { type: 'array', items: { $ref: '#/$defs/status' } }, maybe: { anyOf: [{ const: 'none' }, { type: 'null' }] },
      shape: { oneOf: [{ type: 'object', properties: { kind: { const: 'circle' }, note: { type: 'string' } } }, { type: 'object', properties: { kind: { const: 'square' } } }] },
      more: { type: 'object', additionalProperties: status }, tuple: { type: 'array', prefixItems: [{ enum: ['ab'] }] }, free: { type: 'string' },
    },
    $defs: { status },
  };
  const all = '{"status":"open","list":["open","open late"],"maybe":"none","shape":{"kind":"circle","note":"abc"},"more":{"x":"open"},"tuple":["ab"],"free":"abc"}';
  const words = new Set<string>();
  for (const value of told(all, schema)) JSON.stringify(value, (name, one) => { if (typeof one === 'string' && !['note', 'free'].includes(name)) words.add(one); return one; });
  expect([...words].sort()).toEqual(['ab', 'circle', 'none', 'open', 'open late']);
  expect(last('{"shape":{"kind":"circle","note":"ab', schema)).toEqual({ shape: { kind: 'circle', note: 'ab' } });
  expect(last('{"list":["open","open', schema)).toEqual({ list: ['open'] });
});

it('has a schema for each place of a tuple, and for names that fit a pattern', () => {
  const word = { enum: ['open', 'open late'] };
  for (const tuple of [{ type: 'array', prefixItems: [word], items: { type: 'string' } }, { type: 'array', items: [word], additionalItems: { type: 'string' } }]) {
    expect(last('["op', tuple)).toBeUndefined();
    expect(last('["open","a long te', tuple)).toEqual(['open', 'a long te']);
    expect(last('["open","a","b', tuple)).toEqual(['open', 'a', 'b']);
  }
  expect(last('{"x-a":"op', { type: 'object', patternProperties: { '^x-': word } })).toEqual({});
});

it('reads a schema that refers to itself, and one with a name that every object has', () => {
  const tree = { type: 'object', properties: { word: { enum: ['leaf'] }, inside: { $ref: '#' }, loop: { $ref: '#/$defs/a' }, lost: { $ref: '#/$defs/none' } }, $defs: { a: { $ref: '#/$defs/a' } } };
  expect(last('{"inside":{"inside":{"word":"le', tree)).toEqual({ inside: { inside: {} } });
  expect(last('{"loop":"x","lost":"y","constructor":"z', tree)).toEqual({ loop: 'x', lost: 'y', constructor: 'z' });
});

describe('text around the JSON', () => {
  it.each([
    ['a sentence', 'Here it is (see [1] and {this}): {"a":"b"} Done [2].'],
    ['a code fence', '```json\n{"a":"b"}\n```\n'],
    ['thoughts', '<think>Maybe {"a":"draft"} or {"x":1}?</think>\n{"a":"b"}'],
    ['long thoughts', '\n<thinking>\n{"a":"draft"}\n</thinking>\n\n```\n{"a":"b"}\n```'],
  ])('passes over %s', (_, text) => {
    expect(told(text)).toEqual([{}, { a: '' }, { a: 'b' }]);
    expect(told([text])).toEqual([{ a: 'b' }]);
  });

  it('begins again with a second object, and gives up on what turns out to be no JSON', () => {
    expect(told('{"a":"x"} or {"b":"y"}')).toEqual([{}, { a: '' }, { a: 'x' }, {}, { b: '' }, { b: 'y' }]);
    expect(told(['{"a":1} {note}'])).toEqual([{ a: 1 }]);
    expect(told(['{"a" {"b":1}'])).toEqual([{ b: 1 }]);
    expect(told(['{"a":nope, {"b":01} {"c":"\\x"} {"d":"line\nbreak"} {"e":"\\u00g0"}, {"f":1,}'])).toEqual([]);
    for (const none of ['hello', '', '"text"', '7', '[1,2]', '<think>{"a":1}', 'null']) expect(told(none)).toEqual([]);
  });
});

describe('a schema that is no object', () => {
  const list = { type: 'array', items: { type: 'string' } };
  it('is taken out of the object that a server needs around it', () => {
    expect(told('{"final_answer":["x","yz"]}', list)).toEqual([[], [''], ['x'], ['x', ''], ['x', 'y'], ['x', 'yz']]);
    expect(told(['["x"', ',"y'], list)).toEqual([['x'], ['x', 'y']]);
    expect(told(['{"other":["x"]}'], list)).toEqual([]);
    expect(last('{"final_answer":"Par', { type: 'string' })).toBe('Par');
    expect(told('{"final_answer":12}', { type: 'integer' })).toEqual([12]);
    expect(told('{"final_answer":"pear"}', { type: 'string', enum: ['pear'] })).toEqual(['pear']);
  });

  it('may be one of several objects', () => {
    const either = { anyOf: [{ type: 'object', properties: { kind: { const: 'ab' } } }, { type: 'object', properties: { b: { type: 'number' } } }] };
    expect(told('{"final_answer":{"kind":"ab"}}', either)).toEqual([{}, { kind: 'ab' }]);
    expect(told(['{"b":2,'], either)).toEqual([{ b: 2 }]);
  });
});

it('never changes a value that it gave, and shares what is finished', () => {
  const seen: any[] = [];
  const add = watchJson(anyObject, (value) => seen.push(value));
  const texts: string[] = [];
  for (const piece of '{"done":{"a":[1,2]},"list":[{"x":"yz"},{"x":"w"}]}') {
    add(piece);
    if (seen.length > texts.length) texts.push(JSON.stringify(seen[seen.length - 1]));
  }
  expect(seen.map((value) => JSON.stringify(value))).toEqual(texts);
  expect(seen[seen.length - 1].done).toBe(seen[seen.length - 5].done);
});

describe('a long answer', () => {
  /** Counts the fields that are copied, so that the speed of the machine does not matter. */
  function fieldsTold(text: string, schema: Record<string, any>) {
    let fields = 0;
    let values = 0;
    let end: any;
    const add = watchJson(schema, (value: any) => {
      values++;
      end = value;
      fields += Object.keys(value).length + (value.list?.length ?? 0);
    });
    for (let at = 0; at < text.length; at += 4) add(text.slice(at, at + 4));
    return { fields, values, end };
  }

  it('gives a value for each piece of a long text', () => {
    const text = JSON.stringify({ title: 'x', body: 'word '.repeat(40_000) });
    const { values, end } = fieldsTold(text, anyObject);
    expect(values).toBeGreaterThan(text.length / 4 - 10);
    expect(end).toEqual(JSON.parse(text));
  });

  it('copies no more than so much for each character of a long list, and ends with all of it', () => {
    const copied = [10_000, 40_000].map((length) => {
      const text = JSON.stringify({ list: Array.from({ length }, (_, i) => i % 1000) });
      const { fields, end } = fieldsTold(text, anyObject);
      expect(end).toEqual(JSON.parse(text));
      return fields / text.length;
    });
    expect(Math.max(...copied)).toBeLessThan(130);
  });
});
