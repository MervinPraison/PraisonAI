import { ToolCallCollector, argumentText } from '../../../src/llm/tool-call-collector';

type Piece = Parameters<ToolCallCollector['add']>[0];
const start = (index: number | undefined, id: string, args: string | object = ''): Piece => ({ index, id, function: { name: 'look', arguments: args } });
const more = (index: number | undefined, args: string, id?: string): Piece => ({ index, id, function: { arguments: args } });

it.each<[string, Piece[]]>([
  ['the same id for both', [start(0, 'x', '{"a":1}'), start(1, 'x', '{"a":3}')]],
  ['the same id, and pieces that take turns', [start(0, 'x'), start(1, 'x'), more(0, '{"a"', 'x'), more(1, '{"a"', 'x'), more(0, ':1}', 'x'), more(1, ':3}', 'x')]],
  ['no index', [start(undefined, 'x', '{"a"'), more(undefined, ':1}'), start(undefined, 'y', '{"a":3}')]],
  ['index 0 for both', [start(0, 'x', '{"a"'), more(0, ':1}'), start(0, 'y', '{"a":3}')]],
  ['another id with every piece', [start(0, 'p', '{"a"'), more(0, ':1}', 'q'), start(1, 'r', '{"a"'), more(1, ':3}', 's')]],
  ['objects', [start(0, 'x', { a: 1 }), start(1, 'y', { a: 3 })]],
  ['an object after a first empty piece', [start(0, 'x', '{}'), { index: 0, function: { arguments: { a: 1 } } }, start(1, 'x', { a: 3 })]],
])('keeps two calls apart: %s', (_, pieces) => {
  const collector = new ToolCallCollector();
  for (const piece of pieces) collector.add(piece);
  expect(collector.list().map((call) => call.function)).toEqual([{ name: 'look', arguments: '{"a":1}' }, { name: 'look', arguments: '{"a":3}' }]);
});

it('writes arguments as text', () => {
  expect(['{"a":1}', { a: 1 }, null, undefined].map(argumentText)).toEqual(['{"a":1}', '{"a":1}', '', '']);
});
