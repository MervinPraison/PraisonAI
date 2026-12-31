/** `toMermaid()` and `toGraph()`. The expected text is what Python prints for the same flow. */
import { Agent, AgentFlow, Include, Loop, Parallel, Repeat, Route, when } from '../../../src';

const agent = (name: string, more: object = {}) => new Agent({ name, instructions: name, apiKey: 'dummy', verbose: false, ...more });

const GOLDEN = `graph TD
  n0(["demo"])
  n1["R"]
  n0 --> n1
  n2{"{{x}} > 1"}
  n1 --> n2
  n3["a"]
  n2 -->|"true"| n3
  n4["b"]
  n2 -->|"false"| n4
  n5(("join"))
  n3 --> n5
  n4 --> n5
  n6(("fork"))
  n5 --> n6
  n7["p"]
  n6 --> n7
  n8["q"]
  n6 --> n8
  n9(("join"))
  n7 --> n9
  n8 --> n9
  n10["l"]
  n9 --> n10
  n10 -->|"over items"| n10
  n11["rp"]
  n10 --> n11
  n11 -->|"up to 2x"| n11
  n12{"route"}
  n11 --> n12
  n13["k"]
  n12 -->|"ok"| n13
  n14["d"]
  n12 -->|"default"| n14
  n15(("join"))
  n13 --> n15
  n14 --> n15
  n16([" end "])
  n15 --> n16`;

it('draws every pattern as Python does, without running anything', async () => {
  const flow = new AgentFlow({
    name: 'demo',
    steps: [
      agent('R'), when('{{x}} > 1', [agent('a')], [agent('b')]), new Parallel([agent('p'), agent('q')]),
      new Loop(agent('l'), { over: 'items' }), new Repeat(agent('rp'), { maxIterations: 2 }), new Route({ ok: [agent('k')] }, [agent('d')]),
    ],
  });
  expect(await flow.toMermaid()).toBe(GOLDEN);
  const graph = await flow.toGraph();
  expect(graph).toMatchObject({ schema: 'praisonai.graph/1', kind: 'flow', name: 'demo', process: 'flow' });
  expect(JSON.parse(JSON.stringify(graph))).toEqual(graph);
  expect(graph.nodes[1]).toEqual({ id: 'step:R', kind: 'step', label: 'R', parent: null, meta: {} });
});

it('names tools, hand-offs, included flows and steps with the same name', async () => {
  const helper = agent('H');
  const worker = agent('W', { tools: [{ type: 'function', function: { name: 'find', parameters: {} } }], handoffs: [helper] });
  const inner = new AgentFlow({ name: 'inner', steps: [agent('X')] });
  const { nodes, edges } = await new AgentFlow({ name: 'f', steps: [worker, worker, new Include(null, inner), new Include('later')] }).toGraph();
  expect(nodes.map((node) => node.id)).toEqual([
    'start:begin', 'step:W', 'agent:W', 'tool:W/find', 'agent:H', 'step:W#2', 'step:include', 'step:X', 'agent:X', 'step:include#2', 'end:done',
  ]);
  expect(edges.map((edge) => edge.id)).toEqual(expect.arrayContaining([
    'agent:W->tool:W/find:uses', 'agent:W->agent:H:handoff', 'step:W#2->step:X:next', 'step:X->step:include#2:next',
  ]));
});

it('a flow that includes itself is drawn once, and a quote does not end a label', async () => {
  const flow = new AgentFlow({ name: 'say "hi"', steps: [() => 1] });
  flow.addStep(new Include(null, flow));
  const text = await flow.toMermaid();
  expect(text).toContain(`(["say 'hi'"])`);
  expect(text.split('\n').length).toBeLessThan(15);
});
