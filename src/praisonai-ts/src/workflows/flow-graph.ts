/**
 * The steps of a flow as graph data and as a Mermaid flowchart, read from its
 * definition: nothing runs. Port of the flow part of `workflows/diagram.py`, with the
 * same node ids and the same text. Loaded by the first `toGraph()` or `toMermaid()`.
 */

import { AgentFlow } from './index';
import { Loop } from './loop';
import { agentOfStep } from './loop-scope';
import { If, Include, Parallel, Route, type FlowStep } from './patterns';
import { Repeat } from './repeat';

export interface WorkflowGraphNode {
  /** Made of names and positions only, so it is the same in every run: `step:<name>`, `agent:<name>`, `tool:<agent>/<tool>`. */
  id: string;
  kind: 'start' | 'end' | 'step' | 'decision' | 'fork' | 'join' | 'agent' | 'tool';
  label: string;
  /** The pattern this node is a part of. */
  parent: string | null;
  meta: Record<string, any>;
}

export interface WorkflowGraphEdge {
  id: string;
  source: string;
  target: string;
  kind: 'next' | 'routes' | 'parallel' | 'loop' | 'assigned' | 'uses' | 'handoff';
  label: string | null;
}

/** What `flow.toGraph()` returns. Plain data, the same as Python's `to_graph()`. */
export interface WorkflowGraph {
  schema: 'praisonai.graph/1';
  kind: 'flow';
  name: string;
  process: 'flow';
  nodes: WorkflowGraphNode[];
  edges: WorkflowGraphEdge[];
}

/** The first and the last node of something drawn. */
type Ends = [entry: string, exit: string];

/** A quote or a line break in a label would end it. */
const escaped = (text: string): string => text.replace(/"/g, "'").replace(/\n/g, ' ');

const box = (label: string) => `["${escaped(label)}"]`;
const FORK = '(("fork"))';
const JOIN = '(("join"))';

/** The name of a step, however it was declared. */
function labelOf(step: any): string {
  return step.name || (agentOfStep(step) as { name?: string } | undefined)?.name || step.constructor?.name || 'step';
}

function toolName(tool: any): string {
  return typeof tool === 'string' ? tool : tool?.function?.name || tool?.name || 'tool';
}

class GraphBuilder {
  private readonly nodes = new Map<string, WorkflowGraphNode>();
  private readonly edges = new Map<string, WorkflowGraphEdge>();
  private readonly used = new Map<string, number>();
  /** The flowchart: it leaves out agents, tools and the nodes that only group others. */
  private readonly drawn = new Map<string, string>();
  private readonly lines: string[] = [];
  /** Flows being drawn: a flow that includes itself is drawn once. */
  private readonly open = new Set<object>();

  constructor(private readonly name: string, steps: readonly FlowStep[]) {
    let last = this.node('start:begin', 'start', 'Brief', null, {}, `(["${escaped(name)}"])`);
    for (const step of steps) last = this.step(step, last, null)?.[1] ?? last;
    this.next(last, this.node('end:done', 'end', 'Delivered', null, {}, '([" end "])'));
  }

  graph(): WorkflowGraph {
    return {
      schema: 'praisonai.graph/1', kind: 'flow', name: this.name, process: 'flow',
      nodes: [...this.nodes.values()], edges: [...this.edges.values()],
    };
  }

  mermaid(): string {
    return ['graph TD', ...this.lines].join('\n');
  }

  private unique(base: string): string {
    const count = (this.used.get(base) ?? 0) + 1;
    this.used.set(base, count);
    return count === 1 ? base : `${base}#${count}`;
  }

  private node(
    id: string, kind: WorkflowGraphNode['kind'], label: string, parent: string | null, meta: Record<string, any> = {}, shape?: string,
  ): string {
    if (!this.nodes.has(id)) this.nodes.set(id, { id, kind, label, parent, meta });
    if (shape) this.draw(id, shape);
    return id;
  }

  private draw(id: string, shape: string): void {
    const short = `n${this.drawn.size}`;
    this.drawn.set(id, short);
    this.lines.push(`  ${short}${shape}`);
  }

  private edge(source: string, target: string, kind: WorkflowGraphEdge['kind'], label: string | null = null, draw = false): void {
    const id = `${source}->${target}:${kind}`;
    const known = this.edges.get(id);
    if (!known) this.edges.set(id, { id, source, target, kind, label });
    else if (label && !known.label?.split(' / ').includes(label)) known.label = known.label ? `${known.label} / ${label}` : label;
    if (draw) this.lines.push(`  ${this.drawn.get(source)}${label ? ` -->|"${escaped(label)}"| ` : ' --> '}${this.drawn.get(target)}`);
  }

  private next(source: string | undefined, target: string): void {
    if (source) this.edge(source, target, 'next', null, true);
  }

  /** The node that groups the parts of a pattern. */
  private group(pattern: string, parent: string | null, meta: Record<string, any> = {}): string {
    return this.node(this.unique(`step:${pattern}`), 'step', pattern, parent, { pattern, ...meta });
  }

  private sequence(steps: readonly FlowStep[], parent: string | null, previous?: string): Ends | undefined {
    let ends: Ends | undefined;
    for (const step of steps) {
      const drawn = this.step(step, ends?.[1] ?? previous, parent);
      if (drawn) ends = [ends?.[0] ?? drawn[0], drawn[1]];
    }
    return ends;
  }

  /** One node that leads to several branches, which come together again in one join. */
  private branches(
    from: string, group: string, branches: ReadonlyArray<readonly [label: string | null, steps: readonly FlowStep[]]>,
  ): Ends {
    const exits: string[] = [];
    for (const [label, steps] of branches) {
      const ends = this.sequence(steps, group);
      if (!ends) continue;
      this.edge(from, ends[0], label === null ? 'parallel' : 'routes', label, true);
      exits.push(ends[1]);
    }
    const join = this.node(`join:${group.slice('step:'.length)}`, 'join', 'join', group, {}, JOIN);
    for (const exit of exits.length > 0 ? exits : [from]) this.next(exit, join);
    return [from, join];
  }

  private step(step: FlowStep, previous: string | undefined, parent: string | null): Ends | undefined {
    if (step instanceof If) {
      const group = this.group('if', parent, { condition: step.condition });
      const decision = this.node(
        `decision:${group.slice('step:'.length)}`, 'decision', step.condition || 'if', group, {}, `{"${escaped(step.condition || 'if')}"}`);
      this.next(previous, decision);
      return this.branches(decision, group, [['true', step.thenSteps], ['false', step.elseSteps]]);
    }
    if (step instanceof Route) {
      const group = this.group('route', parent);
      const router = this.node(`decision:${group.slice('step:'.length)}`, 'decision', 'route', group, {}, '{"route"}');
      this.next(previous, router);
      const routes = Object.entries(step.routes);
      return this.branches(router, group, 'default' in step.routes ? routes : [...routes, ['default', step.default]]);
    }
    if (step instanceof Parallel) {
      const group = this.group('parallel', parent);
      const fork = this.node(`fork:${group.slice('step:'.length)}`, 'fork', 'fork', group, {}, FORK);
      this.next(previous, fork);
      return this.branches(fork, group, step.steps.map((branch) => [null, [branch]] as const));
    }
    if (step instanceof Loop || step instanceof Repeat) {
      const over = step instanceof Loop ? step.config.over : '';
      // A loop goes over all its items; only a repeat says how often.
      const times = step instanceof Repeat ? step.config.maxIterations : undefined;
      const group = this.group(step instanceof Loop ? 'loop' : 'repeat', parent, {
        ...(over && { over }), ...(times && { max_iterations: times }),
      });
      const ends = this.sequence(Array.isArray(step.step) ? step.step : [step.step], group, previous);
      if (ends) this.edge(ends[1], ends[0], 'loop', over ? `over ${over}` : times ? `up to ${times}x` : 'repeat', true);
      return ends;
    }
    if (step instanceof Include) return this.include(step, previous, parent);

    const label = labelOf(step);
    const id = this.node(this.unique(`step:${label}`), 'step', label, parent, {}, box(label));
    this.next(previous, id);
    const agent = agentOfStep(step);
    if (agent) this.edge(id, this.agent(agent), 'assigned');
    return [id, id];
  }

  private include(step: Include, previous: string | undefined, parent: string | null): Ends {
    const { recipe, workflow } = step;
    const group = this.group('include', parent, {
      ...(recipe && { recipe }), ...(workflow?.name && { workflow: workflow.name }),
    });
    if (workflow instanceof AgentFlow && !this.open.has(workflow)) {
      this.open.add(workflow);
      const ends = this.sequence(workflow['steps'], group, previous);
      this.open.delete(workflow);
      if (ends) return ends;
    }
    // A recipe is only known when the flow runs, so it is one step.
    this.draw(group, box('Include'));
    this.next(previous, group);
    return [group, group];
  }

  private agent(agent: any): string {
    const name = agent.name || 'Agent';
    const id = `agent:${name}`;
    if (this.nodes.has(id)) return id;
    this.node(id, 'agent', name, null, { role: agent.role ?? null });
    const handoffs: Array<{ name: string; targetAgent: any }> = agent.handoffs ?? [];
    const transfers = new Set(handoffs.map((handoff) => handoff.name));
    for (const tool of Array.isArray(agent.tools) ? agent.tools : []) {
      const label = toolName(tool);
      // Drawn as the hand-off below.
      if (transfers.has(label)) continue;
      this.edge(id, this.node(`tool:${name}/${label}`, 'tool', label, null), 'uses');
    }
    for (const { targetAgent } of handoffs) this.edge(id, this.agent(targetAgent), 'handoff');
    return id;
  }
}

export const flowToGraph = (name: string, steps: readonly FlowStep[]): WorkflowGraph => new GraphBuilder(name, steps).graph();
export const flowToMermaid = (name: string, steps: readonly FlowStep[]): string => new GraphBuilder(name, steps).mermaid();
