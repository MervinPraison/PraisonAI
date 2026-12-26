/**
 * CLI command: flow
 * Workflow flow visualization
 */

import * as fs from 'fs';
import { FlowDisplay, createFlowDisplay, type FlowNode } from '../features/flow-display';
import { fail } from '../output/errors';
import { printPlainHelp } from '../output/help';

export async function execute(args: string[], options: Record<string, unknown>): Promise<void> {
  const subcommand = args[0] || 'help';
  const isJson = Boolean(options.output === 'json' || options.json);

  switch (subcommand) {
    case 'show':
      await handleShow(args.slice(1), options, isJson);
      break;
    case 'dot':
      await handleDot(args.slice(1), options, isJson);
      break;
    case 'help':
    default:
      showHelp(isJson);
  }
}

type Steps = Array<{ name: string; type?: string }>;

/** Fill `display` with the steps that were named, or with those of a workflow file. */
async function draw(display: FlowDisplay, given: string | undefined, example: Steps, isJson: boolean): Promise<void> {
  if (!given) return display.fromTasks(example);
  if (/\.ya?ml$/i.test(given.trim())) {
    try {
      return await drawFile(display, fs.readFileSync(given.trim(), 'utf-8'));
    } catch (error) {
      const { code, message } = error as NodeJS.ErrnoException;
      fail(code === 'ENOENT' ? `Workflow file not found: ${given.trim()}` : message, isJson);
    }
  }
  let steps: Steps;
  try {
    steps = JSON.parse(given);
  } catch {
    // Parse simple format: "step1,step2,step3"
    steps = given.split(',').map(s => {
      const [name, type] = s.split(':');
      return { name: name.trim(), type: type?.trim() };
    });
  }
  display.fromTasks(steps);
}

const NODE_TYPES: Record<string, FlowNode['type']> = { start: 'start', end: 'end', decision: 'condition', fork: 'parallel', join: 'parallel' };

async function drawFile(display: FlowDisplay, content: string): Promise<void> {
  const { isFlowFile, readFlowFile, readWorkflow } = await import('./workflow');
  const workflow = readWorkflow(content);
  if (!isFlowFile(content, workflow)) {
    if (!Array.isArray(workflow.steps) || workflow.steps.length === 0) throw new Error("No steps found in the file. A workflow needs a 'steps:' list.");
    return display.fromTasks(workflow.steps.map(({ name, agent }, i) => ({ name: String(name ?? agent ?? `step_${i + 1}`) })));
  }
  const graph = await (await readFlowFile(content)).toGraph();
  const edges = graph.edges.filter(({ kind }) => !['assigned', 'uses', 'handoff'].includes(kind));
  const drawn = new Set(edges.flatMap(({ source, target }) => [source, target]));
  for (const { id, kind, label } of graph.nodes) {
    if (!drawn.has(id)) continue;
    const name = kind === 'start' ? 'Start' : kind === 'end' ? 'End' : label;
    display.addNode({ id, name, type: NODE_TYPES[kind] ?? 'agent', ...(kind === 'step' && { status: 'pending' }) });
  }
  for (const { source, target, label } of edges) display.addEdge(source, target, label ?? undefined);
}

async function handleShow(args: string[], options: Record<string, unknown>, isJson: boolean): Promise<void> {
  const display = createFlowDisplay({
    showStatus: Boolean(options.status),
    compact: Boolean(options.compact)
  });
  
  await draw(display, args[0] || options.steps as string, [
    { name: 'Input', type: 'start' },
    { name: 'Process', type: 'agent' },
    { name: 'Validate', type: 'condition' },
    { name: 'Output', type: 'end' }
  ], isJson);

  if (isJson) {
    const graph = display.getGraph();
    console.log(JSON.stringify({
      success: true,
      nodes: Array.from(graph.nodes.values()),
      edges: graph.edges
    }, null, 2));
  } else {
    if (options.boxes) {
      console.log(display.renderBoxes());
    } else {
      console.log(display.render());
    }
  }
}

async function handleDot(args: string[], options: Record<string, unknown>, isJson: boolean): Promise<void> {
  const display = createFlowDisplay();
  await draw(display, args[0] || options.steps as string, [
    { name: 'Start', type: 'start' },
    { name: 'Agent', type: 'agent' },
    { name: 'End', type: 'end' }
  ], isJson);
  const dot = display.toDot();

  if (isJson) {
    console.log(JSON.stringify({ success: true, dot }));
  } else {
    console.log(dot);
  }
}

function showHelp(isJson: boolean): void {
  const help = {
    command: 'flow',
    description: 'Workflow flow visualization',
    subcommands: {
      show: 'Display workflow as text tree or boxes',
      dot: 'Export workflow as DOT format (for Graphviz)'
    },
    flags: {
      '--steps': 'Steps as JSON or "name:type,name:type"',
      '--status': 'Show status indicators',
      '--compact': 'Compact display mode',
      '--boxes': 'Display as ASCII boxes',
      '--json': 'Output in JSON format'
    },
    examples: [
      'praisonai-ts flow show "Input,Process,Output"',
      'praisonai-ts flow show "Start:start,Agent:agent,End:end"',
      'praisonai-ts flow show workflow.yaml',
      'praisonai-ts flow show --boxes',
      'praisonai-ts flow dot "Step1,Step2,Step3" > workflow.dot'
    ]
  };

  printPlainHelp(isJson, help, 'Flow - Workflow visualization', [
    { label: 'Subcommands:', entries: help.subcommands },
    { label: 'Flags:', entries: help.flags },
    { label: 'Examples:', items: help.examples }
  ]);
}
